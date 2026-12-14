"""CPU-only source verification, frozen splits, controlled injections and teacher audit.

Native recordings are preservation proxies, never paired-clean ground truth.
LEMON uses an explicitly declared 120-second publisher binary prefix, not an
unreported full-record download. Header, marker and acquired bytes are hashed.
"""

from __future__ import annotations
import json, re, tempfile, time
from pathlib import Path
from urllib.parse import urljoin
import numpy as np
import requests
from ..data import prepare_sources, osf_trials, preprocess, sha256, save_json
from ..campaign_contracts import atomic_npz, event, json_safe
from ..campaign_sources import historical_native200_preprocess, verify_source_waveform
from .evaluation import snr, preservation

NAMES = [
    "FP1",
    "FP2",
    "F3",
    "F4",
    "C3",
    "C4",
    "P3",
    "P4",
    "O1",
    "O2",
    "F7",
    "F8",
    "T3",
    "T4",
    "T5",
    "T6",
    "FZ",
    "CZ",
    "PZ",
]
ALIASES = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}
LEMON_URL = "https://ftp.gwdg.de/pub/misc/MPI-Leipzig_Mind-Brain-Body-LEMON/EEG_MPILMBB_LEMON/EEG_Raw_BIDS_ID/"


def canonical(values, names):
    result = np.zeros((19, values.shape[-1]), np.float32)
    mask = np.zeros(19, bool)
    for i, name in enumerate(names):
        normalized = ALIASES.get(name.strip().upper(), name.strip().upper())
        if normalized in NAMES:
            index = NAMES.index(normalized)
            if mask[index]:
                raise ValueError("Duplicate canonical electrode")
            result[index] = values[i]
            mask[index] = True
    if mask.sum() < 12:
        raise ValueError("Insufficient canonical channels")
    return result, mask


def _download_once(url, path, limit=None):
    headers = {"Range": f"bytes=0-{limit-1}"} if limit else {}
    with requests.get(url, headers=headers, stream=True, timeout=(30, 90)) as response:
        response.raise_for_status()
        count = 0
        with path.open("wb") as stream:
            for chunk in response.iter_content(1024 * 1024):
                if limit:
                    chunk = chunk[: limit - count]
                stream.write(chunk)
                count += len(chunk)
                if limit and count >= limit:
                    break
        if limit and count != limit:
            raise ValueError("Incomplete declared source prefix")
        return dict(
            url=url,
            bytes=count,
            sha256=sha256(path),
            http_status=response.status_code,
            content_range=response.headers.get("Content-Range"),
            acquisition="first declared bytes" if limit else "complete file",
        )


def _download(url, path, limit=None):
    for attempt in range(3):
        try:
            return _download_once(url, path, limit)
        except requests.RequestException as error:
            status = error.response.status_code if error.response is not None else None
            if attempt == 2 or (
                status is not None and 400 <= status < 500 and status not in (408, 429)
            ):
                raise
            time.sleep(2**attempt)


def lemon_record(participant, folder, expected_header_sha256):
    import mne

    folder = Path(folder) / participant
    folder.mkdir(parents=True, exist_ok=False)
    base = LEMON_URL + participant + "/RSEEG/"
    header = folder / (participant + ".vhdr")
    marker = folder / (participant + ".vmrk")
    sources = [_download(base + header.name, header), _download(base + marker.name, marker)]
    if sources[0]["sha256"] != expected_header_sha256:
        raise ValueError("LEMON header changed after metadata-only preflight")
    text = header.read_bytes().decode("utf-8-sig", errors="replace")

    def field(name):
        match = re.search(r"^" + name + r"=(.+)$", text, re.M)
        if not match:
            raise ValueError("BrainVision field absent: " + name)
        return match[1].strip()

    if field("DataOrientation") != "MULTIPLEXED" or field("BinaryFormat") not in (
        "INT_16",
        "IEEE_FLOAT_32",
    ):
        raise ValueError("Unaudited BrainVision binary layout")
    channels = int(field("NumberOfChannels"))
    rate = 1e6 / float(field("SamplingInterval"))
    count = int(rate * 120) * channels * (2 if field("BinaryFormat") == "INT_16" else 4)
    binary = folder / (participant + ".eeg")
    sources.append(_download(base + binary.name, binary, count))
    # Saved original header bytes retain provenance; only local companion links change.
    header.with_suffix(".original.vhdr.txt").write_text(text, encoding="utf-8")
    text = re.sub(r"^DataFile=.+$", "DataFile=" + binary.name, text, flags=re.M)
    text = re.sub(r"^MarkerFile=.+$", "MarkerFile=" + marker.name, text, flags=re.M)
    header.write_text(text, encoding="utf-8")
    raw = mne.io.read_raw_brainvision(header, preload=False, verbose="ERROR")
    eyes = [i for i, n in enumerate(raw.ch_names) if "EOG" in n.upper()]
    if len(eyes) != 1:
        raise ValueError("Expected one declared LEMON VEOG; no HEOG substitution")
    data = raw.get_data()
    names = raw.ch_names
    fs = raw.info["sfreq"]
    raw.close()
    # Separate calibration/scoring filtering avoids crossing their boundary.
    cut = int(30 * fs)
    cal = preprocess(data[:, :cut], fs)
    scored = preprocess(data[:, cut:], fs)
    values, mask = canonical(scored, names)
    calibration, _ = canonical(cal, names)
    eog = np.zeros((2, values.shape[-1]), np.float32)
    eog[1] = scored[eyes[0]]
    eogcal = cal[eyes[0]]
    threshold = float(np.sqrt(np.mean(eogcal**2)))
    windows = []
    for start in range(0, values.shape[-1] - 1536 + 1, 1536):
        segment = values[:, start : start + 1536]
        e = eog[:, start : start + 1536]
        windows.append(
            dict(
                x=segment,
                eyes=e,
                mask=mask,
                eog_mask=np.array([False, True]),
                start=start,
                preservation_eligible=bool(np.sqrt(np.mean(e[1] ** 2)) <= threshold),
            )
        )
    return dict(
        record=participant,
        windows=windows,
        calibration=calibration,
        metadata=dict(
            sources=sources,
            units="volts via MNE",
            native_fs=fs,
            acquired_seconds=120,
            calibration_seconds=30,
            scoring_seconds=90,
            native_clean_truth=False,
            HEOG_available=False,
        ),
    )


def injection(reference, eyes, mask, rng, challenge=False):
    """Declared spatial mixture, independent of the historical fitted mixing law."""
    n = reference.shape[-1]
    time_axis = np.arange(n) / 200
    refs = eyes - eyes.mean(-1, keepdims=True)
    refs = refs / np.maximum(np.sqrt(np.mean(refs**2, axis=-1, keepdims=True)), 1e-20)
    # Approximate scalp smoothness; no recipient clean signal fits the coefficients.
    frontal = np.array(
        [
            1.0,
            1.0,
            0.8,
            0.8,
            0.3,
            0.3,
            0.2,
            0.2,
            0.1,
            0.1,
            0.9,
            0.9,
            0.4,
            0.4,
            0.2,
            0.2,
            0.8,
            0.3,
            0.2,
        ]
    )
    lateral = np.array(
        [-1, 1, -0.8, 0.8, -0.3, 0.3, -0.2, 0.2, -0.1, 0.1, -1, 1, -0.5, 0.5, -0.2, 0.2, 0, 0, 0]
    )
    coefficients = np.stack(
        [lateral * rng.uniform(0.6, 1.4), frontal * rng.uniform(0.6, 1.4)], axis=1
    )
    if challenge:
        refs = np.stack([np.roll(refs[0], 7), np.roll(refs[1], -5)])
        refs = refs * (1 + 0.25 * np.sin(2 * np.pi * 0.15 * time_axis))[None, :]
    artifact = coefficients @ refs
    artifact[~mask] = 0
    if np.linalg.norm(reference[mask]) <= 1e-20 or np.linalg.norm(artifact[mask]) <= 1e-20:
        raise ValueError("Degenerate recipient or ocular donor; cannot define controlled input SNR")
    desired = float(rng.choice([-5, 0, 5, 10]))
    artifact *= (
        np.linalg.norm(reference[mask])
        / max(np.linalg.norm(artifact[mask]), 1e-20)
        / 10 ** (desired / 20)
    )
    return (reference + artifact).astype(np.float32), dict(
        input_snr_db=desired, family="delayed_drifting" if challenge else "instantaneous_spatial"
    )


def prepare(input_root, output, source_root, spec):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    source_root = Path(source_root)
    if not Path("/kaggle/input").exists():
        raise RuntimeError("Real EEG preparation executes on Kaggle CPU")
    root = prepare_sources(
        input_root, Path(tempfile.mkdtemp()) / "source", output, spec["supplement_sha256"]
    )
    parent_candidates = [
        p
        for p in Path(input_root).rglob("inputs.npz")
        if sha256(p) == spec["input_hashes"]["inputs.npz"]
    ]
    if len(parent_candidates) != 1:
        raise ValueError("Pinned Klados scoring cache absent or ambiguous")
    parent = parent_candidates[0]
    prefix = parent.with_name("prefix_inputs.npz")
    if sha256(prefix) != spec["input_hashes"]["prefix_inputs.npz"]:
        raise ValueError("Prefix hash mismatch")
    exposure = json.loads(
        (source_root / "docs/provenance/student_exposure_20261020.json").read_text()
    )
    lemon_sources = json.loads(
        (source_root / "docs/provenance/student_lemon_sources_20261020.json").read_text()
    )
    expected_headers = {row["participant"]: row["sha256"] for row in lemon_sources["headers"]}
    partition = json.loads((source_root / "docs/provenance/osf_partition.json").read_text())[
        "partitions"
    ]
    save_json(output / "exposure_manifest.json", exposure)
    data = {
        k: np.load(root / "klados" / f"klados_{k}.npy")
        for k in ["contaminated_eeg", "pure_eeg", "heog", "veog"]
    }
    full = [historical_native200_preprocess(data[k]) for k in ("contaminated_eeg", "pure_eeg")]
    eyes = historical_native200_preprocess(
        np.stack([data[k].reshape(53, -1, 5401)[:, 0] for k in ("heog", "veog")], axis=1)
    )
    rows = []
    index = []
    native = {split: [] for split in ("train", "val", "test")}

    def append(
        split,
        domain,
        record,
        x,
        target,
        e,
        mask,
        em,
        kind,
        start,
        identity_target=None,
        detail=None,
    ):
        number = len(rows)
        path = output / "arrays" / f"{number:05d}.npz"
        atomic_npz(
            path,
            dict(
                x=x,
                target=target,
                eyes=e,
                mask=mask,
                eog_mask=em,
                identity_target=target if identity_target is None else identity_target,
                sample_rate=np.array(200),
                reference_kind=np.array(kind),
                domain=np.array(domain),
            ),
        )
        rows.append(path)
        index.append(
            dict(
                path=path.relative_to(output).as_posix(),
                sha256=sha256(path),
                split=split,
                domain=domain,
                record=str(record),
                kind=kind,
                start=int(start),
                reference_qualified=kind in ("paired", "controlled", "controlled_challenge"),
                detail=detail,
            )
        )

    parity = []
    with (
        np.load(parent, allow_pickle=False) as cache,
        np.load(prefix, allow_pickle=False) as prefixes,
    ):
        for split in ("train", "val", "test"):
            streams = {}
            keys = cache[split + "_keys"].astype(int)
            for record in sorted(set(keys[:, 0])):
                selected = np.flatnonzero(keys[:, 0] == record)
                selected = selected[np.argsort(keys[selected, 1])]
                if keys[selected, 1].tolist() != [2000, 3024, 4048]:
                    raise ValueError("Pinned window starts differ")
                if prefixes[str(record) + "_raw"].shape != (19, 2000):
                    raise ValueError("Pinned raw prefix differs")
                raw = np.concatenate(
                    [prefixes[str(record) + "_raw"]] + [cache[split + "_raw"][i] for i in selected],
                    axis=-1,
                )
                target = full[1][record].copy()
                target[:, 2000:5072] = np.concatenate(
                    [cache[split + "_clean"][i] for i in selected], axis=-1
                )
                ocular = np.concatenate(
                    [prefixes[str(record) + "_eyes"]]
                    + [cache[split + "_eyes"][i] for i in selected],
                    axis=-1,
                )
                streams[record] = (raw, target, ocular)
            for i, (record, start) in enumerate(cache[split + "_keys"].astype(int)):
                # Retain the existing audited float32 source-comparison bound;
                # actual student scoring samples are immutable cached bytes.
                for name, current in [
                    ("raw", full[0][record, :, start : start + 1024]),
                    ("clean", full[1][record, :, start : start + 1024]),
                    ("eyes", eyes[record, :, start : start + 1024]),
                ]:
                    detail = verify_source_waveform(current, cache[split + "_" + name][i])
                    parity.append(
                        dict(split=split, record=int(record), start=int(start), kind=name, **detail)
                    )
                raw, target, ocular = streams[record]
                begin = start - 512
                x = raw[:, begin : start + 1024]
                s = target[:, begin : start + 1024]
                if not np.array_equal(x[:, -1024:], cache[split + "_raw"][i]) or not np.array_equal(
                    s[:, -1024:], cache[split + "_clean"][i]
                ):
                    raise AssertionError("Pinned scoring bytes changed")
                append(
                    split,
                    "klados",
                    record,
                    x,
                    s,
                    ocular[:, begin : start + 1024],
                    np.ones(19, bool),
                    np.ones(2, bool),
                    "paired",
                    start,
                )
    save_json(output / "source_cache_parity.json", json_safe(parity))
    for path in sorted((root / "Dataset1_OSF").rglob("*_prep.set")):
        pid = "osf:" + path.stem.split("_")[1]
        if pid not in partition:
            raise ValueError("Unpartitioned OSF participant")
        allocation = partition[pid]
        split = (
            "test"
            if allocation["role"] == "confirmation"
            else ("val" if allocation["fold"] == 0 else "train")
        )
        trials, metadata = osf_trials(path)
        windows = []
        coverage = []
        metadata["stored_student_references"] = ["HEOG", "VEOG"]
        metadata["stored_student_reference_processing"] = (
            "Raw named measured H/V, independently preprocessed .5-40 Hz and resampled to 200 Hz; not the separate resampling-only evaluation_eyes alias"
        )
        # Fixed chronological two windows per trial; all conditions retained as native,
        # only condition 1 rest can act as preservation proxy/controlled recipient.
        for trial in trials:
            starts = list(range(0, min(trial["eeg"].shape[-1] - 1536 + 1, 3072), 1536))
            coverage.append(
                dict(
                    trial_index=trial["index"],
                    condition=trial["condition"],
                    block=trial["block"],
                    available_samples=trial["eeg"].shape[-1],
                    selected_starts=starts,
                    policy="first two complete chronological 1536-sample windows",
                    excluded_reason=(
                        "shorter than context+scored window"
                        if not starts
                        else "remaining samples outside bounded first-pass coverage"
                    ),
                )
            )
            for start in starts:
                x, mask = canonical(
                    trial["eeg"][:, start : start + 1536], metadata["channel_names"]
                )
                e = trial["eyes"][:, start : start + 1536]
                windows.append(
                    dict(
                        x=x,
                        eyes=e,
                        mask=mask,
                        eog_mask=np.ones(2, bool),
                        start=start,
                        preservation_eligible=trial["condition"] == 1,
                        condition=trial["condition"],
                        trial_index=trial["index"],
                        block=trial["block"],
                    )
                )
        metadata["trial_window_coverage"] = coverage
        native[split].append(dict(record=pid + ":" + path.stem, windows=windows, metadata=metadata))
        event(
            output, event="osf_source_prepared", participant=pid, split=split, windows=len(windows)
        )
    for split, participants in exposure["lemon"].items():
        for participant in participants:
            item = lemon_record(
                participant, Path(tempfile.mkdtemp(prefix="lemon-")), expected_headers[participant]
            )
            native[split].append(item)
            event(
                output,
                event="lemon_source_prepared",
                participant=participant,
                split=split,
                windows=len(item["windows"]),
            )
    save_json(
        output / "native_source_manifest.json",
        json_safe(
            {
                split: [dict(record=r["record"], metadata=r["metadata"]) for r in records]
                for split, records in native.items()
            }
        ),
    )
    rng = np.random.default_rng(42)
    for split, records in native.items():
        for i, record in enumerate(records):
            domain = "lemon" if record["record"].startswith("sub-") else "osf"
            donors = [
                r
                for r in records
                if (r["record"].startswith("sub-") == (domain == "lemon"))
                and r["record"].split(":study")[0] != record["record"].split(":study")[0]
            ]
            if not donors:
                raise ValueError("No participant-separated ocular donor")
            donor = donors[i % len(donors)]
            for w, window in enumerate(record["windows"]):
                x = window["x"]
                e = window["eyes"]
                mask = window["mask"]
                em = window["eog_mask"]
                provenance = {
                    key: window[key]
                    for key in ("condition", "trial_index", "block")
                    if key in window
                }
                if window["preservation_eligible"]:
                    append(
                        split,
                        domain,
                        record["record"],
                        x,
                        x,
                        e,
                        mask,
                        em,
                        "native",
                        window["start"],
                        detail={"native_clean_truth": False, **provenance},
                    )
                    donor_window = donor["windows"][w % len(donor["windows"])]
                    de = donor_window["eyes"]
                    for challenge in [False, True] if split != "train" else [False]:
                        dirty, detail = injection(x, de, mask, rng, challenge)
                        detail.update(
                            donor=donor["record"],
                            donor_window_index=w % len(donor["windows"]),
                            recipient_provenance=provenance,
                        )
                        append(
                            split,
                            domain,
                            record["record"],
                            dirty,
                            x,
                            de,
                            mask,
                            em,
                            "controlled_challenge" if challenge else "controlled",
                            window["start"],
                            detail=detail,
                        )
                else:
                    # Keep native ocular trials for offline before/after association only.
                    append(
                        split,
                        domain,
                        record["record"],
                        x,
                        x,
                        e,
                        mask,
                        em,
                        "native_observation",
                        window["start"],
                        detail={
                            "identity_supervision": False,
                            "native_clean_truth": False,
                            **provenance,
                        },
                    )
    save_json(
        output / "dataset_index.json",
        dict(
            rows=index,
            preprocessing="prepared 200 Hz .5-40 Hz; not a raw hardware causal preprocessing claim",
            context=512,
            scored=1024,
            pseudotargets_used=False,
            native_truth=False,
            teacher_validation_required=True,
        ),
    )
    event(
        output,
        event="data_preparation_complete",
        examples=len(index),
        counts={s: sum(r["split"] == s for r in index) for s in ("train", "val", "test")},
    )
    return index
