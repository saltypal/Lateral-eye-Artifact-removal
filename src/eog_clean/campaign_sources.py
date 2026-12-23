"""Source calibration recovery, independently verified against pinned scored windows."""

import json
import tempfile
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath
import numpy as np
from .data import sha256, save_json
from scipy.signal import butter, sosfiltfilt
from .campaign_contracts import atomic_npz, records


def historical_native200_preprocess(values):
    """Original 200 Hz cache formula: preserve source dtype through odd padding.

    float32 odd-extension arithmetic precedes scipy's float64 SOS filtering.
    Promoting the input before padding changes the historical cache bytes.
    """
    values = np.asarray(values)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite historical source samples")
    sos = butter(4, [0.5, 40], fs=200, btype="bandpass", output="sos")
    return sosfiltfilt(sos, values, axis=-1).astype(np.float32)


def verify_source_waveform(current, archived):
    """Check identity at the archived waveform scale; keep pointwise ULP diagnostic.

    This audit never replaces scoring samples. Exact source/cache hashes remain
    mandatory, and all denoisers consume the immutable archived scoring bytes.
    """
    current = np.asarray(current)
    archived = np.asarray(archived)
    if (
        current.shape != archived.shape
        or current.size == 0
        or current.dtype != np.float32
        or archived.dtype != np.float32
        or not np.isfinite(current).all()
        or not np.isfinite(archived).all()
    ):
        raise ValueError("Source waveform axes, float32 dtype or finiteness differ")
    reference = archived.astype(np.float64)
    difference = current.astype(np.float64) - reference
    rms = float(np.sqrt(np.mean(reference**2)))
    error_rms = float(np.sqrt(np.mean(difference**2)))
    maximum_error = float(np.max(np.abs(difference)))
    relative_rms = error_rms / rms if rms > 0 else (0.0 if error_rms == 0 else float("inf"))
    spacing = float(np.spacing(np.float32(rms)))
    bound = max(spacing, float(np.nextafter(np.float32(0), np.float32(1))))
    sample_bounds = np.maximum(bound, np.abs(np.spacing(archived)))
    maximum_ulp = float(np.max(np.testing.assert_array_max_ulp(current, archived, maxulp=np.inf)))
    zero_exact = bool(np.array_equal(current, archived)) if rms == 0 else None
    passed = bool(
        np.isfinite(sample_bounds).all()
        and np.all(np.abs(difference) <= sample_bounds)
        and relative_rms <= np.finfo(np.float32).eps
        and (rms > 0 or zero_exact)
    )
    detail = dict(
        waveform_parity_passed=passed,
        ulp1_passed=maximum_ulp <= 1,
        maximum_float32_ulp_difference=maximum_ulp,
        different_float32_values=int(np.count_nonzero(current != archived)),
        max_absolute_error=maximum_error,
        archived_waveform_rms=rms,
        error_rms=error_rms,
        relative_rms_error=relative_rms,
        max_absolute_error_bound=bound,
        relative_rms_error_bound=float(np.finfo(np.float32).eps),
        maximum_error_over_sample_bound=float(np.max(np.abs(difference) / sample_bounds)),
        zero_reference_exact_identity=zero_exact,
        parity_policy="sample error <= max(one float32 spacing at sample, one spacing at archived RMS) and relative RMS <= float32 epsilon; zero reference requires exact zero identity",
        pointwise_ulp_is_diagnostic_only=True,
    )
    if not passed:
        raise AssertionError("Source waveform parity failed: " + json.dumps(detail))
    return detail


def extract_declared_klados(archive, declaration, destination, audit=None):
    """Resolve one shared archive root, then verify every exact declared Klados path."""
    destination = Path(destination).resolve()
    entries = []
    names = set()
    for entry in declaration["files"]:
        name = entry["path"]
        relative = PurePosixPath(name)
        if "klados" not in relative.parts:
            continue
        if (
            relative.is_absolute()
            or relative.parts[0] != "klados"
            or ".." in relative.parts
            or "\\" in name
            or any(":" in part for part in relative.parts)
            or relative.as_posix() != name
        ):
            raise ValueError("Unsafe declared Klados path: " + name)
        if name in names:
            raise ValueError("Duplicate declared Klados path: " + name)
        names.add(name)
        entries.append(entry)
    if not entries:
        raise ValueError("Source manifest declares no Klados files")
    with zipfile.ZipFile(archive) as stream:
        members = stream.infolist()
        common_roots = None
        for entry in entries:
            name = entry["path"]
            roots = set()
            for member in members:
                candidate = member.filename
                if candidate == name:
                    roots.add("")
                elif candidate.endswith("/" + name):
                    roots.add(candidate[: -len(name)])
            common_roots = roots if common_roots is None else common_roots & roots
        if not common_roots:
            raise ValueError(
                "Klados source files: no consistent ZIP root contains every declared full path"
            )
        if len(common_roots) != 1:
            raise ValueError(
                "Klados source files: ambiguous ZIP roots " + repr(sorted(common_roots))
            )
        root_prefix = next(iter(common_roots))
        if root_prefix:
            relative_root = PurePosixPath(root_prefix)
            if (
                relative_root.is_absolute()
                or ".." in relative_root.parts
                or "\\" in root_prefix
                or any(":" in part for part in relative_root.parts)
                or relative_root.as_posix() + "/" != root_prefix
            ):
                raise ValueError("Unsafe Klados archive root: " + root_prefix)
        if audit is not None:
            audit["archive_root_prefix"] = root_prefix
        for entry in entries:
            name = entry["path"]
            archive_name = root_prefix + name
            matches = [member for member in members if member.filename == archive_name]
            if len(matches) != 1:
                raise ValueError(
                    f"Klados source file {name}: expected one exact ZIP member, found {len(matches)}"
                )
            member = matches[0]
            if member.is_dir() or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(
                    "Klados source file " + name + ": ZIP member must be a regular file"
                )
            if member.file_size != entry["bytes"]:
                raise ValueError(
                    f'Klados source file {name}: declared bytes {entry["bytes"]}, ZIP bytes {member.file_size}'
                )
            path = (destination / name).resolve()
            if not path.is_relative_to(destination):
                raise ValueError("Klados extraction escapes destination: " + name)
            path.parent.mkdir(parents=True, exist_ok=True)
            with stream.open(member) as source, path.open("wb") as target:
                shutil.copyfileobj(source, target)
            actual_bytes = path.stat().st_size
            if actual_bytes != entry["bytes"]:
                raise ValueError(
                    f'Klados source file {name}: declared bytes {entry["bytes"]}, extracted bytes {actual_bytes}'
                )
            digest = sha256(path)
            if digest != entry["sha256"]:
                raise ValueError(
                    f'Klados source file {name}: SHA256 mismatch, expected {entry["sha256"]}, got {digest}'
                )
    return entries


def load_prefixes(input_root, output, caches):
    manifests = list(Path(input_root).rglob("source_manifest.json"))
    if len(manifests) != 1:
        raise ValueError("Require one original source manifest")
    path = manifests[0]
    declaration = json.loads(path.read_text(encoding="utf-8-sig"))
    archive = path.parent / declaration["archive"]["name"]
    if (
        archive.stat().st_size != declaration["archive"]["bytes"]
        or sha256(archive) != declaration["archive"]["sha256"]
    ):
        raise ValueError("Source archive identity differs")
    work = Path(tempfile.mkdtemp(prefix="campaign-klados-"))
    extraction_audit = {}
    files = extract_declared_klados(archive, declaration, work, extraction_audit)
    root = work / "klados"
    arrays = {
        k: np.load(root / f"klados_{k}.npy", mmap_mode="r", allow_pickle=False)
        for k in ["contaminated_eeg", "pure_eeg", "heog", "veog"]
    }
    dirty = arrays["contaminated_eeg"]
    clean = arrays["pure_eeg"]
    if dirty.shape != clean.shape or dirty.shape[:2] != (53, 19):
        raise ValueError("Original source shape differs")
    eyes = np.stack(
        [arrays[k].reshape(53, -1, dirty.shape[-1])[:, 0] for k in ["heog", "veog"]], axis=1
    )
    # Match the original whole-batch formula and preserve source dtype through padding.
    filtered = [historical_native200_preprocess(values) for values in [dirty, clean, eyes]]
    prefixes = {}
    audit = []
    for split, cache in caches.items():
        for record, indices in records(cache):
            # Historical cache prep filtered each complete source record before slicing.
            full = [values[record] for values in filtered]
            for index in indices:
                start = int(cache["keys"][index, 1])
                for kind, source in zip(["raw", "clean", "eyes"], full):
                    current = source[:, start : start + 1024]
                    original = cache[kind][index]
                    try:
                        detail = verify_source_waveform(current, original)
                    except AssertionError as error:
                        raise AssertionError(
                            f"Historical source identity differs: split={split}, record={record}, start={start}, branch={kind}; {error}"
                        ) from error
                    audit.append(
                        dict(split=split, record=record, start=start, branch=kind, **detail)
                    )
            prefixes[record] = (
                historical_native200_preprocess(dirty[record, :, :2000]),
                historical_native200_preprocess(eyes[record, :, :2000]),
            )
    save_json(
        Path(output) / "prefix_source_audit.json",
        dict(
            source_manifest_sha256=sha256(path),
            source_archive_sha256=sha256(archive),
            archive_root_prefix=extraction_audit["archive_root_prefix"],
            files=files,
            scoring="exact immutable cache bytes",
            calibration="first 2000 dirty samples filtered separately; no target calibration",
            preprocessing="original whole-batch native200 scipy butter4 SOS .5-40Hz; np.asarray preserves source dtype before odd padding; outputfloat32",
            bit_parity_claimed=False,
            scoring_bytes_changed=False,
            worst_relative_rms_error=max(row["relative_rms_error"] for row in audit),
            worst_max_error_over_bound=max(row["maximum_error_over_sample_bound"] for row in audit),
            pointwise_ulp1_failed_comparisons=sum(not row["ulp1_passed"] for row in audit),
            comparisons=audit,
        ),
    )
    atomic_npz(
        Path(output) / "prefix_inputs.npz",
        {f"{r}_{k}": v for r, p in prefixes.items() for k, v in zip(["raw", "eyes"], p)},
    )
    return prefixes
