"""Frozen-model OSF replay export and reference-estimator mechanism diagnostics.

Real EEG runs on Kaggle. Oracle branches are evaluation controls, not deployable
EEG-only methods. No neural network is trained or selected on external data.
"""

from pathlib import Path
import hashlib
import json
import shutil
import time
import zipfile

import numpy as np
import torch

from .regional_bigru_campaign import load_rows
from .regional_external_validation import load_frozen_models, FixedASR, PILOTS, F, NF, digest
from .preparation import canonical, NAMES
from ..data import osf_trials
from ..regional_teacher_v2.frontal import DecompositionCache
from ..regional_teacher_v2.model import features


CONFIG = dict(sample_rate=200, frontal_indices=F, vmd=dict(tolerance=1e-6, max_iterations=5000))


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")


def tensor(x):
    return torch.as_tensor(np.asarray(x)[None], dtype=torch.float32)


def pooled(reference, prediction):
    s = float(np.square(np.asarray(reference, float)).sum())
    e = float(np.square(np.asarray(reference, float) - prediction).sum())
    return dict(
        signal_energy=s,
        error_energy=e,
        snr_db=float(10 * np.log10(s / e)) if s and e else None,
        perfect_reconstruction=bool(s and e == 0),
    )


def association_metrics(eeg, eyes):
    """Signed Pearson association per channel and measured ocular axis."""
    eeg = np.asarray(eeg, float)
    eyes = np.asarray(eyes, float)
    result = []
    for channel in range(eeg.shape[0]):
        axes = []
        for axis in range(2):
            x = eeg[channel] - eeg[channel].mean()
            y = eyes[axis] - eyes[axis].mean()
            denominator = float(np.linalg.norm(x) * np.linalg.norm(y))
            value = float(x @ y / denominator) if denominator > 1e-20 else None
            axes.append(dict(signed=value, absolute=None if value is None else abs(value)))
        result.append(dict(channel=channel, heog=axes[0], veog=axes[1]))
    return result


def calibration_matrix(predicted, measured):
    """One fixed train-only two-axis calibration; no validation parameter sweep."""
    p = np.concatenate(predicted, axis=-1).astype(float)
    e = np.concatenate(measured, axis=-1).astype(float)
    gram = p @ p.T
    ridge = 1e-4 * max(float(np.trace(gram) / 2), 1e-30)
    return np.linalg.solve(gram + ridge * np.eye(2), (e @ p.T).T).T


def frozen_cache(destination, prior, source_sha):
    cache = DecompositionCache(destination, CONFIG, source_sha)
    shutil.copytree(prior, cache.output, dirs_exist_ok=True)
    return cache


def diagnose(rows, model, teacher, cache, output):
    training_predictions = []
    training_eyes = []
    collected = {}
    records = []
    val_estimated = []
    val_clean_estimated = []
    val_eyes = []
    val_raw = []
    with torch.inference_mode():
        for split in ("train", "val"):
            for row in rows[split]:
                x, s, eyes = row["x"], row["target"], row["eyes"][:, -1024:]
                modes = cache.get(x[F, -1024:], (3, 2000), "eeg_input")[0]
                clean_modes = cache.get(s[F, -1024:], (3, 2000), "eeg_input")[0]
                estimated = model(tensor(x), tensor(row["mask"]), tensor(modes))
                clean = model(tensor(s), tensor(row["mask"]), tensor(clean_modes))
                pred = estimated["estimated_eog"][0].numpy()
                if split == "train":
                    training_predictions.append(pred)
                    training_eyes.append(eyes)
                    continue
                collected.setdefault("references", []).append(s[F, -1024:])
                raw = tensor(x[F, -1024:])
                m = tensor(modes)
                e = tensor(eyes)
                p = tensor(pred)
                oracle = teacher(raw, m, e)
                estimated_teacher = teacher(raw, m, p)
                _, _, _, pbeta, prefs = features(raw, m, p)
                _, _, _, obeta, orefs = features(raw, m, e)

                def subtract(gains, beta, refs, gate):
                    return (
                        raw - torch.einsum("bca,bat->bct", gains * beta, refs) * gate[:, None, None]
                    )[0].numpy()

                branches = {
                    "estimated": estimated["cleaned"][0, F].numpy(),
                    "measured_eog_oracle": oracle["cleaned"][0].numpy(),
                    "measured_H_estimated_V": teacher(raw, m, torch.cat((e[:, :1], p[:, 1:]), 1))[
                        "cleaned"
                    ][0].numpy(),
                    "estimated_H_measured_V": teacher(raw, m, torch.cat((p[:, :1], e[:, 1:]), 1))[
                        "cleaned"
                    ][0].numpy(),
                    "estimated_refs_oracle_gate": subtract(
                        estimated_teacher["gains"], pbeta, prefs, oracle["gate"]
                    ),
                    "estimated_refs_oracle_gains_and_gate": subtract(
                        oracle["gains"], pbeta, prefs, oracle["gate"]
                    ),
                    "oracle_refs_estimated_gains_and_gate": subtract(
                        estimated_teacher["gains"], obeta, orefs, estimated_teacher["gate"]
                    ),
                }
                for label, wave in branches.items():
                    collected.setdefault(label, []).append(wave)
                val_estimated.append(pred)
                val_clean_estimated.append(clean["estimated_eog"][0].numpy())
                val_eyes.append(eyes)
                val_raw.append(x[F, -1024:])
                clean_teacher = teacher(
                    tensor(s[F, -1024:]), tensor(clean_modes), clean["estimated_eog"]
                )
                clean_oracle = teacher(tensor(s[F, -1024:]), tensor(clean_modes), e)
                records.append(
                    dict(
                        record=row["row"]["record"],
                        start=row["row"]["start"],
                        estimated_dirty_gate=float(estimated_teacher["gate"].item()),
                        oracle_dirty_gate=float(oracle["gate"].item()),
                        estimated_clean_gate=float(clean_teacher["gate"].item()),
                        oracle_clean_gate=float(clean_oracle["gate"].item()),
                        clean_input_relative_rms=float(
                            np.linalg.norm(clean["cleaned"][0, F].numpy() - s[F, -1024:])
                            / max(np.linalg.norm(s[F, -1024:]), 1e-30)
                        ),
                        estimated_clean_eog_rms=np.sqrt(
                            np.mean(clean["estimated_eog"][0].numpy().astype(float) ** 2, axis=-1)
                        ).tolist(),
                    )
                )
    matrix = calibration_matrix(training_predictions, training_eyes)
    calibrated_clean_signal = 0.0
    calibrated_clean_error = 0.0
    with torch.inference_mode():
        for row in rows["val"]:
            x = row["x"]
            modes = cache.get(x[F, -1024:], (3, 2000), "eeg_input")[0]
            pred = model(tensor(x), tensor(row["mask"]), tensor(modes))["estimated_eog"][0].numpy()
            corrected = teacher(tensor(x[F, -1024:]), tensor(modes), tensor(matrix @ pred))[
                "cleaned"
            ][0].numpy()
            collected.setdefault("train_only_two_axis_calibration", []).append(corrected)
            s = row["target"]
            clean_modes = cache.get(s[F, -1024:], (3, 2000), "eeg_input")[0]
            clean_pred = model(tensor(s), tensor(row["mask"]), tensor(clean_modes))[
                "estimated_eog"
            ][0].numpy()
            clean_corrected = teacher(
                tensor(s[F, -1024:]), tensor(clean_modes), tensor(matrix @ clean_pred)
            )["cleaned"][0].numpy()
            clean_score = pooled(s[F, -1024:], clean_corrected)
            calibrated_clean_signal += clean_score["signal_energy"]
            calibrated_clean_error += clean_score["error_energy"]
    reference = np.concatenate(collected.pop("references"), axis=-1)
    scores = {
        name: pooled(reference, np.concatenate(waves, axis=-1)) for name, waves in collected.items()
    }
    nf_signal = sum(
        float(np.square(row["target"][NF, -1024:].astype(float)).sum()) for row in rows["val"]
    )
    nf_error = sum(
        float(np.square(row["x"][NF, -1024:].astype(float) - row["target"][NF, -1024:]).sum())
        for row in rows["val"]
    )
    whole = {
        name: dict(
            signal_energy=v["signal_energy"] + nf_signal,
            error_energy=v["error_energy"] + nf_error,
            snr_db=float(
                10 * np.log10((v["signal_energy"] + nf_signal) / (v["error_energy"] + nf_error))
            ),
        )
        for name, v in scores.items()
    }
    estimated = np.concatenate(val_estimated, axis=-1)
    clean_estimated = np.concatenate(val_clean_estimated, axis=-1)
    measured = np.concatenate(val_eyes, axis=-1)
    raw_frontal = np.concatenate(val_raw, axis=-1)
    eog_quality = {}
    for name, prediction in [
        ("dirty_input_estimator", estimated),
        ("clean_input_estimator", clean_estimated),
    ]:
        eog_quality[name] = dict(axes=[])
        for axis, label in enumerate(("HEOG", "VEOG")):
            a = prediction[axis].astype(float)
            b = measured[axis].astype(float)
            denom = float(np.linalg.norm(a - a.mean()) * np.linalg.norm(b - b.mean()))
            corr = float((a - a.mean()) @ (b - b.mean()) / denom) if denom > 1e-20 else None
            eog_quality[name]["axes"].append(
                dict(
                    axis=label,
                    correlation=corr,
                    normalized_mse=float(np.square(a - b).sum() / max(np.square(b).sum(), 1e-30)),
                    predicted_rms=float(np.sqrt(np.mean(a * a))),
                    measured_rms=float(np.sqrt(np.mean(b * b))),
                )
            )
    after_associations = {}
    for name, waves in collected.items():
        if name == "train_only_two_axis_calibration":
            continue
        after_associations[name] = association_metrics(np.concatenate(waves, axis=-1), measured)
    before_associations = association_metrics(raw_frontal, measured)
    save_json(
        output / "estimated_eog_diagnostics.json",
        dict(
            frontal_validation=scores,
            window_gate_diagnostics=records,
            whole_head_validation_nf_bypass=whole,
            estimated_reference_quality=eog_quality,
            frontal_heog_veog_correlation_before=before_associations,
            frontal_heog_veog_correlation_after=after_associations,
            calibrated_clean_input_frontal_relative_rms=float(
                np.sqrt(calibrated_clean_error / max(calibrated_clean_signal, 1e-30))
            ),
            calibration_matrix=matrix.tolist(),
            calibration_fit_split="37 training recordings only",
            neural_network_retrained=False,
            oracle_controls_deployable=False,
            limitation="Development-exposed validation; oracle controls use measured EOG only for diagnosis. No10dB gain is implied.",
        ),
    )
    print("ESTIMATED_EOG_DIAGNOSTICS", json.dumps(scores), flush=True)


def export_osf(source_root, models, teacher, cache, source_hashes, label_manifest, output):
    folder = output / "osf_replay"
    waveforms = folder / "waveforms"
    waveforms.mkdir(parents=True)
    audits = []
    calibrations = []
    asr = FixedASR()
    with torch.inference_mode():
        for record in PILOTS:
            path = next(Path(source_root).rglob(record.split(":")[-1] + ".set"))
            if digest(path) != source_hashes[record]:
                raise ValueError("OSF source hash mismatch")
            trials, metadata = osf_trials(path)
            prefix, mask = canonical(trials[0]["eeg"][:, :1600], metadata["channel_names"])
            fitted = None
            try:
                fitted, audit = asr.fit(prefix, [i for i in NF if mask[i]])
            except Exception as error:
                audit = dict(failed=str(error))
            calibrations.append(
                dict(
                    record=record, source_trial=0, source_samples=[0, prefix.shape[-1]], audit=audit
                )
            )
            for trial in trials:
                if trial["eeg"].shape[-1] < 1536:
                    audits.append(
                        dict(record=record, trial=trial["index"], excluded="shorter than1536")
                    )
                    continue
                x, mask = canonical(trial["eeg"][:, :1536], metadata["channel_names"])
                positions = [j for j, i in enumerate(F) if mask[i]]
                modes = np.zeros((7, 3, 1024), np.float32)
                modes[positions] = cache.get(
                    x[[F[j] for j in positions], -1024:],
                    (3, 2000),
                    "external_dirty_" + "_".join(map(str, positions)),
                )[0]
                eyes = trial["eyes"][:, :1536]
                outputs = {
                    name: model(
                        tensor(x),
                        tensor(mask),
                        tensor(modes) if model.candidate == "estimated_eog" else None,
                    )["cleaned"][0].numpy()
                    for name, model in models.items()
                }
                y = x[:, -1024:].copy()
                y[F] = teacher(tensor(y[F]), tensor(modes), tensor(eyes[:, -1024:]))["cleaned"][
                    0
                ].numpy()
                outputs["superfrontal_measured_eog"] = y
                repaired = None
                if fitted is not None and trial["index"] > 0:
                    repaired = asr.replay(fitted, x[:, -1024:])
                for method, y in outputs.items():
                    for variant in ("nf_bypass", "asr30_strength0p5"):
                        if variant != "nf_bypass" and repaired is None:
                            continue
                        clean = y.copy()
                        if variant != "nf_bypass":
                            clean[[i for i in NF if mask[i]]] = repaired
                        name = (
                            method
                            + "__"
                            + variant
                            + "-record-"
                            + record.replace(":", "_")
                            + "-trial"
                            + str(trial["index"])
                            + ".npz"
                        )
                        arrays = dict(
                            raw=x[:, -1024:],
                            output=clean,
                            eog=eyes[:, -1024:],
                            mask=mask,
                            eog_mask=np.ones(2, bool),
                            sample_rate=np.array(200),
                            reference_kind=np.array("native_observation"),
                            domain=np.array("osf"),
                            participant=np.array(":".join(record.split(":")[:2])),
                            trial_index=np.array(trial["index"]),
                            trial_condition=np.array(trial["condition"]),
                            source_sample_start=np.array(512),
                        )
                        if trial["artifact_classes"] is not None:
                            arrays["artifact_classes"] = trial["artifact_classes"][512:1536]
                        np.savez_compressed(waveforms / name, **arrays)
                audits.append(
                    dict(
                        record=record,
                        trial=trial["index"],
                        condition=trial["condition"],
                        source_samples=[512, 1536],
                        native_snr_available=False,
                        missing_electrodes=[name for name, ok in zip(NAMES, mask) if not ok],
                        sample_labels_available=trial["artifact_classes"] is not None,
                        asr_available=repaired is not None,
                    )
                )
            print("OSF_REPLAY_EXPORTED", record, len(trials), flush=True)
    shutil.copy2(label_manifest, folder / "label_provenance.json")
    save_json(folder / "trial_audit.json", audits)
    save_json(folder / "calibration_audit.json", calibrations)
    files = [
        dict(path=p.relative_to(folder).as_posix(), sha256=digest(p), bytes=p.stat().st_size)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    ]
    save_json(
        folder / "artifact_manifest.json",
        dict(
            complete=True,
            files=files,
            scope="Recorded OSF scored tails2.56–7.68s; independenttrialreplays; nativeSNRunavailable",
        ),
    )
    with zipfile.ZipFile(output / "osf_replay.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in folder.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(folder).as_posix())


def run(
    target_root,
    training_root,
    checkpoint,
    source_root,
    prior_external_cache,
    label_manifest,
    output,
    spec,
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    models, teacher = load_frozen_models(training_root, checkpoint, spec)
    training_spec = json.loads((Path(training_root) / "run_spec.json").read_text())
    cache = frozen_cache(
        output / "training_modes",
        Path(training_root) / "mode_cache",
        training_spec["expected_source_sha256"],
    )
    diagnose(load_rows(target_root), models["estimated_eog_seed42"], teacher, cache, output)
    cache = frozen_cache(output / "osf_modes", prior_external_cache, spec["external_module_sha256"])
    export_osf(
        source_root,
        models,
        teacher,
        cache,
        spec["expected_osf_source_hashes"],
        label_manifest,
        output,
    )
    save_json(
        output / "completion.json",
        dict(
            status="complete",
            trained=False,
            measured_eog_student_input=False,
            native_clean_truth=False,
            source_module_sha256=digest(__file__),
        ),
    )
