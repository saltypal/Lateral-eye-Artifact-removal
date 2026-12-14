"""Bounded original-source teacher validation before student supervision opens."""

from pathlib import Path
import json
import numpy as np
from ..data import save_json
from ..campaign_contracts import event, json_safe, REGIONS
from ..selected_mode_teacher import load_frozen
from ..teacher_validation_campaign import _decompose
from .training import load_rows
from .evaluation import snr, preservation


def run(prepared, output, checkpoint, checkpoint_sha256):
    prepared = Path(prepared)
    output = Path(output)
    teacher = load_frozen(checkpoint, checkpoint_sha256)
    rows = []
    # Validation only: confirmation is reserved for frozen student evaluation.
    selected = {}
    for row in load_rows(prepared, "val"):
        if row["kind"] in ("paired", "controlled", "native"):
            selected.setdefault((row["domain"], row["record"], row["kind"]), row)
    for key, row in selected.items():
        a = row["arrays"]
        ids = [i for i in REGIONS["frontal"] if a["mask"][i]]
        x = a["x"][:, -1024:]
        s = a["target"][:, -1024:]
        e = a["eyes"][:, -1024:]
        if not a["eog_mask"].all():
            rows.append(
                dict(
                    domain=row["domain"],
                    record=row["record"],
                    kind=row["kind"],
                    qualified=False,
                    status="unsupported_missing_HEOG",
                    native_pseudotargets_allowed=False,
                )
            )
            continue
        predictions = []
        candidate_predictions = []
        all_valid = True
        for values in (x, s):
            modes, residual, valid, diagnostics = _decompose(values[ids], 5000)
            all_valid = all_valid and bool(valid.all())
            prediction, detail = teacher.predict(values[ids], modes, e, valid, 0.95)
            full = values.copy()
            full[ids] = prediction["historical_original"]
            predictions.append(full)
            candidate = values.copy()
            candidate[ids] = prediction["selected_mode_historical"]
            candidate_predictions.append(candidate)
        y, z = predictions
        mask = a["mask"]
        p = preservation(s[mask], z[mask])
        qualified = bool(
            all_valid
            and p["relative_rms_modification"] <= 0.01
            and p["covariance_error"] <= 0.02
            and all(
                p["bands"][i]["worst_abs_db"] is not None and p["bands"][i]["worst_abs_db"] <= 0.5
                for i in (2, 3)
            )
        )
        result = dict(
            domain=row["domain"],
            record=row["record"],
            kind=row["kind"],
            qualified=qualified,
            audited_teacher="historical_original",
            secondary_candidate="selected_mode_historical",
            reconstruction=snr(s, y, mask) if row["reference_qualified"] else None,
            preservation=p,
            selected_mode_candidate_reconstruction=(
                snr(s, candidate_predictions[0], mask) if row["reference_qualified"] else None
            ),
            selected_mode_candidate_preservation=preservation(
                s[mask], candidate_predictions[1][mask]
            ),
            all_vmd_channels_converged=all_valid,
            nonfrontal="identity: archived ASR recipes not preservation-qualified",
            native_pseudotargets_allowed=False,
            scope="one first chronological validation window per recording/kind; not full native qualification",
        )
        rows.append(result)
        event(
            output,
            event="teacher_audit_record",
            domain=row["domain"],
            record=row["record"],
            kind=row["kind"],
            qualified=qualified,
        )
    result = dict(
        execution_complete=True,
        rows=rows,
        threshold=0.95,
        K=3,
        alpha=2000,
        native_pseudotargets_qualified=False,
        pseudotargets_used=False,
        training_protocol="paired Klados and declared controlled-recipient targets; native preservation identity only",
        limitation="Bounded teacher audit does not qualify native distillation; missing HEOG is not synthesized",
    )
    save_json(output / "teacher_validation.json", json_safe(result))
    return result
