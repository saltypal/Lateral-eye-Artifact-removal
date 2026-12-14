"""Reconstruct a scored validation pair from saved arrays; no model execution."""

import csv
from pathlib import Path
import numpy as np
from .campaign_contracts import REGIONS


def reconstruct(output, pair_id):
    output = Path(output)
    with (output / "validation_pairs.csv").open(newline="", encoding="utf-8-sig") as stream:
        matches = [r for r in csv.DictReader(stream) if r["pair_id"] == pair_id]
    if len(matches) != 1:
        raise ValueError("Require exactly one saved pair ID")
    row = matches[0]
    if int(row["failed_records"]):
        raise ValueError("Pair contains failed components; not an accepted cleaning output")
    with np.load(output / "validation_evaluation_inputs.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    prediction = arrays["raw"].astype(float).copy()
    counterfactual = arrays["clean"].astype(float).copy()
    with np.load(output / "validation_effective_components.npz", allow_pickle=False) as archive:
        for domain, key in [("frontal", row["front_id"]), ("nonfrontal", row["back_id"])]:
            if key == "identity":
                continue
            for field, destination in [("dirty", prediction), ("clean", counterfactual)]:
                values = archive[key + "-" + field]
                if (
                    values.shape != destination[:, REGIONS[domain]].shape
                    or not np.isfinite(values).all()
                ):
                    raise ValueError("Saved regional array failed shape/finite checks")
                destination[:, REGIONS[domain]] = values
    arrays.update(prediction=prediction, clean_output=counterfactual)
    return arrays
