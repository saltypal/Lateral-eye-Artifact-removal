"""Metadata-only prospective coverage and benefit gates; no EEG computation."""

import json
from pathlib import Path


def participant(record, domain):
    return record.split(":study")[0] if domain == "osf" else str(record)


def validate_index(prepared, source_root):
    prepared = Path(prepared)
    source_root = Path(source_root)
    rows = json.loads((prepared / "dataset_index.json").read_text())["rows"]
    exposure = json.loads((prepared / "exposure_manifest.json").read_text())
    partition = json.loads((source_root / "docs/provenance/osf_partition.json").read_text())[
        "partitions"
    ]
    coverage = {}
    seen = {domain: set() for domain in ("klados", "osf", "lemon")}
    for split, count in [("train", 37), ("val", 8), ("test", 8)]:
        actual = {
            participant(r["record"], "klados")
            for r in rows
            if r["domain"] == "klados" and r["split"] == split and r["kind"] == "paired"
        }
        if len(actual) != count:
            raise ValueError("Klados split coverage differs")
        if actual & seen["klados"]:
            raise ValueError("Klados recording split overlap")
        seen["klados"].update(actual)
        coverage[split] = {"klados": len(actual)}
        for domain in ("osf", "lemon"):
            expected = (
                set(exposure["lemon"][split])
                if domain == "lemon"
                else {
                    p
                    for p, a in partition.items()
                    if (
                        "test"
                        if a["role"] == "confirmation"
                        else ("val" if a["fold"] == 0 else "train")
                    )
                    == split
                }
            )
            expected_count = (
                {"train": 12, "val": 4, "test": 4}
                if domain == "lemon"
                else {"train": 24, "val": 7, "test": 8}
            )[split]
            if len(expected) != expected_count or expected & seen[domain]:
                raise ValueError("Frozen participant counts/disjointness differ")
            seen[domain].update(expected)
            for kind in (
                ("native", "controlled")
                if split == "train"
                else ("native", "controlled", "controlled_challenge")
            ):
                actual = {
                    participant(r["record"], domain)
                    for r in rows
                    if r["domain"] == domain and r["split"] == split and r["kind"] == kind
                }
                if actual != expected:
                    raise ValueError(
                        f"{domain} {split} {kind} participant coverage differs: missing={sorted(expected-actual)}, extra={sorted(actual-expected)}"
                    )
            coverage[split][domain] = len(expected)
    return coverage


def controlled_benefit(summary):
    pools = summary["pools"]
    if not all(domain + ":controlled" in pools for domain in ("osf", "lemon")):
        return False
    relevant = [
        row
        for name, row in pools.items()
        if name.startswith(("osf:controlled", "lemon:controlled"))
    ]
    return bool(relevant and all(row["snr_db"] > row["input_snr_db"] for row in relevant))
