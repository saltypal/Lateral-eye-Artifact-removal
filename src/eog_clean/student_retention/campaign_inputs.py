"""Resolve and verify the private Klados teacher-target input package."""

from __future__ import annotations

import json
import zipfile
from collections import Counter
from pathlib import Path

from ..data import sha256


def _verify_target_tree(root: Path, expected_index_sha256: str) -> dict:
    index_path = root / "dataset_index.json"
    if not index_path.is_file() or sha256(index_path) != expected_index_sha256:
        raise ValueError("Target dataset index is absent or does not match the audited hash")

    index = json.loads(index_path.read_text(encoding="utf-8"))
    rows = index.get("rows")
    if not isinstance(rows, list):
        raise ValueError("Target dataset index has no rows list")
    split_counts = Counter(row.get("split") for row in rows)
    expected_counts = {"train": 111, "val": 24}
    if dict(split_counts) != expected_counts:
        raise ValueError(f"Unexpected target split counts: {dict(split_counts)}")

    records = {
        split: {str(row.get("record")) for row in rows if row.get("split") == split}
        for split in ("train", "val")
    }
    if len(records["train"]) != 37 or len(records["val"]) != 8 or records["train"] & records["val"]:
        raise ValueError(
            "Target dataset recording split differs from the frozen Klados 37/8 allocation"
        )

    verified_paths = set()
    for row in rows:
        if row.get("domain") != "klados" or row.get("kind") != "paired":
            raise ValueError("Only paired Klados targets may enter this student campaign")
        relative = row.get("path")
        if not isinstance(relative, str) or not relative:
            raise ValueError("Target row has no relative waveform path")
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Target row path escapes its dataset directory")
        if not path.is_file() or path in verified_paths:
            raise ValueError(f"Target waveform is missing or duplicated: {relative}")
        if sha256(path) != row.get("sha256"):
            raise ValueError(f"Target waveform checksum mismatch: {relative}")
        verified_paths.add(path)

    return dict(
        index_sha256=expected_index_sha256,
        rows=len(rows),
        split_counts=dict(split_counts),
        train_recordings=len(records["train"]),
        validation_recordings=len(records["val"]),
        verified_waveform_files=len(verified_paths),
    )


def resolve_target_root(input_root, output_root, expected_index_sha256, expected_archive_sha256):
    """Resolve Kaggle's extracted dataset layout or a still-zipped upload.

    Kaggle dataset inputs may expose the ZIP contents as ordinary files. In that
    case the immutable index and each row's waveform hash establish identity.
    """
    input_root = Path(input_root).resolve()
    output_root = Path(output_root).resolve()
    matching_indexes = []
    for index_path in input_root.rglob("dataset_index.json"):
        try:
            if index_path.is_file() and sha256(index_path) == expected_index_sha256:
                matching_indexes.append(index_path)
        except OSError:
            continue

    if len(matching_indexes) == 1:
        target_root = matching_indexes[0].parent
        audit = _verify_target_tree(target_root, expected_index_sha256)
        audit.update(
            input_mode="kaggle-extracted-files", dataset_root=str(target_root), archive_sha256=None
        )
        return target_root, audit
    if len(matching_indexes) > 1:
        raise ValueError("Found multiple attached datasets with the audited target index")

    matching_archives = []
    for archive_path in input_root.rglob("*.zip"):
        try:
            if archive_path.is_file() and sha256(archive_path) == expected_archive_sha256:
                matching_archives.append(archive_path)
        except OSError:
            continue
    if len(matching_archives) != 1:
        visible = sorted(path.name for path in input_root.iterdir()) if input_root.is_dir() else []
        raise ValueError(
            "Could not resolve exactly one audited target package; "
            f"matching indexes={len(matching_indexes)}, "
            f"matching archives={len(matching_archives)}, input entries={visible[:30]}"
        )

    target_root = output_root / "verified-teacher-targets"
    target_root.mkdir(parents=True, exist_ok=False)
    archive_path = matching_archives[0]
    with zipfile.ZipFile(archive_path) as archive:
        expanded_bytes = sum(item.file_size for item in archive.infolist())
        if expanded_bytes > 2_000_000_000:
            raise ValueError("Unexpected expanded target archive size")
        for item in archive.infolist():
            destination = (target_root / item.filename).resolve()
            if not destination.is_relative_to(target_root):
                raise ValueError("Target archive contains an unsafe path")
        archive.extractall(target_root)

    audit = _verify_target_tree(target_root, expected_index_sha256)
    audit.update(
        input_mode="audited-zip", dataset_root=str(target_root), archive_sha256=sha256(archive_path)
    )
    return target_root, audit
