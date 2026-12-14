"""Immutable campaign contracts and small serialization helpers (no experiment on import)."""

import hashlib
import itertools
import json
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
from .data import sha256, save_json

REGIONS = {
    "frontal": [0, 1, 2, 3, 10, 11, 16],
    "central": [4, 5, 17],
    "temporal": [12, 13, 14, 15],
    "posterior": [6, 7, 8, 9, 18],
}
REGIONS["nonfrontal"] = sorted(set(range(19)) - set(REGIONS["frontal"]))
REGIONS["whole"] = list(range(19))


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def identity(value):
    return hashlib.sha256(
        json.dumps(json_safe(value), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def config_id(recipe):
    return recipe["family"] + "-" + identity(recipe)[:12]


def recipes(kind):
    if kind == "vmd":
        return [
            dict(
                family="autovmd",
                K=k,
                alpha=a,
                tolerance=1e-6,
                max_iterations=2000,
                threshold=0.6,
                ridge=0.001,
            )
            for k, a in itertools.product(range(3, 11), [250, 500, 1000, 2000, 4000])
        ]
    if kind != "asr":
        raise ValueError("Unknown grid")
    return [
        dict(family=f, cutoff=c, window_length=w, max_dims=d)
        for f, c, w, d in itertools.product(
            ["standard", "riemannian_windowed", "dbscan", "gev"],
            [5, 10, 15, 20, 30, 50],
            [0.25, 0.5, 1.0],
            [0.33, 0.66],
        )
    ]


def atomic_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def event(output, **fields):
    now = datetime.now(timezone.utc)
    row = {
        "utc": now.isoformat(),
        "ist": now.astimezone(timezone(timedelta(hours=5, minutes=30))).isoformat(),
        **fields,
    }
    with (Path(output) / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(json_safe(row), allow_nan=False) + "\n")
    print("CAMPAIGN " + json.dumps(json_safe(row), allow_nan=False), flush=True)


def load_inputs(input_root, output, source_root, config):
    """Preserve full19 scoring bytes; reject split, window, identity and hash drift."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    parents = list(Path(input_root).rglob("snr_target_protocol.json"))
    if len(parents) != 1:
        raise ValueError("Require exactly one pinned cache parent")
    parent = parents[0].parent
    caches, manifest, record_sets = {}, {}, {}
    for split, count in [("train", 37), ("val", 8), ("test", 8)]:
        path = parent / f"{split}_vmd_cache.npz"
        digest = sha256(path)
        if digest != config["historical_cache_sha256"][split]:
            raise ValueError("Cache hash differs: " + split)
        with np.load(path, allow_pickle=False) as z:
            cache = {k: z[k].copy() for k in ["raw", "clean", "eyes", "keys", "modes", "valid"]}
        n = len(cache["raw"])
        if cache["modes"].shape != (n, 19, 3, 1024) or cache["valid"].shape != (n, 19):
            raise ValueError("Archived mode axes differ")
        if (
            cache["raw"].shape != (n, 19, 1024)
            or cache["clean"].shape != (n, 19, 1024)
            or cache["eyes"].shape != (n, 2, 1024)
        ):
            raise ValueError("Cache axes differ")
        if not all(np.isfinite(cache[k]).all() for k in ["raw", "clean", "eyes"]):
            raise ValueError("Nonfinite input")
        cache["keys"] = np.asarray(cache["keys"], dtype=int)
        ids = sorted(set(cache["keys"][:, 0].tolist()))
        if len(ids) != count:
            raise ValueError("Record count differs: " + split)
        for record in ids:
            selected = cache["keys"][cache["keys"][:, 0] == record]
            if sorted(selected[:, 1].tolist()) != [2000, 3024, 4048]:
                raise ValueError("Scoring key mismatch")
        caches[split] = cache
        record_sets[split] = set(ids)
        manifest[split] = {"sha256": digest, "records": ids, "windows": n}
    if any(
        record_sets[a] & record_sets[b]
        for a, b in [("train", "val"), ("val", "test"), ("train", "test")]
    ):
        raise ValueError("Record leakage")
    montage = json.loads((Path(source_root) / "docs/provenance/klados_montage.json").read_text())
    if (
        montage["frontal_indices"] != REGIONS["frontal"]
        or len(montage["channel_names_in_paper_list_order"]) != 19
    ):
        raise ValueError("Montage mask mismatch")
    checkpoint = parent / "eog_vmd_context_student/best_safe.pt"
    if sha256(checkpoint) != config["historical_checkpoint_sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    manifest.update(
        checkpoint_sha256=sha256(checkpoint),
        montage=montage,
        regions=REGIONS,
        qualification="development-exposed record split; participant mapping unknown",
    )
    save_json(output / "input_manifest.json", manifest)
    arrays = {split + "_" + k: v for split, c in caches.items() for k, v in c.items()}
    archive = output / "inputs.npz"
    if archive.exists():
        with np.load(archive, allow_pickle=False) as stream:
            if set(stream.files) != set(arrays) or any(
                not np.array_equal(stream[k], v) for k, v in arrays.items()
            ):
                raise ValueError("Resume inputs archive differs from exact pinned scoring bytes")
    else:
        atomic_npz(archive, arrays)
    save_json(
        output / "inputs_archive_identity.json", dict(sha256=sha256(archive), inputs=manifest)
    )
    return caches, checkpoint, manifest


def records(cache):
    for record in sorted(set(cache["keys"][:, 0].tolist())):
        indices = np.flatnonzero(cache["keys"][:, 0] == record)
        indices = indices[np.argsort(cache["keys"][indices, 1])]
        yield record, indices


def checkpoint_paths(directory, stem, temporary_root):
    """Read original checkpoint bytes from a verified ZIP into an external temp tree."""
    import re
    import zipfile

    directory = Path(directory)
    if not re.fullmatch(r"(train|val|test)-record-\d+", stem):
        raise ValueError("Invalid checkpoint stem")
    direct = directory / (stem + ".npz")
    if direct.exists():
        return direct, direct.with_suffix(".json")
    archive = directory / "checkpoints.zip"
    if not archive.exists():
        return direct, direct.with_suffix(".json")
    destination = Path(temporary_root) / directory.name
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as stream:
        manifest = json.loads(stream.read("checkpoint_manifest.json"))
        for suffix in [".npz", ".json"]:
            name = stem + suffix
            if name not in manifest["files"]:
                if suffix == ".npz":
                    return direct, direct.with_suffix(".json")
                continue
            entry = manifest["files"][name]
            payload = stream.read(name)
            if (
                len(payload) != entry["bytes"]
                or hashlib.sha256(payload).hexdigest() != entry["sha256"]
            ):
                raise ValueError("Checkpoint archive payload identity differs: " + name)
            path = (destination / name).resolve()
            if not path.is_relative_to(destination.resolve()):
                raise ValueError("Unsafe checkpoint path")
            temporary = path.with_suffix(".extracting")
            temporary.write_bytes(payload)
            temporary.replace(path)
    path = destination / (stem + ".npz")
    return path, path.with_suffix(".json")


def consolidate_checkpoints(directory):
    """Preserve exact checkpoint bytes; remove verified temporary files only after both outputs validate."""
    import io
    import re
    import zipfile

    directory = Path(directory)
    pattern = re.compile(r"(train|val|test)-record-\d+\.(npz|json)")
    original_files = {
        p.name: p for p in directory.iterdir() if p.is_file() and pattern.fullmatch(p.name)
    }
    payloads = {}
    archive = directory / "checkpoints.zip"
    if archive.exists():
        with zipfile.ZipFile(archive) as stream:
            declaration = json.loads(stream.read("checkpoint_manifest.json"))
            for name, entry in declaration["files"].items():
                if not pattern.fullmatch(name):
                    raise ValueError("Unexpected checkpoint ZIP member")
                payload = stream.read(name)
                if (
                    len(payload) != entry["bytes"]
                    or hashlib.sha256(payload).hexdigest() != entry["sha256"]
                ):
                    raise ValueError("Previous checkpoint archive differs")
                payloads[name] = payload
    for name, path in original_files.items():
        payload = path.read_bytes()
        if name in payloads and payloads[name] != payload:
            raise ValueError("Checkpoint conflicts with archived bytes")
        payloads[name] = payload
    arrays = {}
    for name, payload in sorted(payloads.items()):
        if name.endswith(".npz"):
            with np.load(io.BytesIO(payload), allow_pickle=False) as stream:
                for key in stream.files:
                    arrays[Path(name).stem + "/" + key] = stream[key].copy()
    if not arrays:
        return
    destination = directory / "artifacts.npz"
    atomic_npz(destination, arrays)
    with np.load(destination, allow_pickle=False) as consolidated:
        if set(consolidated.files) != set(arrays):
            raise ValueError("Consolidation key mismatch")
        for key, expected in arrays.items():
            actual = consolidated[key]
            if (
                actual.dtype != expected.dtype
                or actual.shape != expected.shape
                or actual.tobytes() != expected.tobytes()
            ):
                raise ValueError("Consolidation array bytes differ: " + key)
    declaration = {
        "format_version": 1,
        "consolidated_sha256": sha256(destination),
        "files": {
            name: {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
            for name, payload in sorted(payloads.items())
        },
    }
    temporary = archive.with_suffix(".tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as stream:
        for name, payload in sorted(payloads.items()):
            stream.writestr(name, payload)
        stream.writestr("checkpoint_manifest.json", json.dumps(declaration, indent=2))
    with zipfile.ZipFile(temporary) as stream:
        if stream.testzip() is not None:
            raise ValueError("Checkpoint ZIP CRC validation failed")
        for name, entry in declaration["files"].items():
            payload = stream.read(name)
            if (
                len(payload) != entry["bytes"]
                or hashlib.sha256(payload).hexdigest() != entry["sha256"]
            ):
                raise ValueError("Checkpoint ZIP roundtrip differs")
    temporary.replace(archive)
    # All targets are this configuration's explicitly enumerated checkpoint files.
    # Recheck hashes immediately before removing each original; never recurse.
    for name, path in original_files.items():
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Cleanup target escapes configuration directory")
        if sha256(path) != declaration["files"][name]["sha256"]:
            raise ValueError("Checkpoint changed during consolidation")
    for path in original_files.values():
        path.unlink()
