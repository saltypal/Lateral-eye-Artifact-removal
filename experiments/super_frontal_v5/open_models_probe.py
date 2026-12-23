"""Fetch every open-weight EEG/EOG artifact-removal model we found and record what each checkpoint expects.

Runs on Kaggle (internet on); nothing is redistributed. Output: open_models_probe.json with, per source, the pinned
commit, weight files (size, sha256) and, per checkpoint, parameter count and the first/last tensor shapes (input
channels / window hints). Adapters for the OSF comparison are written from this file.

python open_models_probe.py --out DIR [--src DIR]   (repos and weights go to --src, kept out of the outputs)
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

GIT = {
    "EEGOAR-Net": "https://github.com/dmarcos97/EEGOAR-Net.git",
    "EEGANet": "https://github.com/IoBT-VISTEC/EEGANet.git",
    "IC-U-Net (AIEEG)": "https://github.com/roseDwayane/AIEEG.git",
    "ART code": "https://github.com/CNElab-Plus/ArtifactRemovalTransformer.git",
    "CLEEGN": "https://github.com/CECNL/CLEEGN.git",
    "CLEAN": "https://github.com/gutey/CLEAN.git",
    "FemtoEOGClean": "https://github.com/jeetblahiri/femtoeogclean.git",
}
HF_SPACE = "CNElab/ArtifactRemovalTransformer"       # ART, IC-U-Net(+attn, ++), GCTNet, DuoCL, 1D-ResCNN weights
EXT = (".pth", ".pt", ".tar", ".h5", ".ckpt", ".keras")


def sh(cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def describe_torch(p):
    import torch
    obj = torch.load(p, map_location="cpu", weights_only=False)
    sd = obj
    if isinstance(obj, dict):
        for k in ("state_dict", "model_state_dict", "model", "net", "generator"):
            if k in obj and hasattr(obj[k], "items"):
                sd = obj[k]; break
    if hasattr(sd, "state_dict"):
        sd = sd.state_dict()
    tens = [(k, tuple(v.shape)) for k, v in sd.items() if hasattr(v, "shape")]
    return dict(top_keys=list(obj.keys())[:12] if isinstance(obj, dict) else str(type(obj)),
                n_params=int(sum(int(__import__("numpy").prod(s)) for _, s in tens)),
                first=tens[:4], last=tens[-4:], n_tensors=len(tens))


def describe_h5(p):
    try:
        import tensorflow as tf
        m = tf.keras.models.load_model(p, compile=False)
        return dict(inputs=[str(i.shape) for i in m.inputs], outputs=[str(o.shape) for o in m.outputs],
                    n_params=int(m.count_params()))
    except Exception as e:  # weights-only file
        import h5py
        out = dict(load_error=repr(e)[:300], datasets=[])
        with h5py.File(p, "r") as f:
            f.visititems(lambda n, o: out["datasets"].append((n, tuple(o.shape))) if hasattr(o, "shape") else None)
        out["datasets"] = out["datasets"][:6] + out["datasets"][-4:]
        return out


def main():
    a = argparse.ArgumentParser(); a.add_argument("--out", required=True); a.add_argument("--src", default=None); a = a.parse_args()
    root = Path(a.out); root.mkdir(parents=True, exist_ok=True)
    src = Path(a.src) if a.src else root / "src"; src.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, url in GIT.items():
        d = src / name.split()[0]
        r = sh(["git", "clone", "--depth", "1", url, str(d)])
        commit = sh(["git", "rev-parse", "HEAD"], cwd=d).stdout.strip() if d.exists() else None
        report[name] = dict(url=url, commit=commit, clone_ok=r.returncode == 0, error=r.stderr[-300:] if r.returncode else None)
    try:
        from huggingface_hub import snapshot_download
        p = snapshot_download(HF_SPACE, repo_type="space", local_dir=str(src / "CNElab_space"),
                              allow_patterns=["model/**", "*.py"])
        report["CNElab HF space"] = dict(url=f"https://huggingface.co/spaces/{HF_SPACE}", path=p, ok=True)
    except Exception as e:
        report["CNElab HF space"] = dict(ok=False, error=repr(e)[:300])
    ck = {}
    for f in sorted(src.rglob("*")):
        if f.suffix in EXT or f.name.endswith(".pth.tar"):
            rel = str(f.relative_to(src))
            info = dict(bytes=f.stat().st_size, sha256=sha(f))
            try:
                info |= describe_h5(f) if f.suffix in (".h5", ".keras") else describe_torch(f)
            except Exception as e:
                info["error"] = repr(e)[:300]
            ck[rel] = info
            print(rel, json.dumps({k: v for k, v in info.items() if k in ("n_params", "inputs", "first", "error")})[:400], flush=True)
    report["checkpoints"] = ck
    for extra in ("EEGANet/X_samples.npy", "EEGOAR-Net/materials/channel_set_64ch.npy"):
        q = src / extra
        if q.is_file():
            import numpy as np
            v = np.load(q, allow_pickle=True)
            report.setdefault("samples", {})[extra] = dict(shape=list(getattr(v, "shape", [])), dtype=str(v.dtype),
                                                         head=str(v.tolist()[:70]) if v.dtype == object or v.ndim <= 1 else None)
    (root / "open_models_probe.json").write_text(json.dumps(report, indent=1, default=str))
    print("probe done", len(ck), "checkpoints")


if __name__ == "__main__":
    sys.exit(main())
