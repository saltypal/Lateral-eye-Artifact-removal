"""Data for the Super Frontal v3 student: Klados fold caches + teacher streams, OSF prep +
OSF teacher streams, optional evaluation inputs (clean-input teacher streams, probes).

Every source becomes a `Source`: a dict of aligned arrays
  streams (N,19,5,T) f16   hint (N,19,2,T) f16   kappa (N,19,T) f16   mask (N,19) bool
  centres (N,19,5) f32     x (N,19,T) f32        y (N,19,T) f32 | None
  eog (N,2,T) f32          rho (N,19,2) f32 (rest-trial |corr| level; real OSF only)
EOG is carried only for training losses (decorrelation) and scoring; never a model input.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

N_STREAMS = 5


def _cen(c):
    return np.concatenate([c, np.zeros(c.shape[:-1] + (1,), np.float32)], -1).astype(np.float32)


def filterbank(x, centres):
    """Contiguous Butterworth bands, edges at midpoints of the given centres, + remainder."""
    c = np.sort(np.asarray(centres, float))
    edges = [0.5] + [float((c[i] + c[i + 1]) / 2) for i in range(len(c) - 1)] + [40.0]
    out = np.empty(x.shape[:2] + (len(c) + 1, x.shape[-1]), np.float16)
    acc = np.zeros(x.shape, np.float32)
    for k in range(len(c)):
        sos = butter(4, [edges[k], edges[k + 1]], fs=200, btype="bandpass", output="sos")
        band = sosfiltfilt(sos, x, axis=-1).astype(np.float32)
        out[:, :, k] = band
        acc += band
    out[:, :, -1] = x - acc
    cen = np.broadcast_to(np.array(list(c) + [0.0], np.float32), x.shape[:2] + (len(c) + 1,)).copy()
    return out, cen, edges


def rest_corr_level(x, eyes, cond, mask):
    """Per channel mean |corr(EEG, EOG)| on the session's rest trials (floor for decorrelation)."""
    rest = np.where(cond == 1)[0]
    rho = np.zeros((19, 2), np.float32)
    if len(rest) == 0:
        return rho
    for a in range(2):
        vals = []
        for r in rest:
            xx = x[r] - x[r].mean(-1, keepdims=True)
            e = eyes[r, a] - eyes[r, a].mean()
            vals.append(np.abs(xx @ e) / (np.linalg.norm(xx, axis=-1) * np.linalg.norm(e) + 1e-12))
        rho[:, a] = np.mean(vals, 0)
    rho[~mask] = 0
    return rho


class Data:
    """All sources for one Klados fold (OSF parts are shared across folds)."""

    def __init__(self, fold, cache_dir, teacher_dir, osf_dir=None, osf_teacher_dir=None,
                 eval_dir=None, frontend="vmd", max_osf_sessions=None):
        self.fold, self.frontend, self.meta = fold, frontend, {}
        z = np.load(Path(cache_dir) / f"fold{fold}.npz")
        t = np.load(Path(teacher_dir) / f"teacher_fold{fold}.npz")
        self.centre_median = np.asarray(z["centre_median"], float)
        if not np.all(self.centre_median > 0.5):        # fall back to the training windows' median
            self.centre_median = np.median(z["train_centres"].reshape(-1, z["train_centres"].shape[-1]), 0)
        self.src = {}
        for split in ("train", "val", "test"):
            n = len(z[f"{split}_keys"])
            self.src[f"kl_{split}"] = dict(
                streams=z[f"{split}_vmd"], hint=t[f"{split}_teacher"], kappa=t[f"{split}_kappa"],
                mask=np.ones((n, 19), bool), centres=_cen(z[f"{split}_centres"]),
                x=z[f"{split}_dirty"], y=z[f"{split}_clean"], eog=z[f"{split}_eog"],
                keys=z[f"{split}_keys"])
        nid = len(z["train_clean_vmd"])
        tr = self.src["kl_train"]
        self.src["kl_id"] = dict(streams=z["train_clean_vmd"], hint=np.zeros((nid, 19, 2, tr["x"].shape[-1]), np.float16),
                                 kappa=np.zeros((nid, 19, tr["x"].shape[-1]), np.float16), mask=np.ones((nid, 19), bool),
                                 centres=tr["centres"][:nid], x=tr["y"][:nid], y=tr["y"][:nid], eog=tr["eog"][:nid])
        te = self.src["kl_test"]
        te["clean_streams"] = z["test_clean_vmd"]
        if eval_dir and (Path(eval_dir) / f"eval_klados_fold{fold}.npz").is_file():
            e = np.load(Path(eval_dir) / f"eval_klados_fold{fold}.npz")
            te.update(clean_hint=e["clean_hint"], clean_kappa=e["clean_kappa"],
                      probe_streams=e["probe_streams"], probe_centres=e["probe_centres"],
                      probe_hint=e["probe_hint"], probe_kappa=e["probe_kappa"], probe=e["probe"],
                      probe_names=[str(s) for s in e["probe_names"]])
        if osf_dir:
            self._load_osf(osf_dir, osf_teacher_dir, eval_dir, max_osf_sessions)
        if frontend == "filterbank":
            self._to_filterbank()

    def _load_osf(self, osf_dir, osf_teacher_dir, eval_dir, max_sessions):
        split = json.loads((Path(osf_dir) / "split.json").read_text())["sessions"]
        acc = {f"osf_{k}_{s}": [] for k in ("semi", "semiid", "real") for s in ("train", "val", "test")}
        for path in sorted(Path(osf_dir).glob("osf_*.npz"))[:max_sessions]:
            rec = path.stem.replace("osf_", "")
            part = split.get(rec)
            if part is None:
                continue
            z = np.load(path)
            tz = np.load(Path(osf_teacher_dir) / f"teacher_osf_{rec}.npz")
            mask = z["mask"].astype(bool)
            ns, nr = len(z["semi_dirty"]), len(z["real_x"])
            T = z["real_x"].shape[-1]
            semi = dict(streams=z["semi_vmd"], hint=tz["semi_teacher"], kappa=tz["semi_kappa"],
                        mask=np.repeat(mask[None], ns, 0), centres=_cen(z["semi_centres"]),
                        x=z["semi_dirty"], y=z["semi_clean"], eog=z["semi_eyes"],
                        session=np.array([rec] * ns))
            semi_id = dict(streams=z["semi_clean_vmd"], hint=np.zeros((ns, 19, 2, T), np.float16),
                           kappa=np.zeros((ns, 19, T), np.float16), mask=semi["mask"],
                           centres=semi["centres"], x=z["semi_clean"], y=z["semi_clean"], eog=z["semi_eyes"],
                           session=semi["session"])
            ev = Path(eval_dir) / f"eval_osf_{rec}.npz" if eval_dir else None
            if ev is not None and ev.is_file():
                e = np.load(ev)
                semi_id.update(eval_hint=e["clean_hint"], eval_kappa=e["clean_kappa"])
            rho = rest_corr_level(z["real_x"], z["real_eyes"], z["real_condition"], mask)
            real = dict(streams=z["real_vmd"], hint=tz["real_teacher"], kappa=tz["real_kappa"],
                        mask=np.repeat(mask[None], nr, 0), centres=_cen(z["real_centres"]),
                        x=z["real_x"], y=None, eog=z["real_eyes"], rho=np.repeat(rho[None], nr, 0),
                        condition=z["real_condition"], block=z["real_block"], session=np.array([rec] * nr))
            acc[f"osf_semi_{part}"].append(semi)
            acc[f"osf_semiid_{part}"].append(semi_id)
            acc[f"osf_real_{part}"].append(real)
        for name, parts in acc.items():
            if not parts:
                continue
            keys = [k for k in parts[0] if all(k in p for p in parts)]
            self.src[name] = {k: (None if parts[0][k] is None else np.concatenate([p[k] for p in parts]))
                              for k in keys}

    def _to_filterbank(self):
        c = self.centre_median
        for name, s in self.src.items():
            s["streams"], s["centres"], edges = filterbank(s["x"].astype(np.float64), c)
            if "clean_streams" in s:
                s["clean_streams"], _, _ = filterbank(s["y"].astype(np.float64), c)
            if "probe_streams" in s:
                n, P = s["probe"].shape[:2]
                xp = (s["x"][:, None] + s["probe"]).reshape(n * P, 19, -1).astype(np.float64)
                ps, pc, _ = filterbank(xp, c)
                s["probe_streams"] = ps.reshape(n, P, *ps.shape[1:])
                s["probe_centres"] = pc.reshape(n, P, *pc.shape[1:])
            self.meta["filterbank_edges_hz"] = edges

    def size(self, name):
        return 0 if name not in self.src else len(self.src[name]["x"])
