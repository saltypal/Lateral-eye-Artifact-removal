"""Fold data: 8 s windows from the caches (+ gates / asrpy from Stage 0b when present).

Every window is a dict of numpy arrays with the same keys, so OSF trials and Klados/physics windows batch together:
  x (19,T) EEG, mask (19,), centres (7,K), e (2,T), A (19,2), scale ()  -- EEG-only inputs
  g (T,) gate, asr (19,T) asrpy-10                                     -- Stage 0b (EEG-only)
  lab (T,) eye-event labels, s (19,T) clean EEG, has_s, eye (2,T) EOG / injected source, eog_eval (2,T),
  beta (7,S,2), beta_ok (7,S), cond, src                                -- training / scoring only
src: 0 OSF, 1 Klados original, 2 Klados clean, 3 physics (Klados EOG), 4 physics (OSF EOG).
"""
import json
from pathlib import Path

import numpy as np

from common6 import NS, WIN, K, FRONT, window_starts

SRC = {"osf": 0, "klados": 1, "clean": 2, "kphys": 3, "ophys": 4}
OSF_VARIANTS = ["base", "p_slow", "p_theta", "p_alpha", "r_white", "r_emg", "r_amp05", "r_amp2", "r_line", "r_drop"]


def load_folds(path):
    return json.loads(Path(path).read_text())


def osf_units(cache, sessions, variants=("base",)):
    """-> list of units; one unit = one session x variant with arrays over trials."""
    out = []
    for s in sessions:
        d = np.load(Path(cache) / "osf" / f"{s}.npz")
        for v in variants:
            x = d["x"] + (d[f"{v}_delta"] if v != "base" else 0)
            u = dict(key=f"osf/{s}/{v}", session=s, variant=v, x=x.astype(np.float32), mask=d[f"{v}_mask"],
                     centres=d[f"{v}_centres"], e=d[f"{v}_e"], A=d[f"{v}_A"], scale=float(d["scale"]),
                     lab=d["lab"], eye=d["eog"], eog_eval=d["eog_eval"], cond=d["cond"], half=d["half"],
                     beta=d["beta"], beta_ok=d["beta_ok"], its=d[f"{v}_its"], participant=s.split("_")[1],
                     eye_scale=eye_scale(d["eog"], d["lab"]))
            if f"{v}_delta" in d and v.startswith("p_"):
                u["probe"] = d[f"{v}_delta"]
                u["on_event"] = d[f"{v}_on_event"]
            out.append(u)
    return out


def klados_units(cache, recs, fold, kinds=("klados", "clean", "kphys", "ophys")):
    """-> list of continuous units (27 s), one per recording x mixture."""
    out = []
    for r in recs:
        files = []
        if set(kinds) & {"klados", "clean", "kphys"}:
            files.append(Path(cache) / "klados" / f"rec_{r:02d}.npz")
        if "ophys" in kinds:
            files.append(Path(cache) / "ophys" / f"fold{fold}_rec_{r:02d}.npz")
        for f in files:
            d = np.load(f)
            for j, kind in enumerate(d["kind"]):
                base = str(kind).rstrip("0123456789")
                if base not in kinds:
                    continue
                out.append(dict(key=f"kl/{r:02d}/{kind}", rec=r, kind=str(kind), src=SRC[base], x=d["x"][j],
                                s=d["s"][j], mask=d["mask"][j], centres=d["centres"][j], e=d["e"][j], A=d["A"][j],
                                lab=d["lab"][j], eye=d["e_true"][j], its=d["its"][j],
                                eye_scale=eye_scale(d["e_true"][j][None], d["lab"][j][None])))
    return out


def eye_scale(eye, lab):
    """Training-only scale of the eye signal: RMS over labelled eye-event samples (both directions)."""
    m = np.asarray(lab, bool)
    v = np.moveaxis(np.asarray(eye, float), 1, 0)[:, m] if m.any() else np.asarray(eye, float)
    return np.float32(np.sqrt(np.mean(v ** 2)) + 1e-9)


def scale_of(u):
    from common6 import eeg_scale
    return eeg_scale(u["x"], u["mask"])


def windows(units, extra=None):
    """Units -> list of window dicts (OSF: one per trial; Klados: 8 s windows, 50 % overlap)."""
    W = []
    for ui, u in enumerate(units):
        ex = (extra or {}).get(u["key"], {})
        if u["key"].startswith("osf/"):
            for i in range(len(u["x"])):
                w = dict(unit=ui, idx=i, start=0, x=u["x"][i], mask=u["mask"], centres=u["centres"][i],
                         e=u["e"][i], A=u["A"][i], scale=np.float32(u["scale"]), lab=u["lab"][i], eye=u["eye"][i],
                         eog_eval=u["eog_eval"][i], s=np.zeros_like(u["x"][i]), has_s=np.float32(0),
                         beta=u["beta"], beta_ok=u["beta_ok"].astype(np.float32), cond=np.int64(u["cond"][i]),
                         src=np.int64(0), eye_scale=u["eye_scale"], half=np.int64(u["half"][i]))
                for k, v in ex.items():
                    w[k] = v[i]
                W.append(w)
        else:
            sc = np.float32(scale_of(u))
            T = u["x"].shape[-1]
            for wi, st in enumerate(window_starts(T)):
                sl = slice(st, st + WIN)
                w = dict(unit=ui, idx=wi, start=st, x=u["x"][:, sl], mask=u["mask"], centres=u["centres"][wi],
                         e=u["e"][:, sl], A=u["A"], scale=sc, lab=u["lab"][sl], eye=u["eye"][:, sl],
                         eog_eval=np.zeros((2, WIN), np.float32), s=u["s"][:, sl], has_s=np.float32(1),
                         beta=np.zeros((len(FRONT), NS, 2), np.float32), beta_ok=np.zeros((len(FRONT), NS), np.float32),
                         cond=np.int64(0), src=np.int64(u["src"]), eye_scale=u["eye_scale"], half=np.int64(0))
                for k, v in ex.items():
                    w[k] = v[..., sl]
                W.append(w)
    return W


def fold_sets(folds, f):
    fo = folds["folds"][f]
    by = lambda parts: [s for s, p in folds["sessions"].items() if p in parts]  # noqa: E731
    return dict(osf_train=by(fo["train"]), osf_val=by(fo["val"]), osf_test=by(fo["test"]),
                kl_train=fo["klados"]["train"], kl_val=fo["klados"]["val"], kl_test=fo["klados"]["test"])


def collate(ws, keys):
    import torch
    return {k: torch.as_tensor(np.stack([np.asarray(w[k]) for w in ws])) for k in keys}


def stage0_extra(stage0, fold, units, cuts=(10,)):
    """Gate g and asrpy outputs per unit key from Stage 0b: {key: {'g': ..., 'asr': ..., 'asr5': ...}}."""
    out, cache = {}, {}
    for u in units:
        kind, unit, var = u["key"].split("/")
        fname = Path(stage0) / f"fold{fold}" / (f"osf_{unit}.npz" if kind == "osf" else f"kl_{unit}.npz")
        if fname not in cache:
            cache[fname] = np.load(fname)
        d = cache[fname]
        e = dict(g=d[f"{var}_g"].astype(np.float32), p=d[f"{var}_p"].astype(np.float32))
        for c in cuts:
            if f"{var}_asr{c}" in d:
                e["asr" if c == 10 else f"asr{c}"] = d[f"{var}_asr{c}"]
        out[u["key"]] = e
    return out
