"""EOG mode teacher (training-time privileged information) + raw correlation tables + back-ASR cutoff.

Input: the v3 E2 OSF prep output (osf_<session>.npz with real_x, real_vmd, real_eyes, real_eval_eyes,
real_condition, real_block, mask, semi_*; split.json). EOG is used here ONLY to make training targets
and to score; the deployed model never sees EOG.

Teacher, per session (= per participant visit), per channel c, per VMD stream k (modes 1..K + remainder):
  1. regress stream (c,k) on lagged [HEOG, VEOG, dHEOG/dt, dVEOG/dt] (+-5 samples), fitted ONCE on the
     session's eye trials (horizontal, vertical, blink) -- not per window, which would soak up brain signal;
  2. the same regression on the session's rest trials gives the rest floor (EOG channels also carry
     frontal brain activity and micro-movements);
  3. stream (c,k) is ACTIVE only if R2_eye > FLOOR_MEAN(c,k) + Z * FLOOR_SD(c,k), where the floor is the rest R2
     AVERAGED over the training participants (pass 1; train split only), not one session's few rest trials
     (frontal: any stream; back: mode 1 only). The same floor is the "truly removed" line in evaluation;
  4. the correction acts only inside EOG-detected eye events: |EOG - rest median| or |dEOG/dt| above the
     rest 99th percentile, dilated +-100 ms and smoothed;
  target eye part A[c,k,t] = gate(t) * active(c,k) * fitted(c,k,t).
Saved for train and val sessions (training targets). Tables (raw per-mode/per-region EOG correlation,
teacher quality on real and on OSF-SemiSim) for every session.

Back ASR: per session, calibrate on block-1 rest (non-frontal rows), apply to block-2 rest and eye trials
at each cutoff; the chosen cutoff is the smallest with median rest change <= 2 % over train+val sessions.

  python eog_teacher_stage.py --prep DIR --out DIR [--workers N] [--limit N] [--no_asr]
"""

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import common4  # noqa: F401
from common4 import FRONTAL19, NONFRONTAL19
from metrics import lagged

DELTA, Z, LAGS, DILATE, SMOOTH, PCT, MIN_RUN = 0.05, 2.0, 5, 20, 10, 99.5, 10   # DELTA: fallback only
CUTOFFS = [5, 10, 20, 30, 50, 100]
REST_BUDGET = 0.02
N_ASR_TRIALS = 8
COND = {1: "rest", 2: "horizontal", 3: "vertical", 4: "blink"}
REF_AXIS = {2: 0, 3: 1, 4: 1}            # HEOG for horizontal, VEOG for vertical/blink


def regressors(eyes):
    d = np.gradient(eyes.astype(float), axis=-1)
    R = lagged(np.vstack([eyes.astype(float), d]), LAGS)
    return R - R.mean(1, keepdims=True)


def fit_r2(Y, R):
    """Y (n_targets, T), R (n_reg, T): coefficients and in-sample R^2 per target."""
    C, *_ = np.linalg.lstsq(R.T, Y.T, rcond=None)
    res = Y - (R.T @ C).T
    den = ((Y - Y.mean(1, keepdims=True)) ** 2).sum(1) + 1e-20
    return C, 1 - (res ** 2).sum(1) / den


def _smooth(eyes):
    k = np.ones(5) / 5                                     # ~40 Hz boxcar before differentiating
    return np.stack([np.convolve(e, k, "same") for e in np.atleast_2d(eyes)])


def gate_from(eyes, thr_a, thr_v, med):
    """Eye-event gate: amplitude or velocity above the rest percentile, sustained >= MIN_RUN samples,
    then dilated +-DILATE samples and smoothed."""
    from scipy.ndimage import binary_dilation, binary_opening
    e = _smooth(eyes)
    vel = np.abs(np.gradient(e, axis=-1))
    on = ((np.abs(e - med[:, None]) > thr_a[:, None]) | (vel > thr_v[:, None])).any(0)
    on = binary_opening(on, np.ones(MIN_RUN, bool))
    on = binary_dilation(on, np.ones(2 * DILATE + 1, bool)).astype(float)
    return np.convolve(on, np.ones(SMOOTH) / SMOOTH, "same")


def corr(a, b):
    a = a - a.mean(-1, keepdims=True); b = b - b.mean(-1, keepdims=True)
    return np.abs((a * b).sum(-1)) / (np.sqrt((a * a).sum(-1) * (b * b).sum(-1)) + 1e-20)


def snr(out, clean):
    return float(10 * np.log10((clean ** 2).sum() / (((out - clean) ** 2).sum() + 1e-20) + 1e-20))


def back_asr(d, rows):
    from teacher import BlockASR, calibrate
    cond, block, X = d["real_condition"], d["real_block"], d["real_x"].astype(float)
    cal_idx = np.where((cond == 1) & (block == 1))[0]
    if len(cal_idx) < 2 or len(rows) < 2:
        return None
    cal = calibrate(np.concatenate(list(X[cal_idx][:, rows]), -1), 200, 0.5)
    ev = {c: np.where((cond == c) & (block != 1))[0][:N_ASR_TRIALS] for c in COND}
    out = {}
    for cut in CUTOFFS:
        asr = BlockASR(cal, cut, 200, 32)
        r = {}
        for c, idx in ev.items():
            if len(idx) == 0:
                continue
            ch, cr = [], []
            for i in idx:
                x = X[i][rows]; y = asr.transform(x)
                ch.append(((y - x) ** 2).sum() / ((x - x.mean(1, keepdims=True)) ** 2).sum())
                if c in REF_AXIS:
                    ref = d["real_eval_eyes"][i][REF_AXIS[c]]
                    cr.append((np.median(corr(x, ref[None])), np.median(corr(y, ref[None]))))
            r[COND[c]] = dict(change=float(np.median(ch)),
                              corr_before=float(np.median([a for a, _ in cr])) if cr else None,
                              corr_after=float(np.median([b for _, b in cr])) if cr else None)
        out[str(cut)] = r
    return dict(calibration=cal["status"], rows=len(rows), cutoffs=out)


def fit_session(d):
    mask, cond = d["mask"], d["real_condition"]
    V = d["real_vmd"].astype(np.float32)                      # (n, 19, S, T)
    eyes = d["real_eyes"].astype(float)
    eye_idx, rest_idx = np.where(np.isin(cond, [2, 3, 4]))[0], np.where(cond == 1)[0]
    S = V.shape[2]
    tgt = [(c, k) for c in np.where(mask)[0] for k in range(S) if c in FRONTAL19 or k == 0]
    R_eye = np.concatenate([regressors(eyes[i]) for i in eye_idx], 1)
    Y_eye = np.concatenate([np.stack([V[i, c, k] - V[i, c, k].mean() for c, k in tgt]) for i in eye_idx], 1)
    Cf, r2_eye = fit_r2(Y_eye.astype(float), R_eye)
    R_rest = np.concatenate([regressors(eyes[i]) for i in rest_idx], 1)
    Y_rest = np.concatenate([np.stack([V[i, c, k] - V[i, c, k].mean() for c, k in tgt]) for i in rest_idx], 1)
    _, r2_rest = fit_r2(Y_rest.astype(float), R_rest)
    return V, eyes, eye_idx, rest_idx, tgt, Cf, r2_eye, r2_rest


def floor_job(path):
    """Pass 1: rest-trial R2 per (channel, stream) for one session."""
    _, _, _, _, tgt, _, _, r2_rest = fit_session(dict(np.load(path)))
    return {f"{c}_{k}": float(v) for (c, k), v in zip(tgt, r2_rest)}


def session_job(args):
    path, out, split, do_asr, floor = args
    t0 = time.time()
    d = dict(np.load(path))
    rec = Path(path).stem[len("osf_"):]
    mask, cond = d["mask"], d["real_condition"]
    V, eyes, eye_idx, rest_idx, tgt, Cf, r2_eye, r2_rest = fit_session(d)
    n, C, S, T = V.shape
    active = np.array([r2_eye[j] > floor[f"{c}_{k}"][0] + Z * floor[f"{c}_{k}"][1] if f"{c}_{k}" in floor
                       else (r2_eye[j] - r2_rest[j]) >= DELTA for j, (c, k) in enumerate(tgt)])
    rest_eyes = np.concatenate([_smooth(eyes[i]) for i in rest_idx], -1)
    med = np.median(rest_eyes, 1)
    thr_a = np.percentile(np.abs(rest_eyes - med[:, None]), PCT, 1)
    thr_v = np.percentile(np.concatenate([np.abs(np.gradient(_smooth(eyes[i]), axis=-1)) for i in rest_idx], -1), PCT, 1)

    def teacher_eye(eye_sig):
        g = gate_from(eye_sig, thr_a, thr_v, med)
        fit = (regressors(eye_sig).T @ Cf).T                   # (n_tgt, T)
        A = np.zeros((C, S, eye_sig.shape[-1]), np.float32)
        for j, (c, k) in enumerate(tgt):
            if active[j]:
                A[c, k] = g * fit[j]
        return A, g

    eye_part, gates = zip(*[teacher_eye(eyes[i]) for i in range(n)])
    eye_part, gates = np.stack(eye_part), np.stack(gates)
    X = d["real_x"].astype(float)
    Xt = X - eye_part.sum(2)
    ev = d["real_eval_eyes"].astype(float)
    regions = {"frontal": [c for c in FRONTAL19 if mask[c]], "nonfrontal": [c for c in NONFRONTAL19 if mask[c]]}
    real = {}
    for cnd, name in COND.items():
        idx = np.where(cond == cnd)[0]
        if len(idx) == 0:
            continue
        for ax, axname in ((0, "heog"), (1, "veog")):
            for reg, rows in regions.items():
                key = f"{name}/{axname}/{reg}"
                raw_modes = [float(np.median([corr(V[i, rows, k], ev[i, ax][None]) for i in idx])) for k in range(S)]
                real[key] = dict(raw=float(np.median([corr(X[i, rows], ev[i, ax][None]) for i in idx])),
                                 teacher=float(np.median([corr(Xt[i, rows], ev[i, ax][None]) for i in idx])),
                                 raw_per_mode=raw_modes)
    rest_change = float(np.median([(eye_part[i].sum(1) ** 2).sum() / ((X[i, mask] - X[i, mask].mean(1, keepdims=True)) ** 2).sum()
                                   for i in rest_idx]))
    semi = {}
    if "semi_dirty" in d and len(d["semi_dirty"]):
        sd, sc, se, st = d["semi_dirty"].astype(float), d["semi_clean"].astype(float), d["semi_eyes"].astype(float), d["semi_type"]
        est = np.stack([teacher_eye(se[i])[0].sum(1) for i in range(len(sd))])
        for reg, rows in regions.items():
            semi[reg] = dict(raw=snr(sd[:, rows], sc[:, rows]), teacher=snr((sd - est)[:, rows], sc[:, rows]))
        semi["by_type"] = {COND[t]: snr((sd - est)[st == t][:, mask], sc[st == t][:, mask]) for t in np.unique(st)}
    info = dict(session=rec, split=split, n_trials=int(n), streams=int(S),
                active={f"{c}_{k}": bool(a) for (c, k), a in zip(tgt, active)},
                r2_eye={f"{c}_{k}": round(float(v), 4) for (c, k), v in zip(tgt, r2_eye)},
                r2_rest={f"{c}_{k}": round(float(v), 4) for (c, k), v in zip(tgt, r2_rest)},
                active_frontal_by_stream=[int(sum(a for (c, k), a in zip(tgt, active) if k == s and c in FRONTAL19)) for s in range(S)],
                active_back_mode1=int(sum(a for (c, k), a in zip(tgt, active) if c in NONFRONTAL19)),
                gate_fraction={COND[c]: float(gates[cond == c].mean()) for c in COND if (cond == c).any()},
                teacher_rest_change=rest_change, real=real, semi=semi)
    if split in ("train", "val"):
        tmp = Path(out) / f"teacher_{rec}.tmp.npz"
        np.savez(tmp, eye=eye_part.astype(np.float16), gate=gates.astype(np.float16), mask=mask)
        tmp.rename(Path(out) / f"teacher_{rec}.npz")
    if do_asr:
        try:
            info["back_asr"] = back_asr(d, [c for c in NONFRONTAL19 if mask[c]])
        except Exception as e:                                  # keep the teacher even if ASR fails
            info["back_asr"] = dict(error=repr(e))
    info["seconds"] = round(time.time() - t0, 1)
    (Path(out) / f"session_{rec}.json").write_text(json.dumps(info))
    print(json.dumps(dict(session=rec, split=split, seconds=info["seconds"], teacher_rest_change=rest_change,
                          active_frontal_by_stream=info["active_frontal_by_stream"])), flush=True)
    return info


def choose_cutoff(infos):
    rows = {}
    for i in infos:
        ba = i.get("back_asr") or {}
        if i["split"] not in ("train", "val") or "cutoffs" not in ba:
            continue
        for cut, r in ba["cutoffs"].items():
            if "rest" in r:
                rows.setdefault(int(cut), []).append(r["rest"]["change"])
    med = {c: float(np.median(v)) for c, v in sorted(rows.items())}
    ok = [c for c, v in med.items() if v <= REST_BUDGET]
    return dict(chosen=min(ok) if ok else None, median_rest_change=med, budget=REST_BUDGET)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prep", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--no_asr", action="store_true")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    split = json.loads((Path(a.prep) / "split.json").read_text())["sessions"]
    paths = sorted(Path(a.prep).glob("osf_*.npz"))[: a.limit]
    todo = [q for q in paths if not (out / f"session_{q.stem[4:]}.json").exists()]
    t0 = time.time()
    fpath = out / "rest_floor.json"
    with Pool(a.workers) as pool:
        if not fpath.exists():                                  # pass 1: averaged rest floor, train participants only
            train = [q for q in paths if split.get(q.stem[4:]) == "train"]
            per = pool.map(floor_job, [str(q) for q in train])
            keys = sorted({k for p_ in per for k in p_})
            fl = {k: [float(np.mean([p_[k] for p_ in per if k in p_])), float(np.std([p_[k] for p_ in per if k in p_])),
                      int(sum(k in p_ for p_ in per))] for k in keys}
            fpath.write_text(json.dumps(dict(z=Z, sessions=len(per), floor=fl), indent=1))
        floor = {k: v[:2] for k, v in json.loads(fpath.read_text())["floor"].items()}
        list(pool.imap_unordered(session_job, [(str(q), str(out), split.get(q.stem[4:], "?"), not a.no_asr, floor) for q in todo]))
    infos = [json.loads(f.read_text()) for f in sorted(out.glob("session_*.json"))]
    agg = {}
    for sp in ("train", "val", "test"):
        ss = [i for i in infos if i["split"] == sp]
        if not ss:
            continue
        keys = sorted({k for i in ss for k in i["real"]})
        agg[sp] = dict(sessions=len(ss),
                       real={k: {m: float(np.median([i["real"][k][m] for i in ss if k in i["real"]])) for m in ("raw", "teacher")} for k in keys},
                       teacher_rest_change=float(np.median([i["teacher_rest_change"] for i in ss])),
                       semi={reg: {m: float(np.median([i["semi"][reg][m] for i in ss if reg in i["semi"]])) for m in ("raw", "teacher")}
                             for reg in ("frontal", "nonfrontal")},
                       active_frontal_by_stream=np.sum([i["active_frontal_by_stream"] for i in ss], 0).tolist())
    res = dict(stage="eog_teacher", threshold=f"R2_eye > train-averaged rest R2 + {Z} SD", z=Z, fallback_delta=DELTA, lags=LAGS, gate=dict(pct=PCT, dilate_samples=DILATE, smooth=SMOOTH, min_run=MIN_RUN),
               sessions=len(infos), summary=agg, back_asr=choose_cutoff(infos), seconds=round(time.time() - t0, 1))
    (out / "eog_teacher.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
