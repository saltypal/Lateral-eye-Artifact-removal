"""AutoVMD (ADR-001 / REPLAN_V4 4.4): choose VMD K and alpha by a pre-registered, EOG-based rule.

Selection data: OSF TRAIN participants only (frontal channels, real trials). Klados and OSF val/test
never influence the choice. EOG is used here at design time only.

Per (session, channel, trial) and mode k (K modes + remainder):
  R2_k      lagged (+-5 samples) regression R^2 of the mode on the trial's EOG
            (HEOG for horizontal trials, VEOG for vertical and blink trials)
  rest_k    the same R^2 on the session's rest trials (median) = the brain/EOG floor
  X_k       max(R2_k - rest_k, 0) * energy share of mode k   (eye energy above the rest floor)
Scores per setting (medians over eye trials with sum X > 0.05):
  concentration = max_k X_k / sum_k X_k                       (high: the eye sits in one mode)
  leakage       = mean over the other modes of max(R2_k - rest_k, 0)   (low: other modes eye-free)
  residual      = remainder energy share                      (low: decomposition complete)
  cap_rate      = fraction of decompositions hitting the iteration cap
Rule (fixed before running): keep K=4, alpha=2000 unless another setting has
  concentration >= base + 0.05 AND leakage <= base + 0.01 AND residual <= base + 0.01 AND
  cap_rate <= base + 0.01; among those, the highest concentration wins.

  python autovmd_stage.py --osf DIR --out DIR [--per_condition 4] [--workers N] [--limit_sessions N]
"""

import argparse
import glob
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import common4  # noqa: F401  (paths)
from common4 import FRONTAL19, FS, map_to_19, osf_split
from eog_clean.data import osf_trials
from eog_clean.vmd import rolling_decompose
from metrics import lagged

GRID = [(k, a) for k in (3, 4, 5, 6, 8) for a in (500, 1000, 2000, 4000)] + [(10, 2000), (12, 2000)]
BASE = (4, 2000)
MAX_IT, LAGS = 1000, 5
COND = {1: "rest", 2: "horizontal", 3: "vertical", 4: "blink"}


def r2(sig, A):
    c, *_ = np.linalg.lstsq(A.T, sig, rcond=None)
    res = sig - A.T @ c
    den = ((sig - sig.mean()) ** 2).sum() + 1e-20
    return float(1 - (res ** 2).sum() / den)


def session_job(args):
    path, per_condition = args
    t0 = time.time()
    try:
        trials, meta = osf_trials(Path(path))
    except (FileNotFoundError, ValueError) as e:
        return dict(session=Path(path).stem, unreadable=repr(e))
    rows = map_to_19(meta["channel_names"])
    chans = [(c, rows[c]) for c in FRONTAL19 if rows[c] is not None]
    pick, seen = [], {}
    for t in trials:
        if t["condition"] in COND and seen.get(t["condition"], 0) < per_condition:
            pick.append(t); seen[t["condition"]] = seen.get(t["condition"], 0) + 1
    out = {}
    for K, alpha in GRID:
        recs, hits, n = [], 0, 0
        for t in pick:
            cond = t["condition"]
            refs = {"H": lagged(t["eyes"][0], LAGS), "V": lagged(t["eyes"][1], LAGS)}
            for c, r in chans:
                x = t["eeg"][r].astype(np.float64)
                modes, rem, info = rolling_decompose(x, modes=K, alpha=alpha, fs=FS, max_iterations=MAX_IT)
                hits += int(info["hit_iteration_limit"]); n += 1
                streams = np.vstack([modes, rem[None]])
                energy = (streams ** 2).sum(1) / ((x - x.mean()) ** 2).sum()
                recs.append(dict(cond=cond, ch=c, energy=energy.tolist(),
                                 r2H=[r2(s, refs["H"]) for s in streams], r2V=[r2(s, refs["V"]) for s in streams]))
        out[f"{K}_{alpha}"] = dict(recs=recs, hits=hits, n=n)
    return dict(session=meta["record"], participant=meta["participant"], grid=out, seconds=round(time.time() - t0, 1))


def score(sessions, key):
    conc, leak, resid, hits, n = [], [], [], 0, 0
    per_cond = {}
    for s in sessions:
        g = s["grid"][key]
        hits += g["hits"]; n += g["n"]
        rest = {}
        for r in g["recs"]:
            if r["cond"] == 1:
                rest.setdefault(r["ch"], []).append((r["r2H"], r["r2V"]))
        for r in g["recs"]:
            resid.append(r["energy"][-1])
            if r["cond"] == 1 or r["ch"] not in rest:
                continue
            axis = 0 if r["cond"] == 2 else 1
            floor = np.median(np.array([x[axis] for x in rest[r["ch"]]]), 0)
            ex = np.maximum(np.array(r["r2H"] if axis == 0 else r["r2V"]) - floor, 0)
            X = ex * np.array(r["energy"])
            if X.sum() <= 0.05:
                continue
            b = int(X.argmax())
            conc.append(X[b] / X.sum())
            leak.append(float(np.mean(np.delete(ex, b))))
            per_cond.setdefault(r["cond"], []).append(X[b] / X.sum())
    return dict(concentration=float(np.median(conc)) if conc else float("nan"),
                leakage=float(np.median(leak)) if leak else float("nan"),
                residual=float(np.median(resid)), cap_rate=hits / max(n, 1), n_eye_trials=len(conc),
                concentration_by_condition={COND[c]: float(np.median(v)) for c, v in sorted(per_cond.items())})


def select(table):
    base = table[f"{BASE[0]}_{BASE[1]}"]
    ok = []
    for key, s in table.items():
        if key == f"{BASE[0]}_{BASE[1]}":
            continue
        if (s["concentration"] >= base["concentration"] + 0.05 and s["leakage"] <= base["leakage"] + 0.01
                and s["residual"] <= base["residual"] + 0.01 and s["cap_rate"] <= base["cap_rate"] + 0.01):
            ok.append((s["concentration"], key))
    key = max(ok)[1] if ok else f"{BASE[0]}_{BASE[1]}"
    K, alpha = map(int, key.split("_"))
    return dict(K=K, alpha=alpha, changed=bool(ok), qualifying=[k for _, k in sorted(ok, reverse=True)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--osf", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per_condition", type=int, default=4)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--limit_sessions", type=int, default=None)
    p.add_argument("--smoke", action="store_true", help="2-setting grid, local tests only")
    a = p.parse_args()
    if a.smoke:
        GRID[:] = [(4, 2000), (5, 2000)]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    split = osf_split()["sessions"]
    paths = [q for q in sorted(glob.glob(str(Path(a.osf) / "study0*/*_prep.set"))) if split.get(Path(q).stem) == "train"]
    paths = paths[: a.limit_sessions]
    print("train sessions", len(paths), flush=True)
    t0 = time.time()
    done = {}
    for f in out.glob("session_*.json"):                      # resume: finished sessions are skipped
        d = json.loads(f.read_text()); done[d["session"]] = d
    todo = [q for q in paths if Path(q).stem not in done]
    with Pool(a.workers) as pool:
        for d in pool.imap_unordered(session_job, [(q, a.per_condition) for q in todo]):
            if "unreadable" in d:
                print("unreadable", d, flush=True); continue
            (out / f"session_{d['session']}.json").write_text(json.dumps(d))
            done[d["session"]] = d
            print("done", d["session"], d["seconds"], "s", flush=True)
    sessions = list(done.values())
    table = {f"{k}_{al}": score(sessions, f"{k}_{al}") for k, al in GRID}
    choice = select(table)
    res = dict(stage="autovmd", rule="keep K=4/alpha=2000 unless concentration +0.05 and not worse on leakage, "
               "residual, cap rate (tolerance 0.01)", base=dict(K=BASE[0], alpha=BASE[1]), choice=choice,
               table=table, sessions=len(sessions), participants=sorted({s["participant"] for s in sessions}),
               per_condition=a.per_condition, seconds=round(time.time() - t0, 1))
    (out / "autovmd.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(dict(choice=choice, base=table[f"{BASE[0]}_{BASE[1]}"]), indent=1), flush=True)


if __name__ == "__main__":
    main()
