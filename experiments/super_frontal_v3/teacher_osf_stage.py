"""E3 (OSF): regional VMD-ASR teacher on real OSF and OSF-SemiSim; H1 test; teacher streams.

Input: the E2 output (osf_<session>.npz + split.json). EEG only at every step that produces
an output; EOG is used only to score, and OSF-SemiSim ground truth only to score/select.

Pass 1 (grid): per session, ASR calibrated on that session's block-1 rest trials (separately
  per region and stream), applied to block-2 real trials and to all OSF-SemiSim windows;
  every configuration is scored (real: E1 metrics; SemiSim: SNR + clean-input change).
Selection: per family, the configuration with the best pooled SemiSim whole-head SNR over
  TRAIN+VAL participants. H1: per family and rest-change budget (1/2/5%), the configuration
  with the lowest frontal HEOG |corr| on horizontal trials within budget (train+val),
  evaluated on TEST participants.
Pass 2 (final): selected configurations re-run -> full metric suite on test participants,
  and teacher streams (removal in modes 1-2 + confidence) for every real trial and SemiSim
  window of every session (the student's OSF inputs).

  python teacher_osf_stage.py --prep DIR --out DIR [--workers N] [--tiny]
"""

import argparse
import itertools
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.signal import welch

import common  # noqa: F401
from common import FRONTAL19, FS, NONFRONTAL19, regions_present
from metrics import clean_input_change, neural_loss_report, rrmse_f, rrmse_t, cc, snr_db
from teacher import WIN_LEN, BlockASR, calibrate, confidence, ocular_basis, refine, robust_sigma

GRID_CUT = {0: [5, 10, 20, 30], 1: [3, 5, 10, 20], 2: [10, 20]}
LAMBDAS = [1.0, 3.0]
CHUNK = 32
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
G = {}


def configurations(grid, lambdas):
    cfgs = [dict(name="raw", family="raw", cut={}, lam=0.0)]
    for c in grid[0]:
        cfgs.append(dict(name=f"bb_whole_{c}", family="broadband_whole", cut={("all", 0): c}, lam=0.0))
        cfgs.append(dict(name=f"bb_regional_{c}", family="broadband_regional",
                         cut={("frontal", 0): c, ("nonfrontal", 0): c}, lam=0.0))
    for c1, c2 in itertools.product(grid[1], grid[2] + [None]):
        cfgs.append(dict(name=f"mode_whole_{c1}_{c2}", family="mode_whole",
                         cut={("all", 1): c1, ("all", 2): c2}, lam=0.0))
    for cF, cP, c2 in itertools.product(grid[1], grid[1] + [None], grid[2] + [None]):
        cut = {("frontal", 1): cF, ("nonfrontal", 1): cP, ("frontal", 2): c2, ("nonfrontal", 2): c2}
        cfgs.append(dict(name=f"mode_regional_{cF}_{cP}_{c2}", family="mode_regional", cut=cut, lam=0.0))
        for lam in lambdas:
            cfgs.append(dict(name=f"vmd_rasr_{cF}_{cP}_{c2}_l{lam:g}", family="vmd_rasr", cut=cut, lam=lam))
    return cfgs


def streams_of(x, vmd):
    return np.stack([x.astype(float), vmd[:, 0].astype(float), vmd[:, 1].astype(float)], 1)


def bandpower(x):
    f, p = welch(x, FS, nperseg=400, axis=-1)
    return {b: p[:, (f >= lo) & (f < hi)].mean(-1) for b, (lo, hi) in BANDS.items()}


def corr_rows(x, e):
    x = x - x.mean(-1, keepdims=True)
    e = e - e.mean()
    return (x @ e) / (np.linalg.norm(x, axis=-1) * np.linalg.norm(e) + 1e-12)


def real_score(X, Y, eyes, cond, fr, nf):
    """E1 metrics for one session (X input trials, Y outputs, available rows only)."""
    att = {"horizontal": [], "vertical": [], "blink": []}
    rest, low = [], []
    amp = 0.0
    for x, y, e, c in zip(X, Y, eyes, cond):
        amp = max(amp, float(np.linalg.norm(y) / (np.linalg.norm(x) + 1e-12)))
        if c == 1:
            bx, by = bandpower(x), bandpower(y)
            rest.append(dict(waveform_change=float(np.linalg.norm(y - x) / np.linalg.norm(x)),
                             **{b: float(np.mean(np.abs(10 * np.log10((by[b] + 1e-20) / (bx[b] + 1e-20))))) for b in BANDS}))
            continue
        r = np.abs(corr_rows(y, e[0] if c == 2 else e[1]))
        att[{2: "horizontal", 3: "vertical", 4: "blink"}[int(c)]].append(
            dict(frontal=float(r[fr].mean()), nonfrontal=float(r[nf].mean())))
        low.append(float(10 * np.log10((bandpower(y)["delta"].mean() + 1e-20) / (bandpower(x)["delta"].mean() + 1e-20))))
    out = {k: {r: float(np.mean([v[r] for v in vals])) for r in ("frontal", "nonfrontal")} for k, vals in att.items() if vals}
    out["eye_delta_power_change_db"] = float(np.mean(low)) if low else 0.0
    out["rest"] = {k: float(np.mean([p[k] for p in rest])) for k in rest[0]} if rest else {}
    out["max_amplification"] = amp
    out["unstable"] = bool(amp > 3 or out["rest"].get("waveform_change", 0) > 1 or not np.isfinite(amp))
    return out


def load_session(path):
    z = np.load(path)
    d = {k: z[k] for k in z.files}
    mask = d["mask"].astype(bool)
    cond, block = d["real_condition"], d["real_block"]
    calib_idx = np.where((cond == 1) & (block == 1))[0]
    score_idx = np.where(block == 2)[0]
    if len(calib_idx) < 3 or len(score_idx) == 0:          # no block labels: chronological halves
        rest = np.where(cond == 1)[0]
        calib_idx = rest[: max(3, len(rest) // 2)]
        score_idx = np.setdiff1d(np.arange(len(cond)), calib_idx)
    d.update(mask=mask, calib_idx=calib_idx, score_idx=score_idx)
    return d


def fit_session(d):
    mask = d["mask"]
    present = regions_present(mask)
    regions = {"frontal": present["frontal"], "nonfrontal": present["nonfrontal"],
               "all": [i for i in range(19) if mask[i]]}
    calib = np.concatenate([streams_of(d["real_x"][i], d["real_vmd"][i]) for i in d["calib_idx"]], -1)
    cals = {}
    for region, rows in regions.items():
        for stream in (0, 1, 2):
            try:
                cals[(region, stream)] = calibrate(calib[rows, stream], FS, WIN_LEN[stream]) if len(rows) >= 2 else None
            except Exception:
                cals[(region, stream)] = None
    sigma = np.ones((19, 3))
    for c in regions["all"]:
        sigma[c] = [robust_sigma(calib[c, s]) for s in range(3)]
    status = {f"{r}/{s}": (v["status"] if v else "failed") for (r, s), v in cals.items()}
    return regions, cals, sigma, status


def block_removals(streams, regions, cals, sigma, grid, lambdas):
    out = {}
    for region, rows in regions.items():
        for stream, cuts in grid.items():
            for cut in cuts:
                X = streams[rows, stream]
                rem = X - BlockASR(cals[(region, stream)], cut, FS, CHUNK).transform(X)
                out[(region, stream, cut, 0.0)] = rem.astype(np.float32)
                if region != "all" and stream in (1, 2):
                    for lam in lambdas:
                        dd = np.zeros((len(rows), 3, X.shape[1]))
                        dd[:, stream] = rem
                        out[(region, stream, cut, lam)] = refine(dd, sigma[rows], lam, streams=(stream,))[:, stream].astype(np.float32)
    return out


def removal(rem, cfg, regions, T):
    d = np.zeros((19, T))
    for (region, stream), cut in cfg["cut"].items():
        if cut is None:
            continue
        lam = cfg["lam"] if (region != "all" and stream in (1, 2)) else 0.0
        key = (region, stream, cut, lam)
        if key in rem:
            d[regions[region]] += rem[key]
    return d


def grid_job(path):
    t0 = time.time()
    d = load_session(path)
    regions, cals, sigma, status = fit_session(d)
    fr = [i for i in FRONTAL19 if d["mask"][i]]
    nf = [i for i in NONFRONTAL19 if d["mask"][i]]
    rows = regions["all"]
    grid, lambdas, cfgs = G["grid"], G["lambdas"], G["cfgs"]
    si = d["score_idx"][: G.get("max_windows")] if G.get("max_windows") else d["score_idx"]
    n_semi = len(d["semi_dirty"]) if not G.get("max_windows") else min(G["max_windows"], len(d["semi_dirty"]))
    real_rem = [block_removals(streams_of(d["real_x"][i], d["real_vmd"][i]), regions, cals, sigma, grid, lambdas) for i in si]
    semi_rem = [block_removals(streams_of(d["semi_dirty"][j], d["semi_vmd"][j]), regions, cals, sigma, grid, lambdas) for j in range(n_semi)]
    clean_rem = [block_removals(streams_of(d["semi_clean"][j], d["semi_clean_vmd"][j]), regions, cals, sigma, grid, lambdas) for j in range(n_semi)]
    T = d["real_x"].shape[-1]
    Yc = d["semi_clean"][:n_semi].astype(float)
    Xs = d["semi_dirty"][:n_semi].astype(float)
    res = {}
    for cfg in cfgs:
        Yr = [d["real_x"][i] - removal(r, cfg, regions, T) for i, r in zip(si, real_rem)]
        rs = real_score([d["real_x"][i][rows] for i in si], [y[rows] for y in Yr],
                        [d["real_eyes"][i] for i in si], d["real_condition"][si],
                        [rows.index(c) for c in fr], [rows.index(c) for c in nf])
        O = np.stack([Xs[j] - removal(semi_rem[j], cfg, regions, T) for j in range(n_semi)])
        CI = np.stack([Yc[j] - removal(clean_rem[j], cfg, regions, T) for j in range(n_semi)])
        res[cfg["name"]] = dict(
            real=rs,
            semi=dict(sig_F=float((Yc[:, fr] ** 2).sum()), sig_NF=float((Yc[:, nf] ** 2).sum()),
                      err_F=float(((O - Yc)[:, fr] ** 2).sum()), err_NF=float(((O - Yc)[:, nf] ** 2).sum()),
                      cic=float(((CI - Yc)[:, rows] ** 2).sum())))
    rec = Path(path).stem.replace("osf_", "")
    print(f"{rec}: grid {len(cfgs)} configs, {len(si)} real + {n_semi} semi windows, {time.time() - t0:.0f}s", flush=True)
    return rec, dict(status=status, results=res)


def final_job(path):
    """Selected configurations: full metrics; teacher streams for every window."""
    d = load_session(path)
    regions, cals, sigma, _ = fit_session(d)
    rec = Path(path).stem.replace("osf_", "")
    fr = [i for i in FRONTAL19 if d["mask"][i]]
    nf = [i for i in NONFRONTAL19 if d["mask"][i]]
    rows = regions["all"]
    T = d["real_x"].shape[-1]
    sel = G["selected"]
    names = {c["name"] for c in sel.values()}
    need_cut = {}
    for c in sel.values():
        for (region, stream), cut in c["cut"].items():
            if cut is not None:
                need_cut.setdefault(stream, set()).add(cut)
    grid = {s: sorted(v) for s, v in need_cut.items()}
    lambdas = sorted({c["lam"] for c in sel.values() if c["lam"] > 0})
    mw = G.get("max_windows")
    si = d["score_idx"][:mw] if mw else d["score_idx"]
    n_semi = min(mw, len(d["semi_dirty"])) if mw else len(d["semi_dirty"])
    out = {"session": rec, "families": {}}
    semi_rem = [block_removals(streams_of(d["semi_dirty"][j], d["semi_vmd"][j]), regions, cals, sigma, grid, lambdas) for j in range(n_semi)]
    clean_rem = [block_removals(streams_of(d["semi_clean"][j], d["semi_clean_vmd"][j]), regions, cals, sigma, grid, lambdas) for j in range(n_semi)]
    real_rem = [block_removals(streams_of(d["real_x"][i], d["real_vmd"][i]), regions, cals, sigma, grid, lambdas) for i in si]
    Yc, Xs = d["semi_clean"][:n_semi].astype(float), d["semi_dirty"][:n_semi].astype(float)
    E = d["semi_eyes"][:n_semi].astype(float)
    for fam, cfg in sel.items():
        O = np.stack([Xs[j] - removal(semi_rem[j], cfg, regions, T) for j in range(n_semi)])
        CI = np.stack([Yc[j] - removal(clean_rem[j], cfg, regions, T) for j in range(n_semi)])
        Yr = [d["real_x"][i] - removal(r, cfg, regions, T) for i, r in zip(si, real_rem)]
        out["families"][fam] = dict(
            config=cfg["name"],
            real=real_score([d["real_x"][i][rows] for i in si], [y[rows] for y in Yr], [d["real_eyes"][i] for i in si],
                            d["real_condition"][si], [rows.index(c) for c in fr], [rows.index(c) for c in nf]),
            semi=dict(snr_frontal=snr_db(O[:, fr], Yc[:, fr]), snr_nonfrontal=snr_db(O[:, nf], Yc[:, nf]),
                      snr_whole=snr_db(O[:, rows], Yc[:, rows]), rrmse_t=rrmse_t(O[:, rows], Yc[:, rows]),
                      rrmse_f=rrmse_f(O[:, rows], Yc[:, rows]), cc=cc(O[:, rows], Yc[:, rows]),
                      neural_loss=neural_loss_report(O[:, rows], Yc[:, rows], E),
                      clean_input_change=clean_input_change(CI[:, rows], Yc[:, rows])))
    # teacher streams for the student (selected VMD-RASR), every real trial and SemiSim window
    cfg, basis = sel[G["stream_family"]], G["basis"]
    teach = {}
    for split, X, V in (("real", d["real_x"], d["real_vmd"]), ("semi", d["semi_dirty"], d["semi_vmd"])):
        n = len(X) if not mw else min(mw, len(X))
        tr = np.zeros((len(X), 19, 2, T), np.float16)
        ka = np.zeros((len(X), 19, T), np.float16)
        for i in range(n):
            streams = streams_of(X[i], V[i])
            d_raw = np.zeros((19, 3, T))
            for (region, stream), cut in cfg["cut"].items():
                if cut is None:
                    continue
                rr = regions[region]
                if len(rr) < 2:
                    continue
                Xb = streams[rr, stream]
                d_raw[rr, stream] = Xb - BlockASR(cals[(region, stream)], cut, FS, CHUNK).transform(Xb)
            d_ref = refine(d_raw, sigma, cfg["lam"])
            tr[i] = d_ref[:, 1:3].astype(np.float16)
            ka[i] = confidence(d_raw, d_ref, sigma, basis, d["mask"]).astype(np.float16)
        teach[f"{split}_teacher"], teach[f"{split}_kappa"] = tr, ka
    np.savez(Path(G["out"]) / f"teacher_osf_{rec}.npz", **teach)
    print(f"{rec}: final metrics + teacher streams written", flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prep", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--stream_family", default="vmd_rasr", choices=["vmd_rasr", "vmd_rasr_safe"])
    a = p.parse_args()
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prep = Path(a.prep)
    split = json.loads((prep / "split.json").read_text())["sessions"]
    paths = sorted(str(q) for q in prep.glob("osf_*.npz"))
    grid, lambdas = GRID_CUT, LAMBDAS
    if a.tiny:
        import teacher
        teacher.FIT_STEPS = [0.05, 0.05]
        grid, lambdas = {0: [20], 1: [5, 20], 2: [20]}, [1.0]
        G["max_windows"] = 4
    cfgs = configurations(grid, lambdas)
    G.update(grid=grid, lambdas=lambdas, cfgs=cfgs, out=str(out), stream_family=a.stream_family)
    with Pool(a.workers) as pool:
        grid_res = dict(pool.map(grid_job, paths, chunksize=1))
    print(f"pass 1 done in {time.time() - t0:.0f}s", flush=True)

    sel_s = [s for s in grid_res if split.get(s) in ("train", "val")] or list(grid_res)
    test_s = [s for s in grid_res if split.get(s) == "test"] or list(grid_res)

    def semi_snr(name, ss):
        num = sum(grid_res[s]["results"][name]["semi"]["sig_F"] + grid_res[s]["results"][name]["semi"]["sig_NF"] for s in ss)
        den = sum(grid_res[s]["results"][name]["semi"]["err_F"] + grid_res[s]["results"][name]["semi"]["err_NF"] for s in ss)
        return 10 * np.log10(num / den)

    def med(name, ss, f):
        vals = [f(grid_res[s]["results"][name]["real"]) for s in ss]
        vals = [v for v in vals if v is not None]
        return float(np.median(vals)) if vals else float("nan")

    rest_change = lambda r: r["rest"].get("waveform_change")  # noqa: E731
    horiz = lambda r: r.get("horizontal", {}).get("frontal")  # noqa: E731
    families = ["raw", "broadband_whole", "broadband_regional", "mode_whole", "mode_regional", "vmd_rasr"]
    selected = {}
    for fam in families:
        cs = [c for c in cfgs if c["family"] == fam]
        selected[fam] = max(cs, key=lambda c: semi_snr(c["name"], sel_s))
    safe = [c for c in cfgs if c["family"] == "vmd_rasr" and med(c["name"], sel_s, rest_change) <= 0.02]
    selected["vmd_rasr_safe"] = max(safe, key=lambda c: semi_snr(c["name"], sel_s)) if safe else selected["raw"]
    # H1: lowest horizontal |corr| within a rest-change budget (chosen on train+val, scored on test)
    h1 = {}
    for budget in (0.01, 0.02, 0.05):
        h1[str(budget)] = {}
        for fam in families:
            cs = [c for c in cfgs if c["family"] == fam and med(c["name"], sel_s, rest_change) <= budget]
            if not cs:
                continue
            best = min(cs, key=lambda c: med(c["name"], sel_s, horiz))
            h1[str(budget)][fam] = dict(config=best["name"],
                                        test_horizontal_frontal=med(best["name"], test_s, horiz),
                                        test_rest_change=med(best["name"], test_s, rest_change),
                                        test_vertical_frontal=med(best["name"], test_s, lambda r: r.get("vertical", {}).get("frontal")),
                                        test_blink_frontal=med(best["name"], test_s, lambda r: r.get("blink", {}).get("frontal")))
    # ocular basis for kappa from TRAIN participants' SemiSim artifacts
    arts = []
    for q in paths:
        s = Path(q).stem.replace("osf_", "")
        if split.get(s) == "train" or not any(v == "train" for v in split.values()):
            z = np.load(q)
            arts.append(np.concatenate(list(z["semi_dirty"] - z["semi_clean"]), -1))
    G.update(selected=selected, basis=ocular_basis(np.concatenate(arts, -1)))
    with Pool(a.workers) as pool:
        finals = pool.map(final_job, paths, chunksize=1)
    report = dict(stage="E3-osf", seconds=round(time.time() - t0, 1), split=split,
                  selection_sessions=sel_s, test_sessions=test_s,
                  selected={k: v["name"] for k, v in selected.items()}, h1=h1,
                  final=finals,
                  grid={s: {n: r for n, r in v["results"].items()} for s, v in grid_res.items()},
                  calibration_status={s: v["status"] for s, v in grid_res.items()},
                  settings=dict(grid={str(k): v for k, v in grid.items()}, lambdas=lambdas, chunk=CHUNK,
                                win_len={str(k): v for k, v in WIN_LEN.items()},
                                selection="pooled OSF-SemiSim whole-head SNR, train+val participants"))
    (out / "e3_osf.json").write_text(json.dumps(report, indent=1, default=float))
    for fam in families + ["vmd_rasr_safe"]:
        rows_ = [f["families"][fam] for f in finals if f["session"] in test_s]
        print(fam, selected[fam]["name"],
              "semi SNR %.2f" % np.median([r["semi"]["snr_whole"] for r in rows_]),
              "H %.3f" % np.median([r["real"].get("horizontal", {}).get("frontal", np.nan) for r in rows_]),
              "blink %.3f" % np.median([r["real"].get("blink", {}).get("frontal", np.nan) for r in rows_]),
              "rest %.3f" % np.median([r["real"]["rest"].get("waveform_change", np.nan) for r in rows_]), flush=True)
    print(f"wrote e3_osf.json ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
