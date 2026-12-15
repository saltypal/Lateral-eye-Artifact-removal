"""One scorer for every row (ADR-005 §11, §13). Inputs: the caches (EOG, labels, clean EEG: scoring only) and a
method's outputs. Per-unit JSON; statistics across participants are in stats_v6.py.

OSF (per session, base variant):
  RF_d = sum_F |cov(s_hat_c, EOG_d)| / sum_F |cov(x_c, EOG_d)| on eye-event samples of trials of type d
         (H: horizontal trials/HEOG_LPF; V: vertical trials/VEOG_LPF; blink: blink trials/VEOG_LPF), EOG band-passed.
  corr_*: mean frontal |corr| with the evaluation EOG over all samples of those trials (v4/v5-comparable) and
          the calm floor (raw EEG on calm rest samples).
  rest change: ||s_hat - x|| / ||x|| on calm samples of rest trials: frontal (primary), whole head, per band.
  HFD (kmax 8): cleaned eye trials vs the person's raw rest trials; HFD change on rest trials.
  probe retention gains (calm placement on rest trials / overlapping an eye event on eye trials).
  decodability features (per trial, for LDA across participants in stats_v6.py).
  robustness variants: RF mean and rest change on the perturbed input.
Klados / physics (per unit): SNR whole/F/M/P, RRMSE t/f, CC, band-power error, |HFD - HFD(clean)|, clean-input change.
"""
import numpy as np

from common6 import BACK, BANDS, FRONT, FRONT5, IDX, MIDDLE, POST, REGIONS
import metrics as M
from eog_clean.paper_methods import higuchi_dimension

TYPES = (("H", 2, 0), ("V", 3, 1), ("blink", 4, 1))


def _cov(a, b):
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    return (a * b).mean(-1)


def _corr(a, b):
    return _cov(a, b) / (a.std(-1) * b.std(-1) + 1e-12)


def _cat(arr, sel):
    """arr (N, ..., T), sel (N, T) bool -> (..., n)."""
    return np.concatenate([a[..., s] for a, s in zip(arr, sel)], -1) if sel.any() else None


def hfd_rows(x, rows):
    return np.array([[higuchi_dimension(t[r]) for r in rows] for t in x])


def osf_metrics(u, out, x=None, light=False):
    """u: OSF unit (cache arrays), out (N,19,T). x defaults to u['x']."""
    x = u["x"] if x is None else x
    mask, cond, lab, E = u["mask"], u["cond"], u["lab"], u["eog_eval"]
    Fr = [r for r in FRONT if mask[r]]
    res = {}
    rfs = []
    for name, c, d in TYPES:
        tr = cond == c
        if not tr.any():
            continue
        ev = lab & tr[:, None]
        so, xo, eo = _cat(out[:, Fr], ev), _cat(x[:, Fr], ev), _cat(E[:, d], ev)
        if so is None:
            continue
        rf = float(np.abs(_cov(so, eo[None])).sum() / (np.abs(_cov(xo, eo[None])).sum() + 1e-12))
        rfs.append(rf)
        res[f"RF_{name}"] = rf
        alls = np.concatenate(list(out[tr][:, Fr]), -1), np.concatenate(list(x[tr][:, Fr]), -1)
        ea = np.concatenate(list(E[tr, d]), -1)
        res[f"corr_{name}"] = float(np.abs(_corr(alls[0], ea[None])).mean())
        res[f"corr_{name}_raw"] = float(np.abs(_corr(alls[1], ea[None])).mean())
        res[f"corr_{name}_events"] = float(np.abs(_corr(so, eo[None])).mean())
    calm = (~lab) & (cond == 1)[:, None]
    if calm.any():
        xc = _cat(x[:, Fr], calm)
        for name, c, d in TYPES:
            res[f"corr_{name}_calm_floor"] = float(np.abs(_corr(xc, _cat(E[:, d], calm)[None])).mean())
        dif, xx = out - x, x
        res["rest_change_F"] = float(np.sqrt((_cat(dif[:, Fr], calm) ** 2).sum() / ((xc ** 2).sum() + 1e-12)))
        allr = [r for r in range(19) if mask[r]]
        res["rest_change_whole"] = float(np.sqrt((_cat(dif[:, allr], calm) ** 2).sum() /
                                                  ((_cat(xx[:, allr], calm) ** 2).sum() + 1e-12)))
        for R, rows in (("M", MIDDLE), ("P", POST)):
            rr = [r for r in rows if mask[r]]
            res[f"rest_change_{R}"] = float(np.sqrt((_cat(dif[:, rr], calm) ** 2).sum() /
                                                     ((_cat(xx[:, rr], calm) ** 2).sum() + 1e-12)))
        if not light:
            for b, (lo, hi) in BANDS.items():
                db, xb = M.bandpass(dif[:, Fr], lo, hi), M.bandpass(x[:, Fr], lo, hi)
                res[f"rest_change_F_{b}"] = float(np.sqrt((_cat(db, calm) ** 2).sum() / ((_cat(xb, calm) ** 2).sum() + 1e-12)))
    res["RF_mean"] = float(np.mean(rfs)) if rfs else None
    if light:
        return res
    rest, eyes = cond == 1, cond > 1
    if rest.any() and eyes.any():
        h_rest_raw = hfd_rows(x[rest], Fr)
        res["hfd_events_vs_calm"] = float(np.abs(hfd_rows(out[eyes], Fr).mean(0) - h_rest_raw.mean(0)).mean())
        res["hfd_events_vs_calm_raw"] = float(np.abs(hfd_rows(x[eyes], Fr).mean(0) - h_rest_raw.mean(0)).mean())
        res["hfd_rest_change"] = float(np.abs(hfd_rows(out[rest], Fr) - h_rest_raw).mean())
    tr = cond == 2
    if tr.any():
        eh = np.concatenate(list(E[tr, 0]), -1)
        for ch in ("T3", "T4"):
            r = IDX[ch]
            res[f"back_corr_H_{ch}"] = float(abs(_corr(np.concatenate(list(out[tr, r]), -1), eh)))
            res[f"back_corr_H_{ch}_raw"] = float(abs(_corr(np.concatenate(list(x[tr, r]), -1), eh)))
    res["features"] = features(out, mask).round(4).tolist()
    res["cond"] = cond.tolist()
    return res


def features(out, mask):
    """per trial: log power 0.5-4 Hz of F3 F4 F7 F8 Fz and of F8-F7 (eye decodability, LDA)."""
    low = M.bandpass(out, 0.5, 4)
    f = [np.log(np.mean(low[:, r] ** 2, -1) + 1e-12) for r in FRONT5]
    f.append(np.log(np.mean((low[:, IDX["F8"]] - low[:, IDX["F7"]]) ** 2, -1) + 1e-12))
    return np.stack(f, 1)


def probe_metrics(u, out_base, out_probe, probe, on_event):
    """gain = (F(x+p) - F(x)) . p / p . p over frontal rows (and whole head), split by placement."""
    Fr = [r for r in FRONT if u["mask"][r]]
    res = {}
    for name, sel in (("calm", ~on_event & (u["cond"] == 1)), ("event", on_event & (u["cond"] > 1))):
        if sel.any():
            d = out_probe[sel] - out_base[sel]
            res[f"gain_F_{name}"] = M.probe_retention(out_probe[sel][:, Fr], out_base[sel][:, Fr], probe[sel][:, Fr])["gain"]
            res[f"gain_whole_{name}"] = float((d * probe[sel]).sum() / ((probe[sel] ** 2).sum() + 1e-12))
    return res


def klados_metrics(x, s, out, mask, kind):
    res = {}
    rows = {R: [r for r in rr if mask[r]] for R, rr in REGIONS.items()}
    allr = [r for r in range(19) if mask[r]]
    if kind == "clean":
        res["clean_change"] = float(np.sqrt(((out[allr] - s[allr]) ** 2).sum() / ((s[allr] ** 2).sum() + 1e-12)))
        res["clean_change_F"] = float(np.sqrt(((out[rows["F"]] - s[rows["F"]]) ** 2).sum() / ((s[rows["F"]] ** 2).sum() + 1e-12)))
        return res
    res["snr_whole"] = M.snr_db(out[allr], s[allr])
    for R, rr in rows.items():
        res[f"snr_{R}"] = M.snr_db(out[rr], s[rr])
    res["rrmse_t"] = M.rrmse_t(out[allr], s[allr])
    res["rrmse_f"] = M.rrmse_f(out[allr], s[allr])
    res["cc"] = M.cc(out[allr], s[allr])
    bp = M.band_power_error_db(out[rows["F"]], s[rows["F"]])
    res["band_power_err_F_db"] = float(np.mean([abs(v) for v in bp.values()])) if isinstance(bp, dict) else float(bp)
    res["hfd_err_F"] = float(np.mean([abs(higuchi_dimension(out[r]) - higuchi_dimension(s[r])) for r in rows["F"]]))
    return res


def score_fold(units_osf, units_kl, outputs, light_variants=True):
    """outputs: {unit key: array} (OSF (N,19,T); Klados continuous (19,T)). Returns per-unit dict."""
    res = dict(osf={}, klados={})
    base = {u["session"]: u for u in units_osf if u["variant"] == "base"}
    for u in units_osf:
        if u["key"] not in outputs:
            continue
        out = outputs[u["key"]]
        s = u["session"]
        r = res["osf"].setdefault(s, dict(participant=u["participant"]))
        if u["variant"] == "base":
            r.update(osf_metrics(u, out))
        elif u["variant"].startswith("p_"):
            bkey = base[s]["key"]
            if bkey in outputs:
                r[u["variant"]] = probe_metrics(u, outputs[bkey], out, u["probe"], u["on_event"])
        else:
            r[u["variant"]] = osf_metrics(u, out, x=u["x"], light=light_variants)
    for u in units_kl:
        if u["key"] in outputs:
            res["klados"][u["key"]] = dict(kind=u["kind"], **klados_metrics(u["x"], u["s"], outputs[u["key"]], u["mask"], u["kind"]))
    return res


def summary(res):
    """Means over sessions / units for logs."""
    o = list(res["osf"].values())
    keys = ["RF_H", "RF_V", "RF_blink", "RF_mean", "rest_change_F", "corr_H", "corr_V", "corr_blink"]
    out = {k: float(np.nanmean([v.get(k, np.nan) if v.get(k) is not None else np.nan for v in o])) for k in keys if o}
    for p in ("p_slow", "p_theta", "p_alpha"):
        g = [v[p].get("gain_F_calm", np.nan) for v in o if p in v]
        out[f"{p}_gain_F_calm"] = float(np.nanmean(g)) if g else None
    kl = res["klados"].values()
    for kind in ("klados", "kphys", "ophys"):
        v = [x["snr_whole"] for x in kl if x["kind"].startswith(kind) and "snr_whole" in x]
        if v:
            out[f"snr_{kind}"] = float(np.mean(v))
    v = [x["clean_change"] for x in kl if x["kind"] == "clean"]
    if v:
        out["clean_change"] = float(np.mean(v))
    return out
