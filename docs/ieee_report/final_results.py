"""Result access for the final report "Regional approach for Lateral Eye Artifact Removal".

Every number in the report and its result figures comes from the saved JSON files read here:

  final model     results/kaggle_v3final_r3c/runs/final/{gan3,detector,eognet}.json   (swap with --final)
  training stages experiments/.../results/kaggle_v3final (150 ep), results/kaggle_v3final_r1, _r2, _r3c (+50, +50, +250)
  EEG-only baselines experiments/.../results/baselines_out/*.json (plain VMD, SVMD+FCM, VME-GMETV, ICA+ICLabel)
  2-fold pilot    experiments/.../results/kaggle_v3pilot/runs/fold{0,1}
  CNN-LSTM        experiments/.../results/kaggle/main/runs/fold*/cnnlstm2.json (+ posteval_b for OSF rest |r|)
  VMD baselines   experiments/.../results/kaggle/base/baselines.json  (raw, VME-GMETV, EOG regression)
  Auto-VMD v2     experiments/.../results/autovmd_v2.json
  ASR study       docs/ieee_report/asr_results.json (companion 12-channel study)
  whole head      wholehead.json (SF-GAN front + asrpy ASR back), optional until it arrives
  held-out 5-fold experiments/.../results/kaggle_cv5: runs/fold*/gan3.json (method "cv": each of the 53 Klados
                  recordings scored once by the fold model that never saw it), wholehead_fold*.json, cv5_summary.json

Klados aggregation: per recording first (as score_v1g does), then the mean over the recordings of the chosen folds,
so methods compared on the same folds are compared on exactly the same recordings.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EXP = REPO / "experiments" / "super_frontal_v1gan" / "results"
BANDS = ("band_delta", "band_theta", "band_alpha", "band_beta", "band_gamma")
MODES = ("none", "est", "real")
PILOT_FOLDS = (0, 1)
ALL_FOLDS = (0, 1, 2, 3, 4)
CV = EXP / "kaggle_cv5"


def _j(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def _rec_vals(block, key):
    """block = one scorer output with per_recording -> {rec: value}."""
    pr = block.get("per_recording") if block else None
    if not pr:
        return {}
    if key == "band_mean":
        v = np.mean([pr[b] for b in BANDS], 0)
    elif key == "dsnr":
        v = np.array(pr["snr"]) - np.array(pr["snr_in"])
    elif key in pr:
        v = pr[key]
    else:
        return {}
    return {int(r): float(x) for r, x in zip(pr["recs"], v)}


class Results:
    def __init__(self, final_dir=None, final_ckpt="modes_snrbest", pilot_ckpt="modes", wholehead=None, stages=None):
        self.final_dir = Path(final_dir or REPO / "results/kaggle_v3final_r3c/runs/final")
        self.final = _j(self.final_dir / "gan3.json")
        self.final_det = _j(self.final_dir / "detector.json")
        self.final_eog = _j(self.final_dir / "eognet.json")
        self.final_ckpt, self.pilot_ckpt = final_ckpt, pilot_ckpt
        self.final_name = self.final_dir.parents[1].name.replace("kaggle_v3final", "sf3-final").replace("_", "-")
        pdir = EXP / "kaggle_v3pilot/runs"
        self.pilot = {f: _j(pdir / f"fold{f}/gan3.json") for f in PILOT_FOLDS}
        self.pilot_det = {f: _j(pdir / f"fold{f}/detector.json") for f in PILOT_FOLDS}
        self.pilot_eog = {f: _j(pdir / f"fold{f}/eognet.json") for f in PILOT_FOLDS}
        self.base = _j(EXP / "kaggle/base/baselines.json")
        self.cnn = {f: _j(EXP / f"kaggle/main/runs/fold{f}/cnnlstm2.json") for f in range(5)}
        self.cnn = {f: v for f, v in self.cnn.items() if v}
        self.pe = _j(EXP / "posteval_b/posteval.json")
        self.av = _j(EXP / "autovmd_v2.json")
        self.asr = _j(HERE / "asr_results.json")
        self.wh_fold0 = _j(wholehead) if wholehead else None   # final model, fold-0 test recordings (in-sample)
        self.cvg = {f: _j(CV / f"runs/fold{f}/gan3.json") for f in ALL_FOLDS}
        self.cvg = {f: g for f, g in self.cvg.items() if g}
        self.cv = _j(CV / "cv5_summary.json")
        self.cvdet = {f: _j(CV / f"runs/fold{f}/detector.json") for f in self.cvg}
        cvw = [_j(CV / f"wholehead_fold{f}.json") for f in ALL_FOLDS]
        self.wh = cv_wholehead(cvw) if all(cvw) else self.wh_fold0
        # external baselines in the BASELINES_HANDOFF.md format (e.g. svmd_fcm.json, vmd_plain.json), when they exist
        self.ext = {}
        for d in (EXP / "baselines_out", REPO / "results" / "baselines_out"):
            for p in sorted(d.glob("*.json")) if d.exists() else []:
                self.ext[p.stem] = _j(p)
        # frontal-channel baselines rerun on the held-out folds (ICA + ICLabel with least-squares back-projection
        # replaces the older average-reference version; four further published methods)
        TB = EXP / "teammate_baselines"
        for m in ("ica_iclabel", "armbr", "eegoarnet", "kmeans_ssa", "icunet"):
            if (TB / f"{m}.json").exists():
                self.ext[m] = _j(TB / f"{m}.json")
        self.tb = {p.stem: _j(p) for p in sorted(TB.glob("*.json"))} if TB.exists() else {}
        st = stages or [("Stage 1 (150 ep)", EXP / "kaggle_v3final/runs/final/gan3.json"),
                        ("Stage 2 +50", REPO / "results/kaggle_v3final_r1/runs/final/gan3.json"),
                        ("Stage 3 +50", REPO / "results/kaggle_v3final_r2/runs/final/gan3.json"),
                        ("Stage 4 +250", REPO / "results/kaggle_v3final_r3c/runs/final/gan3.json")]
        self.stages = [(n, _j(p)) for n, p in st if _j(p)]

    # ------------------------------------------------------------------------------------------ raw blocks
    def _kl_blocks(self, m, mode, folds, src, tag):
        """-> list of scorer blocks (one per fold) for method m on Klados (src klados | kphys)."""
        if m in self.ext:            # newer full re-scores (same windows, folds and scorer) take priority
            d = self.ext[m].get("klados" if src == "klados" else "klados_phys", {})
            return [d[str(f)] for f in folds if str(f) in d] if tag == "always" else []
        if m in ("raw", "vme_gmetv", "eog_reg"):
            return [self.base[src][str(f)][m] for f in folds if str(f) in self.base.get(src, {})]
        if m == "cnn":
            return [self.cnn[f]["modes"][mode][f"{src}_{tag}"] for f in folds if f in self.cnn]
        if m == "pilot":
            return [self.pilot[f][self.pilot_ckpt][mode][f"{src}_{tag}"] for f in folds if self.pilot.get(f)]
        if m == "final":
            return [self.final[self.final_ckpt][mode][f"{src}_{tag}"]]
        if m == "cv":                # held-out: all five fold models, whatever folds is
            return [g["modes_snrbest"][mode][f"{src}_{tag}"] for g in self.cvg.values()]
        raise KeyError(m)

    def kl_rec(self, m, key="snr", mode="none", folds=ALL_FOLDS, src="klados", tag="always"):
        out = {}
        for b in self._kl_blocks(m, mode, folds, src, tag):
            out.update(_rec_vals(b, key))
        return out

    def kl(self, m, key="snr", mode="none", folds=ALL_FOLDS, src="klados", tag="always"):
        """Mean over recordings (pooled across the folds)."""
        if (m in ("raw", "vme_gmetv", "eog_reg") or m in self.ext) and tag == "gated":
            return None
        if m in ("svmd_fcm", "vmd_plain") and m not in self.ext:
            return None
        v = self.kl_rec(m, key, mode, folds, src, tag)
        if v:
            return float(np.mean(list(v.values())))
        bl = [b[key] for b in self._kl_blocks(m, mode, folds, src, tag) if key in b]
        return float(np.mean(bl)) if bl else None

    # ------------------------------------------------------------------------------------------------ OSF
    def has(self, m):
        return m in self.ext or m not in ("svmd_fcm", "vmd_plain")

    def osf(self, m, key, mode="none", tag="always", folds=PILOT_FOLDS):
        if not self.has(m):
            return None
        if m == "raw":
            return 0.0 if key in ("rest_change", "rest_hfd", "rest_ab_db") else (
                1.0 if key == "rf" else self.pe["raw"]["base"].get(key, self.base["osf"]["raw"].get(key)))
        if m in self.ext:
            return self.ext[m].get("osf", {}).get(key) if tag == "always" else None
        if m in ("vme_gmetv", "eog_reg"):
            if tag == "gated":
                return None
            v = self.base["osf"][m].get(key)
            if v is None and m == "eog_reg":
                v = self.pe["eog_reg"]["base"].get(key)
            return v
        if m == "cnn":
            v = [self.pe["cnnlstm2"][mode][str(f)][tag].get(key) for f in folds if str(f) in self.pe["cnnlstm2"][mode]]
        elif m == "pilot":
            v = [self.pilot[f][self.pilot_ckpt][mode][f"osf_{tag}"].get(key) for f in folds if self.pilot.get(f)]
        elif m == "final":
            v = [self.final[self.final_ckpt][mode][f"osf_{tag}"].get(key)]
        else:
            raise KeyError(m)
        v = [x for x in v if x is not None]
        return float(np.mean(v)) if v else None

    def osf_part(self, m, key, mode="none", tag="always", folds=PILOT_FOLDS):
        """Per-participant values {participant: value} (averaged over fold models where several exist)."""
        if m in ("raw", "vme_gmetv", "eog_reg"):
            src = self.base["osf"][m] if m != "raw" else self.pe["raw"]["base"]
            pp = src.get("per_participant", {})
            return dict(zip(pp.get("participants", []), pp.get(key, []))) if key in pp else {}
        blocks = ([self.pe["cnnlstm2"][mode][str(f)][tag] for f in folds] if m == "cnn" else
                  [self.pilot[f][self.pilot_ckpt][mode][f"osf_{tag}"] for f in folds] if m == "pilot" else
                  [self.final[self.final_ckpt][mode][f"osf_{tag}"]])
        acc = {}
        for b in blocks:
            pp = b["per_participant"]
            for p, x in zip(pp["participants"], pp.get(key, [])):
                acc.setdefault(p, []).append(x)
        return {p: float(np.mean(v)) for p, v in acc.items()}

    # ---------------------------------------------------------------------------------------- clean input
    def clean_input(self, m, mode="none", tag="always", folds=ALL_FOLDS):
        if not self.has(m):
            return None, None
        if m == "raw":
            return 0.0, 0.0
        if m in self.ext:
            ci = self.ext[m].get("clean_input") or {}
            return ci.get("mean"), ci.get("max")
        if m in ("vme_gmetv", "eog_reg"):
            return None, None
        if m == "cnn":
            b = [self.cnn[f]["modes"][mode][f"clean_input_{tag}"] for f in folds if f in self.cnn]
            if tuple(folds) == ALL_FOLDS and len(b) == 5:   # window-weighted, as for the held-out SF-GAN
                w = self._cv_windows()
                return float(np.dot(w, [x["mean"] for x in b]) / sum(w)), float(np.max([x["max"] for x in b]))
        elif m == "pilot":
            b = [self.pilot[f][self.pilot_ckpt][mode][f"clean_input_{tag}"] for f in folds]
        elif m == "cv":              # window-weighted over the five held-out folds, as cv5_summary.py does
            b = [g["modes_snrbest"][mode][f"clean_input_{tag}"] for g in self.cvg.values()]
            w = self._cv_windows()
            return float(np.dot(w, [x["mean"] for x in b]) / sum(w)), float(np.max([x["max"] for x in b]))
        else:
            b = [self.final[self.final_ckpt][mode][f"clean_input_{tag}"]]
        return float(np.mean([x["mean"] for x in b])), float(np.max([x["max"] for x in b]))

    def _cv_windows(self):
        return [w for w in self.wh["windows_per_fold"]] if self.wh and "windows_per_fold" in self.wh else [1] * len(self.cvg)

    def ms(self, m):
        """CPU run time per window (ms) for an external baseline, else None."""
        return self.ext.get(m, {}).get("runtime_ms_per_window")

    def gates(self, mode="none"):
        return self.final[self.final_ckpt][mode]["mean_gate_osf"]

    # ------------------------------------------------------------------------------------------- history
    def history(self):
        """Concatenated per-epoch validation history over the training stages -> (list of dict, stage starts)."""
        out, starts, e0 = [], [], 0
        for name, g in self.stages:
            starts.append((e0, name, g.get("best_epoch"), g.get("best_epoch_snr")))
            for h in g["history"]:
                out.append(dict(h, ep=e0 + h["ep"]))
            e0 += len(g["history"])
        return out, starts

    @property
    def final_epochs(self):
        return sum(len(g["history"]) for _, g in self.stages)


def cv_wholehead(W):
    """Five held-out whole-head fold files -> one dict in the wholehead.json shape (window-weighted means).
    Extra rows named with 'kval' use, in each fold, the ASR cutoff chosen on that fold's validation recordings."""
    n = np.array([w["windows"] for w in W], float)
    avg = lambda xs: float(np.dot(n, xs) / n.sum())  # noqa: E731
    regs = list(W[0]["rows"]["raw"])
    rows = {r: {g: {k: avg([w["rows"][r][g][k] for w in W]) for k in ("snr", "rrmse", "cc")} for g in regs}
            for r in W[0]["rows"]}
    for t in ("ASR k={} whole head (all 19 ch)", "raw front + ASR k={} back", "SF-GAN [none] + ASR k={} back",
              "SF-GAN [est] + ASR k={} back", "SF-GAN [real] + ASR k={} back"):
        rows[t.format("val")] = {g: {k: avg([w["rows"][t.format(f"{w['k_val']:g}")][g][k] for w in W])
                                     for k in ("snr", "rrmse", "cc")} for g in regs}
    fold = {r: [w["rows"][r]["whole"]["snr"] for w in W] for r in W[0]["rows"]}
    fold.update({t.format("val"): [w["rows"][t.format(f"{w['k_val']:g}")]["whole"]["snr"] for w in W]
                 for t in ("SF-GAN [none] + ASR k={} back", "SF-GAN [est] + ASR k={} back")})
    ci = {k: avg([w["clean_input_change"][k] for w in W]) for k in W[0]["clean_input_change"]}
    for part in ("front", "back"):
        ci[f"ASR kval {part}"] = avg([w["clean_input_change"][f"ASR k={w['k_val']:g} {part}"] for w in W])
    sec = {k: float(np.mean([w["seconds"][k] for w in W])) for k in W[0]["seconds"]}
    return dict(rows=rows, fold_whole=fold, clean_input_change=ci, seconds=sec, k_per_fold=[w["k_val"] for w in W],
                windows_per_fold=[w["windows"] for w in W], recordings=sum(len(w["recordings"]) for w in W))


def wilcoxon_p(a, b):
    from scipy.stats import wilcoxon
    k = sorted(set(a) & set(b))
    if len(k) < 5:
        return None
    x = np.array([a[i] for i in k]); y = np.array([b[i] for i in k])
    if np.allclose(x, y):
        return None
    return float(wilcoxon(x, y).pvalue)
