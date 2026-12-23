"""Stage 2: ASR on native OSF (Kobler et al.) with proper same-session clean calibration.

Per session: calibrate ASR on block-1 REST trials (~18 x 8 s, EEG only) and apply it to
every block-2 trial independently (a fresh copy of the fitted state per trial, because
trials are not contiguous). EOG is used only to SCORE the output.

Backends: mne-denoise 0.0.3 (project's pinned backend) and meegkit 0.2 (independent
implementation, to check the instability seen at low cutoffs).
Configurations: ASR on all channels; regional ASR on non-frontal channels only
(frontal left for the VMD-GAN branch).

Scores:
  attenuation, eye trials (labels 2/3/4): |corr(EEG, HEOG)| on horizontal trials,
      |corr(EEG, VEOG)| on vertical and blink trials, frontal and non-frontal means;
      0.5-4 Hz power change on eye trials
  preservation, block-2 rest trials: relative waveform change; |band-power change| dB
  stability: a session is flagged unstable if any trial's output RMS exceeds 3x its input,
      rest waveform change > 1, or any output is non-finite; unstable sessions are counted and reported, never dropped silently
Reference: classic EOG regression fitted on block 1 (needs EOG; a ceiling, not a competitor).

  python osf_asr_eval.py --osf DIR/Dataset1_OSF --out OUT.json [--limit N]
"""

import argparse
import copy
import glob
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.signal import welch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE.parents[1] / "src"))
from eog_clean.data import calibration_split, osf_trials  # noqa: E402

warnings.filterwarnings("ignore")
CUTOFFS = [5, 10, 20, 30]
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
FRONTAL = {"FPZ", "AF3", "AF4", "AF7", "AF8", "FZ", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8"}


def corr_rows(x, e):
    x = x - x.mean(-1, keepdims=True)
    e = e - e.mean()
    return (x @ e) / (np.linalg.norm(x, axis=-1) * np.linalg.norm(e) + 1e-12)


def bandpower(x):
    f, p = welch(x, 200, nperseg=400, axis=-1)
    return {b: p[:, (f >= lo) & (f < hi)].mean(-1) for b, (lo, hi) in BANDS.items()}


def score(scoring, outputs, frontal, nonfrontal):
    att = {"horizontal": [], "vertical": [], "blink": []}
    pres, low = [], []
    finite = all(np.isfinite(y).all() for y in outputs)
    # an artifact remover must not amplify: flag any trial whose output RMS exceeds 3x its input
    amplification = max(float(np.linalg.norm(np.nan_to_num(y)) / np.linalg.norm(t["eeg"]))
                        for t, y in zip(scoring, outputs))
    for trial, y in zip(scoring, outputs):
        x, cond = trial["eeg"], trial["condition"]
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        if cond == 1:
            bx, by = bandpower(x), bandpower(y)
            pres.append(dict(
                waveform_change=float(np.linalg.norm(y - x) / np.linalg.norm(x)),
                **{b: float(np.mean(np.abs(10 * np.log10((by[b] + 1e-20) / bx[b])))) for b in BANDS}))
            continue
        ref = trial["eyes"][0] if cond == 2 else trial["eyes"][1]
        c = np.abs(corr_rows(y, ref))
        att[{2: "horizontal", 3: "vertical", 4: "blink"}[cond]].append(
            dict(frontal=float(c[frontal].mean()), nonfrontal=float(c[nonfrontal].mean())))
        low.append(float(10 * np.log10((bandpower(y)["delta"].mean() + 1e-20) / bandpower(x)["delta"].mean())))
    out = {k: {r: float(np.mean([v[r] for v in vals])) for r in ("frontal", "nonfrontal")}
           for k, vals in att.items() if vals}
    out["eye_delta_power_change_db"] = float(np.mean(low))
    out["rest"] = {k: float(np.mean([p[k] for p in pres])) for k in pres[0]} if pres else {}
    out["max_trial_amplification"] = amplification
    out["unstable"] = bool((not finite) or amplification > 3 or out["rest"].get("waveform_change", 0) > 1)
    return out


def fit_asr(backend, ref, cutoff):
    if backend == "mne_denoise":
        from mne_denoise.asr import ASR
        model = ASR(sfreq=200, cutoff=float(cutoff), window_length=0.5, method="standard",
                    calibration="manual", regularization=1e-6, random_state=42, n_jobs=1, verbose=False)
    else:
        from meegkit.asr import ASR
        model = ASR(sfreq=200, cutoff=float(cutoff), win_len=0.5, method="euclid")
    model.fit(ref.copy())
    return model


def asr_outputs(backend, calibration, scoring, cutoff, rows=None):
    """rows=None: all channels; otherwise ASR runs on these rows only, others pass through."""
    ref = np.concatenate([t["eeg"] for t in calibration if t["condition"] == 1], -1).astype(float)
    sel = slice(None) if rows is None else rows
    model = fit_asr(backend, ref[sel], cutoff)
    outs = []
    for t in scoring:
        y = t["eeg"].astype(float).copy()
        y[sel] = copy.deepcopy(model).transform(y[sel].copy())
        outs.append(y)
    return outs, ref.shape[-1] / 200


def regression_outputs(calibration, scoring):
    x = np.concatenate([t["eeg"] for t in calibration], -1).astype(float)
    e = np.concatenate([t["eyes"] for t in calibration], -1).astype(float)
    B = np.linalg.solve(e @ e.T, e @ x.T).T
    return [t["eeg"] - B @ t["eyes"] for t in scoring]


def summarise(results):
    summary = {}
    for m in results[0]["methods"]:
        ok = [r["methods"][m] for r in results if "failed" not in r["methods"][m]]
        stable = [o for o in ok if not o["unstable"]]
        if not stable:
            summary[m] = dict(n=len(ok), unstable=len(ok))
            continue
        med = lambda f: float(np.median([f(o) for o in stable]))  # noqa: E731
        summary[m] = dict(
            n=len(ok), unstable=len(ok) - len(stable), failed=len(results) - len(ok),
            horizontal_frontal=med(lambda o: o["horizontal"]["frontal"]),
            horizontal_nonfrontal=med(lambda o: o["horizontal"]["nonfrontal"]),
            vertical_frontal=med(lambda o: o["vertical"]["frontal"]),
            blink_frontal=med(lambda o: o["blink"]["frontal"]),
            eye_delta_power_change_db=med(lambda o: o["eye_delta_power_change_db"]),
            rest_waveform_change=med(lambda o: o["rest"]["waveform_change"]),
            rest_alpha_change_db=med(lambda o: o["rest"]["alpha"]),
            rest_delta_change_db=med(lambda o: o["rest"]["delta"]),
        )
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--osf", required=True, help="Dataset1_OSF directory")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--backends", default="mne_denoise,meegkit")
    a = p.parse_args()
    paths = sorted(glob.glob(str(Path(a.osf) / "study0*/*_prep.set")))[: a.limit]
    results, unreadable = [], []
    for path in paths:
        t0 = time.time()
        try:
            trials, meta = osf_trials(Path(path))
            calibration, scoring, policy = calibration_split(trials)
        except (FileNotFoundError, ValueError) as error:
            unreadable.append(dict(session=Path(path).stem, error=repr(error)))
            print("UNREADABLE", Path(path).stem, error, flush=True)
            continue
        names = [n.upper() for n in meta["channel_names"]]
        frontal = [i for i, n in enumerate(names) if n in FRONTAL]
        nonfrontal = [i for i, n in enumerate(names) if n not in FRONTAL]
        rec = dict(session=meta["record"], policy=policy, methods={})
        rec["methods"]["raw"] = score(scoring, [t["eeg"] for t in scoring], frontal, nonfrontal)
        rec["methods"]["eog_regression_reference"] = score(
            scoring, regression_outputs(calibration, scoring), frontal, nonfrontal)
        for backend in a.backends.split(","):
            for c in CUTOFFS:
                for label, rows in (("all", None), ("nonfrontal", nonfrontal)):
                    key = f"asr_{backend}_{label}_{c}"
                    try:
                        ys, secs = asr_outputs(backend, calibration, scoring, c, rows)
                        rec["methods"][key] = score(scoring, ys, frontal, nonfrontal)
                        rec["calibration_seconds"] = secs
                    except Exception as error:  # failures stay visible
                        rec["methods"][key] = {"failed": repr(error)[:300]}
        results.append(rec)
        print(meta["record"], f"{time.time() - t0:.0f}s", flush=True)
        Path(a.out).write_text(json.dumps(dict(sessions=results, unreadable=unreadable), indent=1))
    summary = summarise(results)
    Path(a.out).write_text(json.dumps(dict(summary=summary, unreadable=unreadable, sessions=results), indent=1))
    for m, v in summary.items():
        print(m, json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items()}))


if __name__ == "__main__":
    main()
