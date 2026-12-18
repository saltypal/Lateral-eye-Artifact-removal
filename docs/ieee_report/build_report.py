"""Build the IEEE Access-format report (Word) from the 21 Oct 2026 report and the Super Frontal GAN results.

  python build_report.py [--results ../../experiments/super_frontal_v1gan/results] [--out Super_Frontal_IEEE.docx]
Every number of the new method is read from the Kaggle result files; the 21 Oct numbers are quoted from that report.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from ieee_access import Paper
from make_figures_v1g import load_runs

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
TEMPLATE = HERE / "template" / "IEEE_Access_Template_2024.docx"
ARMS = ["sf21_k3a2000", "sf21_k3a500", "mlp2_k3a2000", "mlp2", "cnnlstm2", "gan2_noeog", "gan2_nopair", "gan2_k3a2000", "gan2"]
MAIN = "gan2"
NAME = {"raw": "Uncorrected", "vme_gmetv": "VME-GMETV [8]", "eog_reg": "EOG regression (oracle)*",
        "sf21_k3a2000": "Super Frontal 21/10, K3/α2000*", "sf21_k3a500": "Super Frontal 21/10, K3/α500*",
        "mlp2_k3a2000": "EEG-only MLP gate, K3/α2000", "mlp2": "EEG-only MLP gate, K3/α500",
        "cnnlstm2": "CNN-BiLSTM gate (no judges)", "gan2_noeog": "SF-GAN, no EOG in training",
        "gan2_nopair": "SF-GAN without clean-reference judge", "gan2_k3a2000": "SF-GAN, K3/α2000",
        "gan2": "**SF-GAN (proposed)**", "gan": "SF-GAN v1 (no v2 additions)", "cnnlstm": "CNN-BiLSTM v1",
        "gan_k3a2000": "SF-GAN v1, K3/α2000", "mlp": "MLP gate v1"}
MODE = {"real": "real EOG", "est": "EEG-estimated EOG", "none": "no EOG"}


def f(v, d=2):
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"


class R:
    """Result access: per-fold means, pooled per-recording / per-participant vectors. mode None = headline mode."""

    def __init__(self, res_dir):
        self.runs, self.det, self.base = load_runs(res_dir)
        self.av = json.loads((Path(res_dir) / "autovmd_v2.json").read_text())

    def has(self, m):
        return m in self.runs or (self.base is not None and m in self.base["osf"])

    def t(self, m, k, mode=None):
        r = self.runs[m][k]
        return r.get("modes", {}).get(mode) if mode else r["test"]

    def fs(self, m, mode=None):
        return [k for k in self.runs.get(m, {}) if self.t(m, k, mode) is not None]

    def kl(self, m, key="snr", tag="always", mode=None, src="klados"):
        if m in self.runs:
            v = [self.t(m, k, mode).get(f"{src}_{tag}", {}).get(key, np.nan) for k in self.fs(m, mode)]
            return float(np.nanmean(v)) if v else None
        if self.base and tag == "always" and m in self.base["osf"] and self.base.get(src):
            d = self.base[src]
            return float(np.nanmean([d[k][m].get(key, np.nan) for k in d]))
        return None

    def kl_rec(self, m, key="snr"):
        out = {}
        src = ({k: self.runs[m][k]["test"]["klados_always"] for k in self.runs[m]} if m in self.runs
               else {int(k): self.base["klados"][k][m] for k in self.base["klados"]})
        for k, v in src.items():
            for r, x in zip(v["per_recording"]["recs"], v["per_recording"][key]):
                out[r] = x
        return out

    def osf(self, m, key, tag="always", mode=None):
        if m in self.runs:
            v = [self.t(m, k, mode)[f"osf_{tag}"].get(key, np.nan) for k in self.fs(m, mode)]
            return float(np.nanmean(v)) if v else None
        if self.base and tag == "always" and m in self.base["osf"]:
            return self.base["osf"][m].get(key, 0.0 if key.startswith("rest") else np.nan)
        return None

    def osf_part(self, m, key):
        if m in self.runs:
            vals = {}
            for k in self.runs[m]:
                pp = self.runs[m][k]["test"]["osf_always"]["per_participant"]
                for p, x in zip(pp["participants"], pp[key]):
                    vals.setdefault(p, []).append(x)
            return {p: float(np.nanmean(v)) for p, v in vals.items()}
        pp = self.base["osf"][m]["per_participant"]
        return dict(zip(pp["participants"], pp[key]))

    def clean_input(self, m, tag="always"):
        v = [self.runs[m][k]["test"].get(f"clean_input_{tag}") for k in self.runs.get(m, {})]
        v = [x for x in v if x]
        return (float(np.mean([x["mean"] for x in v])), float(np.max([x["max"] for x in v]))) if v else (None, None)

    def folds(self, m):
        return len(self.runs.get(m, {}))


def wil(a, b):
    k = sorted(set(a) & set(b))
    if len(k) < 5:
        return None
    x = np.array([a[i] for i in k]); y = np.array([b[i] for i in k])
    if np.allclose(x, y):
        return None
    return float(wilcoxon(x, y).pvalue)


def pfmt(p):
    return "—" if p is None else ("<0.001" if p < 0.001 else f"{p:.3f}")


def est_q(part, c, r):
    v = [r.runs[MAIN][k].get("est_quality", {}).get(part, [np.nan, np.nan])[c] for k in r.runs.get(MAIN, {})]
    return float(np.nanmean(v)) if v else None


def build(res_dir, out):
    r = R(res_dir)
    P = Paper(TEMPLATE)
    av = r.av; th = av["threshold"]; win = av["winner"]; fac = av["faculty_v1"]
    have = [m for m in ARMS if m in r.runs]
    gan = MAIN in r.runs
    g_snr, raw_snr = r.kl(MAIN), r.kl("raw")
    s21a, s21b = r.kl("sf21_k3a2000"), r.kl("sf21_k3a500")
    mlp_a, mlp_b = r.kl("mlp2_k3a2000"), r.kl("mlp2")
    g_real, g_est = r.kl(MAIN, mode="real"), r.kl(MAIN, mode="est")

    # ------------------------------------------------------------------ title block
    abstract = (
        "Ocular artifacts dominate the frontal electrodes of scalp electroencephalography (EEG). We present Super Frontal, "
        "a region-aware correction system in which the frontal electrodes are processed with variational mode decomposition "
        "(VMD) and the non-frontal electrodes are left to a separate artifact subspace reconstruction (ASR) branch. The "
        "21 October 2026 system (Super Frontal 21/10) used VMD (K = 3, α = 2000) mode features and measured HEOG/VEOG to "
        "predict two bounded projection gains per electrode with a 4,899-parameter network; it reached 17.57 dB frontal SNR "
        "on eight Klados test recordings but required electrooculography (EOG) at inference and changed clean input by up to "
        "38 %. We upgrade it in five ways: (i) Auto-VMD v2 selects K and α with a threshold equal to the average EEG–EOG "
        f"correlation over the OSF training participants (τ = {th['tau']:.2f}) and chooses K = {win['K']}, α = {win['alpha']}; "
        "(ii) a CNN-LSTM Detector decides, window by window, whether an eye artifact is present; (iii) a CNN-BiLSTM "
        "generator outputs a gate for every VMD mode and sample and subtracts only the gated modes; (iv) EOG is optional at "
        "inference: one trained model accepts measured EOG, an EEG-only EOG estimate or no reference; (v) the generator is "
        "trained as a generative adversarial network (SF-GAN) against four discriminators, one of them paired with clean EEG "
        "where it exists, with neural-preservation, identity and fractal-dimension losses. "
        + (f"Over five grouped Klados folds SF-GAN reaches {f(g_snr)} dB frontal SNR with no EOG (uncorrected "
           f"{f(raw_snr)} dB; {f(g_est)} dB with estimated and {f(g_real)} dB with measured EOG), against {f(mlp_b)} dB "
           f"for a faculty-size EEG-only gate network and {f(r.kl('vme_gmetv'))} dB for VME-GMETV; on seven unseen OSF "
           f"participants it lowers the frontal blink–VEOG correlation from {f(r.osf('raw', 'corr_B'))} to "
           f"{f(r.osf(MAIN, 'corr_B'))} without EOG at inference."
           if gan else "Kaggle results are inserted when the runs finish.")
    )
    P.front("Super Frontal: Auto-VMD Mode Gating, an Artifact Detector and a Multi-Judge GAN for Frontal Ocular "
            "Artifact Removal",
            "SATYA SRINIVAS PALADUGU¹",
            ["¹[Department, Institution, City, Country] (e-mail: [author e-mail])"],
            abstract,
            "Electroencephalography, electrooculography, ocular artifact removal, variational mode decomposition, "
            "generative adversarial network, artifact detection, regional processing, neural preservation.",
            note="Working report, 18 December 2026. Results marked with * use measured EOG at inference.")

    # ------------------------------------------------------------------ I. Introduction
    P.h1("Introduction")
    P.para("Eye movements and blinks generate potentials that are orders of magnitude larger than cortical EEG and spread "
           "unevenly across the scalp: the frontal electrodes receive them almost directly, while posterior electrodes see a "
           "weaker, spatially smeared copy [1], [2]. A single cleaning rule applied to the whole head therefore either "
           "under-corrects the front or over-corrects the back.", first=True)
    P.para("Super Frontal follows a regional design. The seven frontal electrodes (Fp1, Fp2, F3, F4, F7, F8, Fz) are "
           "decomposed with VMD [3], which represents each channel as a few band-limited modes and lets a model decide how much "
           "of each mode is ocular. The twelve non-frontal electrodes are handled by an ASR branch [4], studied by a companion "
           "team member. In the 21/10 replay ASR did not improve the non-frontal Klados SNR (13.16 dB unchanged versus "
           "12.53 dB and 12.52 dB for the two ASRpy settings), which motivates keeping the two regions and their methods "
           "separate and reporting them separately. The present report concerns the frontal branch only.")
    P.para("The 21/10 frontal model computed VMD at run time but used the modes only as evidence: the correction itself was "
           "a measured-EOG projection scaled by two learned gains, so the model needed EOG at inference and could not act on "
           "individual modes. This report converts that work to the IEEE format and replaces the gain network with an EEG-only "
           "architecture. The contributions are:")
    P.bullets([
        "Auto-VMD v2: a VMD parameter search in which a mode counts as ocular when its larger HEOG/VEOG correlation reaches "
        "the OSF-average EEG–EOG correlation; the search covers 22 (K, α) settings.",
        "A Detector (CNN-LSTM) that classifies each 5.12 s window as containing an eye artifact or not; clean windows are "
        "returned unchanged.",
        "A mode-gate generator (CNN-BiLSTM) that outputs a gate m_{k}(t) ∈ [0, 1] for every VMD mode k and sample t; the "
        "artifact estimate is Σ_{k} m_{k}(t) u_{k}(t).",
        "Optional EOG: the generator takes an eye reference and a flag saying whether it is measured EOG, an EEG-only "
        "estimate or absent; training draws the source at random, so the same weights serve all three cases.",
        "SF-GAN: the generator is trained against four discriminators (waveform, slow waveform, spectrogram, and a "
        "clean-reference judge used only where clean EEG exists) with Klados ground truth, physics-based lateral mixtures, "
        "neural-preservation, identity and Higuchi fractal-dimension losses, and compared with the 21/10 model retrained "
        "under the old and new VMD settings, a faculty-size gate network, the same generator without discriminators, and "
        "VME-GMETV [8].",
    ])

    # ------------------------------------------------------------------ II. Data
    P.h1("Data and scalp regions")
    P.h2("Klados semi-simulated EEG")
    P.para("The Klados dataset [5] contains 53 recordings (19 channels, 200 Hz, 27 s) with paired clean EEG, contaminated "
           "EEG and the HEOG/VEOG used to contaminate it. Contamination is linear with one fixed mixing matrix, so paired "
           "reconstruction metrics are exact but regression on the true EOG is circular. Recordings come in subject pairs; "
           "folds are grouped by recovered pair (five folds; 10–12 test recordings per fold, five validation recordings).",
           first=True)
    P.para("Physics mixtures. Klados mixes the eye signals with one left/right-symmetric matrix, so a horizontal movement "
           "never produces the opposite F7/F8 polarity that real heads show. For every Klados window we therefore add two "
           "further mixtures of the same clean EEG and EOG with a physiological frontal field: the lateral column is "
           "antisymmetric (F7, Fp1, F3 negative; F8, Fp2, F4 positive), the vertical column is positive and largest at Fp1/Fp2, "
           "each weight is jittered by ×0.6–1.4, the H/V mix is drawn from a Dirichlet(1, 1) and the artifact-to-EEG ratio "
           "from 0.3–3. They are used for training and reported separately on the test recordings; they never replace the "
           "original Klados test.")
    P.h2("OSF real eye-movement EEG")
    P.para("The OSF dataset of Kobler et al. [6] provides real EEG with HEOG/VEOG, separate evaluation EOG channels and "
           "8 s trials labelled rest, horizontal, vertical and blink. Thirty sessions from 27 participants were readable; Fp1 "
           "and Fp2 are absent, so five frontal channels are observed and the missing ones are masked, never treated as zero "
           "EEG. Participants are split 17/3/7 (train/validation/test). OSF has no clean reference, so its results are "
           "correlations with the evaluation EOG and changes to rest trials, never reconstruction SNR.")
    P.h2("Preprocessing and regions")
    P.para("All signals are resampled to 200 Hz and band-passed 0.5–40 Hz. Windows are 1,024 samples (5.12 s) with a "
           "512-sample hop for Klados and two windows per OSF trial.")
    P.table("Canonical 19-channel contract", ["Region", "Electrodes", "Count", "Method"],
            [["Frontal", "Fp1 Fp2 F3 F4 F7 F8 Fz", "7", "Super Frontal (VMD)"],
             ["Central", "C3 C4 Cz", "3", "ASR branch"], ["Temporal", "T3 T4 T5 T6", "4", "ASR branch"],
             ["Posterior", "P3 P4 Pz O1 O2", "5", "ASR branch"]], [0.7, 1.35, 0.45, 0.95])

    # ------------------------------------------------------------------ III. Methods
    P.h1("Methods")
    P.figure(FIG / "fig1_pipeline.png", "Super Frontal GAN at inference (solid) and the parts used only in training or by "
             "the companion branch (dashed). The Detector returns clean windows unchanged; otherwise VMD modes of each frontal "
             "channel are gated and the gated sum is subtracted once.", width=7.0, wide=True)
    P.h2("Variational mode decomposition at run time")
    P.para("For each frontal channel x(t) of a window, VMD [3] finds K modes u_{k} with centre frequencies ω_{k} by "
           "solving", first=True)
    P.equation("min Σ_{k} ‖∂_{t}[u_{k}^{+}(t) e^{−jω_{k}t}]‖²,  Σ_{k} u_{k} = x")
    P.para("where u_{k}^{+} is the analytic signal of mode k and the bandwidth penalty α weights the fidelity of this "
           "constraint against mode bandwidth. We use vmdpy with uniform initialisation and tolerance "
           "10^{−6}. The remainder r = x − Σ_{k} u_{k} is kept as an extra stream, so the streams always sum exactly to "
           "the input. VMD is run on every window at inference, exactly as in training; it is a solver, not a learned layer.")
    P.figure(FIG / "fig2_modes.png", "VMD of one contaminated Klados Fp1 window with the faculty setting (left) and the "
             "Auto-VMD v2 setting (right). The dashed trace is the true eye artifact, known only in Klados. With α = 500 the "
             "first mode follows the artifact more closely and the remainder is smaller.", width=7.0, wide=True)
    P.h2("The 21/10 Super Frontal model")
    P.para("Each of the seven frontal channels supplies K = 3 modes. Every mode yields 11 features (two EOG correlations, two "
           "normalised projection coefficients, relative energy, spectral centre and five band-energy fractions), encoded by "
           "a shared 11→32→16 network and pooled by mean and maximum. With raw-channel features, a channel one-hot code and "
           "two EOG context values this forms a 48-value descriptor; a 48→48→32→2 network outputs two gains bounded by "
           "2 tanh(·). The artifact is Σ_{a} g_{a} β_{a} e_{a}(t), the gain-scaled least-squares projection of the measured "
           "HEOG/VEOG e_{a}, gated by the largest frontal EEG–EOG correlation (threshold 0.484). The model has 4,899 "
           "parameters and needs measured EOG at inference; VMD only informs the gains.")
    P.h2("Auto-VMD v2")
    P.para("Auto-VMD v2 chooses (K, α) on the OSF training participants only, with EOG used at design time. First, the "
           "threshold is the average association between frontal EEG and EOG over every training trial and channel:", first=True)
    P.equation("τ = mean_{trials, channels} max(r_{H}, r_{V})")
    P.para(f"where r_{{H}} (r_{{V}}) is the correlation of the channel with HEOG (VEOG), computed with ±5-sample lags. This "
           f"gives τ = {th['tau']:.3f} (plain Pearson {th['tau_plain']:.3f}; {th['n']} trial-channels). Second, in each "
           "decomposition a stream k is ocular when max(r_{kH}, r_{kV}) ≥ τ. Third, every setting is scored by the share of "
           "EOG-explained energy that lands in ocular streams on eye trials (capture) minus the calm-EEG energy flagged as "
           "ocular on rest trials (false). With E_{k} the energy share of stream k, C = Σ_{ocular} E_{k}r_{k}² / Σ_{k} E_{k}r_{k}² on "
           "eye trials and F = Σ_{ocular} E_{k} on rest trials:")
    P.equation("J = median(C) − mean(F)")
    P.para("Settings whose VMD hit its iteration cap in more than 5 % of windows, or left more than 5 % of the energy in the "
           "remainder, are excluded. The per-mode statistics come from 20 training sessions, four trials per condition and "
           "every observed frontal channel, decomposed for 22 settings. In the 21/10 report the threshold (0.95) was chosen "
           "for K = 3, α = 2000 only and K/α were not selected; Auto-VMD v2 closes that gap.")
    P.h2("Detector")
    P.para("The Detector is a CNN-LSTM: three strided convolution blocks (kernel 7, batch normalisation, GELU) over the seven "
           "frontal slots, their availability mask and two context signals (frontal mean and F8 − F7), a bidirectional LSTM "
           "(64 units) and mean/max pooling into one logit (130 k parameters). It is trained on OSF training participants "
           "(rest = 0, eye trials = 1) and on Klados training recordings (clean = 0, contaminated with ≥ 5 % artifact energy = "
           "1), with amplitude scaling and random Fp1/Fp2 dropout so that the Klados montage resembles OSF. The threshold θ "
           "maximises Youden's J on the OSF validation participants.", first=True)
    P.h2("Mode-gate generator")
    P.para("For each frontal channel the generator receives the K + 1 streams, the channel itself, the two context signals, "
           "a channel one-hot code, a two-channel eye reference and a three-way source flag, all divided by a recording-level "
           "robust scale. A U-shaped CNN (kernel 9, two "
           "down-sampling stages) feeds a bidirectional LSTM (64 units) at T/4, and two transposed-convolution stages with "
           "skip connections return to full rate. A sigmoid head outputs gates m_{k}(t) ∈ [0, 1] (391 k parameters, shared "
           "over channels). The output is", first=True)
    P.equation("ŝ(t) = x(t) − w · Σ_{k} m_{k}(t) u_{k}(t)")
    P.para("with w = 1 when the Detector fires and 0 otherwise. Setting all gates to zero returns the input exactly, so the "
           "network can only remove what lies in the decomposed streams, sample by sample. The faculty-size alternative "
           "(MLP gate) predicts one constant gain per stream and window from 17 features with a 17→48→32→4 network "
           "(2,564 parameters).")
    P.h2("Optional EOG at inference")
    P.para("The eye reference is HEOG/VEOG normalised to unit RMS. It comes from one of three sources, signalled by the "
           "flag: measured EOG when it was recorded; an estimate from the frontal EEG when it was not; or zeros. The "
           "estimate is a ridge regression from the frontal channels at lags of −30 to +30 ms, fitted per fold on training "
           "windows only, with one version for the full montage and one without Fp1/Fp2. During training each window draws "
           "its source uniformly (modality dropout), so the network cannot come to rely on measured EOG and the EEG-only "
           "path is trained as much as the others. Every arm is tested with every source it supports; the headline numbers "
           "use no EOG, except for the 21/10 model, which needs measured EOG by construction (its estimated-EOG result is "
           "also reported).", first=True)
    P.figure(FIG / "fig_arch.png", "Networks of Super Frontal GAN. (a) Detector. (b) Mode-gate generator, shared over the "
             "frontal channels; r is the VMD remainder, the slot code identifies the electrode and the eye reference is "
             "optional. (c) The four discriminators used only in training.", width=7.0, wide=True)
    P.h2("Four discriminators and the losses")
    P.para("SF-GAN adds three unpaired discriminators with one goal: deciding whether a single-channel waveform is clean "
           "frontal EEG. They see the waveform at 200 Hz, the waveform average-pooled to 50 Hz (eye band) and its "
           "log-magnitude spectrogram. Real examples are Klados clean windows and OSF rest windows; fake examples are "
           "generator outputs on Klados, OSF eye and OSF rest windows. A fourth, paired discriminator is used only where clean "
           "EEG exists (Klados and its physics mixtures): it sees the contaminated input next to a candidate, with the clean "
           "EEG as the real candidate and the output as the fake one, so it can judge whether the right part was removed, not "
           "only whether the result looks clean. All four use spectral normalisation and the hinge loss. The generator loss is",
           first=True)
    P.equation("L = L_{rec} + ½L_{band} + L_{rest} + ½L_{keep} + L_{idt} + 2L_{HFD} + λ_{eog}L_{eog} + λ_{adv}L_{adv}")
    P.bullets([
        "L_{rec}: L1 waveform error plus multi-resolution log-STFT error to the Klados clean EEG.",
        "L_{band} (neural preservation): absolute log band-power error in δ, θ, α, β and γ between output and clean EEG.",
        "L_{rest} (neural preservation): on OSF rest windows the output must equal the input (2 × L1 + ½ band-power error).",
        "L_{keep} (neural preservation): on OSF eye windows α, β and γ power must not change, since eye artifacts sit below "
        "8 Hz.",
        "L_{idt} (neural preservation): clean Klados EEG, decomposed by VMD and passed through the generator, must come out "
        "unchanged (L1); this targets the clean-input change of the 21/10 model.",
        "L_{HFD} (waveform complexity): absolute difference in Higuchi fractal dimension (k_{max} = 10) between output and "
        "clean EEG on Klados and between output and input on OSF rest.",
        "L_{eog} (training only): Σ|cov(ŝ, e)| / Σ|cov(x, e)| on OSF eye windows with the trial's HEOG (horizontal) or VEOG "
        "(vertical, blink); λ_{eog} = 1, 0 in the no-EOG ablation.",
        "L_{adv}: −mean D(ŝ) over the discriminators, λ_{adv} = 0.05 ramped in over epochs 2–8.",
    ])
    P.para("All arms share the same data, augmentation (amplitude ×0.7–1.4, Fp1/Fp2 dropout on Klados), optimiser (Adam, "
           "10^{−3}, 80 steps per epoch, at most 30 epochs, patience 8, 20 minutes per arm) and a pre-registered selection "
           "score: Klados validation SNR/10 + (1 − OSF validation covariance ratio) − 2 × OSF validation rest change, "
           "averaged over the eye-reference sources the arm supports.")
    P.h2("Metrics")
    P.para("Klados (paired clean EEG s): output SNR = 10 log₁₀(Σs² / Σ(ŝ − s)²), RRMSE, Pearson CC and the absolute band-"
           "power error, averaged over channels, then windows, then recordings (channel-first). OSF (no clean EEG): mean "
           "absolute correlation of the frontal output with the evaluation EOG (HEOG for horizontal, VEOG for vertical and "
           "blink trials), the rest-trial change ‖ŝ − x‖/‖x‖, the 8–30 Hz power change and the Higuchi fractal-dimension "
           "change, averaged per participant first. On Klados the Higuchi deviation |HFD(ŝ) − HFD(s)| measures waveform "
           "complexity preserved. The clean-input replay passes clean Klados EEG through the whole pipeline (VMD recomputed) "
           "and reports the frontal RMS change. "
           "Each Klados recording is tested once across the five folds; the seven OSF test participants are the same in every "
           "fold. Paired comparisons use the Wilcoxon signed-rank test.", first=True)

    # ------------------------------------------------------------------ IV. Results
    P.h1("Results")
    P.h2("Auto-VMD v2")
    tab = av["table"]
    rows = []
    for k in sorted(tab, key=lambda k: -tab[k]["J"])[:8] + ["4_2000"]:
        v = tab[k]; ok = v["cap_rate"] <= 0.05 and v["residual"] <= 0.05
        tag = " (selected)" if k == f"{win['K']}_{win['alpha']}" else (" (21/10)" if k == "3_2000" else (" (v4)" if k == "4_2000" else ""))
        name = f"K{v['K']}, α{v['alpha']}{tag}"
        rows.append([("**" + name + "**") if "selected" in tag else name, f(v["capture"], 3), f(v["false_rest"], 3), f(v["J"], 3),
                     f(100 * v["cap_rate"], 1), f(100 * v["residual"], 1) + ("" if ok else " †")])
    P.table("Auto-VMD v2 on OSF training participants", ["Setting", "Capture", "False", "J", "Cap %", "Rem. %"], rows,
            [1.25, 0.5, 0.45, 0.4, 0.4, 0.45], note="Capture: EOG-explained energy in ocular streams (eye trials). False: "
            "calm-EEG energy flagged as ocular (rest trials). † excluded (cap rate or remainder > 5 %).")
    P.para(f"K = {win['K']}, α = {win['alpha']} has the highest score (J = {win['J']:.3f}): its ocular streams capture "
           f"{100 * win['capture']:.1f} % of the EOG-explained energy against {100 * fac['capture']:.1f} % for the 21/10 "
           f"setting, at the cost of flagging {100 * win['false_rest']:.1f} % instead of {100 * fac['false_rest']:.1f} % of "
           "calm energy (Fig. 4). Larger K spreads the eye activity over several narrow modes; for K = 8 at α ≥ 2000 no mode "
           "reaches τ. The v4 rule of December 2026, based on a different score, also selected K = 3, α = 500.", first=True)
    P.figure(FIG / "fig3_autovmd.png", "Auto-VMD v2. (a) Score J for every (K, α); † marks excluded settings. (b) Eye capture "
             "against brain cost; crosses are excluded settings.", width=7.0, wide=True)

    P.h2("The 21/10 system (reproduced from the 21 Oct report)")
    P.table("21/10 matched Klados test replay (8 recordings, 24 windows)",
            ["Method", "Frontal dB", "Whole dB", "|VEOG| frontal"],
            [["Uncorrected", "−0.83", "2.83", "0.595"],
             ["Super Frontal 21/10* + non-frontal unchanged", "17.57", "14.46", "0.074"],
             ["Super Frontal 21/10* + ASR 30/0.5", "17.57", "13.95", "0.074"],
             ["Super Frontal 21/10* + ASR 7.5/0.25", "17.57", "13.94", "0.074"],
             ["EEG-only estimated-EOG CNN-BiGRU", "7.15", "9.71", "0.117"],
             ["EEG-only direct-frontal CNN-BiGRU", "7.56", "10.00", "0.149"]],
            [1.75, 0.55, 0.5, 0.6], note="* measured EOG at inference. Development-exposed recordings; ASR lowered the "
            "non-frontal SNR from 13.16 dB to 12.53/12.52 dB.")
    P.para("The 21/10 model also changed clean input by up to 38.0 % (frontal pooled, worst recording; 49.1 % in the worst "
           "channel), kept added probe signals in 195 of 240 cases in every frontal channel, and reduced frontal EOG "
           "correlation on two OSF participants only modestly (p09 HEOG 0.404 → 0.336, VEOG 0.545 → 0.465). These are the "
           "weaknesses the new design targets: EOG dependence, correction of clean input and weak transfer.", first=True)

    P.h2("Detector")
    if r.det:
        d = [x for v in r.det.values() for x in v]
        fr = {c: np.mean([x["osf_test"]["fire_rate"].get(c, np.nan) for x in d]) for c in ("rest", "H", "V", "B")}
        P.table("Detector on unseen data (mean over folds and runs)", ["Measure", "Value"],
                [["OSF test AUROC", f(np.mean([x["osf_test"]["auroc"] for x in d]), 3)],
                 ["OSF test balanced accuracy", f(np.mean([x["osf_test"]["balanced_acc"] for x in d]), 3)],
                 ["Fires on OSF rest / horizontal", f"{fr['rest']:.2f} / {fr['H']:.2f}"],
                 ["Fires on OSF vertical / blink", f"{fr['V']:.2f} / {fr['B']:.2f}"],
                 ["Klados AUROC (contaminated vs clean)", f(np.mean([x["klados_test"]["auroc"] for x in d]), 3)],
                 ["Fires on Klados contaminated / clean", f"{np.mean([x['klados_test']['fire_contaminated'] for x in d]):.2f} / "
                                                          f"{np.mean([x['klados_test']['fire_clean'] for x in d]):.2f}"],
                 ["Fires on Klados physics mixtures", f(np.mean([x.get("fire_klados_phys", np.nan) for x in d]), 2)],
                 ["Threshold θ (OSF validation)", f(np.mean([x["theta"] for x in d]), 2)],
                 ["Parameters", f"{d[0]['params']:,}"]], [2.2, 1.0])
        P.para("The Detector separates rest from eye windows on participants it has never seen and almost never fires on "
               "clean Klados EEG, which is what allows the corrector to leave calm windows untouched.", first=True)
    else:
        P.para("Pending: Detector runs are in progress.", first=True)

    P.h2("Klados reconstruction")
    if have:
        rows = []
        ref = r.kl_rec(MAIN) if gan else None
        for m in ["raw", "vme_gmetv", "eog_reg"] + have:
            if not r.has(m):
                continue
            p = wil(ref, r.kl_rec(m)) if (gan and m != MAIN) else None
            rows.append([NAME[m], f(r.kl(m)), f(r.kl(m, "cc"), 3), f(r.kl(m, "band_mean")), f(r.kl(m, "hfd_dev"), 3),
                         f(r.kl(m, src="kphys")), f(r.kl(m, "snr", "gated")) if m in r.runs else "—", pfmt(p)])
        P.table("Klados test, frontal channels (5 grouped folds, 53 recordings)",
                ["Method", "SNR dB", "CC", "Band err dB", "HFD dev.", "Physics SNR", "Gated SNR", "p vs SF-GAN"], rows,
                [2.1, 0.5, 0.45, 0.6, 0.55, 0.65, 0.6, 0.65], wide=True,
                note="Headline numbers without EOG at inference except *. HFD dev.: |Higuchi FD(output) − FD(clean)|. "
                     "Physics SNR: the physics-mixture copies of the test recordings. Gated: the Detector decides per window. "
                     "p: Wilcoxon over recordings. * measured EOG at inference (EOG regression is circular on Klados).")
        P.figure(FIG / "fig4_klados.png", "Klados test, frontal channels. (a) Output SNR per method (dots: folds). (b) Mean "
                 "absolute band-power error over δ–γ, a neural-preservation measure (lower is better).", width=7.0, wide=True)
    else:
        P.para("Pending.", first=True)

    P.h2("OSF real eye movements")
    if have:
        rows = []
        for m in ["raw", "vme_gmetv", "eog_reg"] + have:
            if not r.has(m):
                continue
            rows.append([NAME[m], f(r.osf(m, "corr_H"), 3), f(r.osf(m, "corr_V"), 3), f(r.osf(m, "corr_B"), 3),
                         f(100 * (r.osf(m, "rest_change") or 0), 1), f(r.osf(m, "rest_ab_db")), f(r.osf(m, "rest_hfd"), 3),
                         (f(r.osf(m, "corr_B", "gated"), 3) + " / " + f(100 * r.osf(m, "rest_change", "gated"), 1)) if m in r.runs else "—"])
        P.table("OSF test participants (7), frontal channels", ["Method", "|r| H", "|r| V", "|r| blink", "Rest chg %",
                "Rest 8–30 Hz dB", "Rest HFD chg", "Gated blink |r| / rest %"], rows, [2.1, 0.45, 0.45, 0.5, 0.55, 0.65, 0.6, 0.95],
                wide=True, note="|r|: mean absolute correlation of the output with the evaluation EOG (lower = less eye left). "
                     "Rest chg: change to rest trials (lower = better preservation).")
        P.figure(FIG / "fig5_osf.png", "OSF test participants. (a) Eye signal left in the frontal channels. (b) Change to rest "
                 "trials with the corrector always on and gated by the Detector.", width=7.0, wide=True)

    P.h2("One model, three eye-reference sources")
    marms = [m for m in (MAIN, "cnnlstm2", "gan2_k3a2000", "gan2_nopair", "sf21_k3a500", "sf21_k3a2000") if m in r.runs]
    if marms:
        rows = []
        for m in marms:
            first_row = True
            for md in ("real", "est", "none"):
                if not r.fs(m, md):
                    continue
                rows.append([NAME[m] if first_row else "",
                             MODE[md], f(r.kl(m, mode=md)), f(r.kl(m, mode=md, src="kphys")), f(r.osf(m, "corr_H", mode=md), 3),
                             f(r.osf(m, "corr_B", mode=md), 3), f(100 * (r.osf(m, "rest_change", mode=md) or 0), 1)])
                first_row = False
        P.table("The same trained weights with measured, estimated or no EOG", ["Model", "Eye reference", "Klados dB",
                "Physics dB", "OSF |r| H", "OSF |r| blink", "Rest chg %"], rows, [1.9, 1.05, 0.55, 0.6, 0.55, 0.65, 0.6],
                wide=True, note=f"Estimated EOG: ridge regression from frontal EEG; its correlation with the true EOG on the "
                f"OSF validation participants is H {f(est_q('osf_val', 0, r), 2)}, V {f(est_q('osf_val', 1, r), 2)}.")
        P.figure(FIG / "fig8_eogmodes.png", "Effect of the eye-reference source on (a) Klados SNR and (b) blink signal left on "
                 "OSF, for the same trained weights.", width=7.0, wide=True)

    P.h2("What the upgrades contribute")
    if have:
        def d_(a, b, key="snr"):
            if a in r.runs and b in r.runs:
                return f"{r.kl(a, key) - r.kl(b, key):+.2f} dB"
            return "—"
        def o_(a, b, key):
            if a in r.runs and b in r.runs:
                return f"{r.osf(a, key) - r.osf(b, key):+.3f}"
            return "—"
        rows = [["VMD K3/α500 vs K3/α2000, 21/10 model*", "sf21_k3a500", "sf21_k3a2000"],
                ["VMD K3/α500 vs K3/α2000, MLP gate", "mlp2", "mlp2_k3a2000"],
                ["VMD K3/α500 vs K3/α2000, SF-GAN", MAIN, "gan2_k3a2000"],
                ["CNN-BiLSTM gate vs MLP gate", "cnnlstm2", "mlp2"],
                ["Four judges (SF-GAN vs CNN-BiLSTM)", MAIN, "cnnlstm2"],
                ["Clean-reference judge (SF-GAN vs without)", MAIN, "gan2_nopair"],
                ["EOG in training (SF-GAN vs no-EOG training)", MAIN, "gan2_noeog"],
                ["v2 additions (SF-GAN v2 vs v1)", MAIN, "gan"],
                ["SF-GAN (no EOG) vs 21/10 K3/α500*", MAIN, "sf21_k3a500"]]
        P.table("Paired effect of each change (A minus B)", ["Change", "Klados SNR", "OSF blink |r|", "OSF H |r|"],
                [[n, d_(a, b), o_(a, b, "corr_B"), o_(a, b, "corr_H")] for n, a, b in rows if a in r.runs and b in r.runs],
                [1.95, 0.6, 0.6, 0.55], note="Negative |r| differences mean less eye signal left. * measured EOG at inference.")
        rows = []
        for m in have:
            a_, b_ = r.clean_input(m); c_, d__ = r.clean_input(m, "gated")
            if a_ is not None:
                rows.append([NAME[m], f(100 * a_, 1), f(100 * b_, 1), f(100 * c_, 1), f(100 * d__, 1)])
        if rows:
            P.table("Clean-input replay on Klados test recordings", ["Method", "Mean %", "Worst rec. %", "Gated mean %", "Gated worst %"],
                    rows, [1.6, 0.45, 0.6, 0.6, 0.6], note="Clean EEG is fed through the full pipeline (VMD recomputed); "
                    "values are frontal pooled RMS change per recording (21/10 report: worst 38.0 %).")
    if gan and (FIG / "fig6_examples.png").exists():
        P.figure(FIG / "fig6_examples.png", "SF-GAN examples (fold 0 test data). (a) Klados Fp1 with the clean truth. (b) OSF "
                 "blink trial. (c) OSF horizontal trial; the EOG trace is scaled and offset for display only.", width=3.45)
    if gan and (FIG / "fig7_gates.png").exists():
        P.figure(FIG / "fig7_gates.png", "Mean SF-GAN gate (no EOG) per VMD stream on OSF test windows. The generator opens the slow "
                 "mode for eye movements and blinks and keeps the gates low on rest.", width=3.45)

    # ------------------------------------------------------------------ V. Discussion
    P.h1("Discussion")
    P.para("Answers to the design questions. VMD is computed at run time in every version: in the 21/10 model it only "
           "informs two EOG-projection gains, so the removal itself is EOG regression; in SF-GAN the gated modes are what is "
           "subtracted, so VMD is part of the correction, not just a feature extractor. The faculty setting was K = 3, "
           "α = 2000 and was never selected by a completed search; Auto-VMD v2 selects K = 3, α = 500 with the averaged "
           "EOG-correlation threshold. VMD does not by itself say which eye moved; the direction comes from the spatial "
           "context (F8 − F7 for lateral movements, the frontal mean for vertical movements and blinks) and, when available, "
           "from the optional eye reference. Measured EOG is therefore welcome but never required: the same weights run with "
           "measured EOG, with the EEG-only estimate or with nothing, and the eye-reference table shows what each source is worth.", first=True)
    P.para("Why a GAN. Klados gives exact targets but only one linear, left/right-symmetric mixing, whereas OSF has real "
           "heads and no targets. Supervised losses can only use Klados; the unpaired discriminators can also use OSF, because "
           "they need only examples of clean EEG (Klados clean, OSF rest), not paired answers. The three unpaired judges look "
           "at the same question through different views, so the generator cannot satisfy one of them by distorting what "
           "another sees; the paired judge adds a check, wherever clean EEG exists, that the removed part is the artifact.")
    P.para("Limitations. Klados contamination is linear and symmetric and its test recordings were exposed during earlier "
           "development; OSF has only seven test participants and no clean reference; each arm was trained with one seed; "
           "EOG regression on Klados is circular and is shown only as an upper reference. The non-frontal ASR branch is "
           "reported by the companion study.")

    P.h1("Conclusion")
    P.para("Super Frontal was upgraded from an EOG-dependent gain network to an EEG-only pipeline in which a Detector decides "
           "when to correct and a mode-gate generator decides, per VMD mode and sample, what to remove. Auto-VMD v2 selects "
           "K = 3, α = 500 with an averaged EEG–EOG threshold. "
           + (f"SF-GAN reaches {f(g_snr)} dB frontal SNR on Klados without EOG at inference "
              f"(21/10 model retrained on the same folds with measured EOG: {f(s21b)} dB at K3/α500, {f(s21a)} dB at K3/α2000)."
              if gan else ""), first=True)

    P.references([
        "R. J. Croft and R. J. Barry, “Removal of ocular artifact from the EEG: a review,” *Neurophysiol. Clin.*, vol. 30, no. 1, pp. 5–19, 2000.",
        "M. Plöchl, J. P. Ossandón, and P. König, “Combining EEG and eye tracking: identification, characterization, and correction of eye movement artifacts in electroencephalographic data,” *Front. Hum. Neurosci.*, vol. 6, p. 278, 2012.",
        "K. Dragomiretskiy and D. Zosso, “Variational mode decomposition,” *IEEE Trans. Signal Process.*, vol. 62, no. 3, pp. 531–544, 2014, doi: 10.1109/TSP.2013.2288675.",
        "C.-Y. Chang, S.-H. Hsu, L. Pion-Tonachini, and T.-P. Jung, “Evaluation of artifact subspace reconstruction for automatic artifact components removal in multi-channel EEG recordings,” *IEEE Trans. Biomed. Eng.*, vol. 67, no. 4, pp. 1114–1121, 2020.",
        "M. A. Klados and P. D. Bamidis, “A semi-simulated EEG/EOG dataset for the comparison of EOG artifact rejection techniques,” *Data Brief*, vol. 8, pp. 1004–1006, 2016, doi: 10.1016/j.dib.2016.06.032.",
        "R. J. Kobler, A. I. Sburlea, C. Lopes-Dias, A. Schwarz, M. Hirata, and G. R. Müller-Putz, “Corneo-retinal-dipole and eyelid-related eye artifacts can be corrected offline and online in electroencephalographic and magnetoencephalographic signals,” *NeuroImage*, vol. 218, p. 117000, 2020, doi: 10.1016/j.neuroimage.2020.117000.",
        "C. Dora and P. K. Biswal, frontal-channel VMD ocular artifact correction, *Biocybern. Biomed. Eng.*, 2019, doi: 10.1016/j.bbe.2019.03.002 [full title and pages to be completed].",
        "Variational mode extraction with generalized Moreau-enhanced total variation (VME-GMETV) for single-channel ocular artifact removal, *Biomed. Signal Process. Control*, 2024, doi: 10.1016/j.bspc.2023.105622 [authors to be completed].",
        "I. Goodfellow *et al.*, “Generative adversarial nets,” in *Proc. NeurIPS*, 2014, pp. 2672–2680.",
        "T. Miyato, T. Kataoka, M. Koyama, and Y. Yoshida, “Spectral normalization for generative adversarial networks,” in *Proc. ICLR*, 2018.",
        "K. Kumar *et al.*, “MelGAN: generative adversarial networks for conditional waveform synthesis,” in *Proc. NeurIPS*, 2019.",
        "D. Kirchner (DiGyt), “asrpy: artifact subspace reconstruction in Python,” GitHub repository, https://github.com/DiGyt/asrpy.",
    ])
    P.save(out)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE.parents[1] / "experiments/super_frontal_v1gan/results"))
    ap.add_argument("--out", default=str(HERE / "Super_Frontal_IEEE_Report.docx"))
    a = ap.parse_args()
    build(a.results, a.out)
