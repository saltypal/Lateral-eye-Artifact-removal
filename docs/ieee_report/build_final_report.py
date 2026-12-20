"""Build the final IEEE-format report "Regional approach for EOG Artifact Removal" (Word, IEEE Access template).

  python build_final_report.py [--final DIR] [--stage NAME=DIR/gan3.json ...] [--wholehead wholehead.json]
                               [--out Regional_Lateral_Eye_IEEE.docx]

Every number is read from saved result JSON files through final_results.Results, so a new final model (e.g. the r3b
continuation) or the whole-head ASR result is swapped in by re-running this script with --final / --stage / --wholehead.
Run make_figures_final.py with the same arguments first so the figures match.
"""
import argparse
from pathlib import Path

import numpy as np

from final_results import MODES, PILOT_FOLDS, REPO, EXP, Results, wilcoxon_p
import re

import ieee_access
from ieee_access import Paper
from ieee_classic import Classic

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures" / "final"
TEMPLATE = HERE / "template" / "IEEE_Access_Template_2024.docx"
ML = {"none": "no EOG", "est": "estimated EOG", "real": "real EOG"}
FIG_ORDER = ["rf_protocol", "rf_regional", "rf_frontal", "rf_vmd_example", "rf_networks", "rf_training", "rf_main", "rf_autovmd",
             "rf_klados", "rf_sig_klados", "rf_osf", "rf_sig_osf", "rf_sig_compare", "rf_participants", "rf_gating",
             "rf_sig_rest", "rf_gates", "rf_regions", "rf_curves"]
TAB_ORDER = ["glossary", "regions", "design", "settings", "main", "autovmd", "heldout", "bands", "final", "osf", "gating", "pilot", "eognet",
             "asr", "wholehead", "metrics"]
ROM = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI"]


def F(name):
    return f"Fig. {FIG_ORDER.index(name) + 1}"


def T(key):
    return f"Table {ROM[TAB_ORDER.index(key)]}"


def resolve(text):
    """@F:name@ -> Fig. n, @T:key@ -> Table N (numbers follow FIG_ORDER / TAB_ORDER, checked at insertion)."""
    text = re.sub(r"@F:(\w+)@", lambda m: F(m.group(1)), text)
    return re.sub(r"@T:(\w+)@", lambda m: T(m.group(1)), text)


_rich0 = ieee_access.Paper._rich
ieee_access.Paper._rich = lambda self, p, text, size=None: _rich0(self, p, resolve(text), size)
_rich1 = Classic._rich
Classic._rich = lambda self, p, text, size=None: _rich1(self, p, resolve(text), size)


def f(v, d=2, pct=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{100 * v:.{d}f}" if pct else f"{v:.{d}f}"


def pf(p):
    return "—" if p is None else ("<0.001" if p < 0.001 else f"{p:.3f}")


# ------------------------------------------------------------------------------------------------- references
REFS = {
    "croft": "R. J. Croft and R. J. Barry, “Removal of ocular artifact from the EEG: a review,” *Neurophysiol. Clin.*, vol. 30, no. 1, pp. 5–19, 2000.",
    "plochl": "M. Plöchl, J. P. Ossandón, and P. König, “Combining EEG and eye tracking: identification, characterization, and correction of eye movement artifacts in electroencephalographic data,” *Front. Hum. Neurosci.*, vol. 6, art. 278, 2012.",
    "uriguen": "J. A. Urigüen and B. Garcia-Zapirain, “EEG artifact removal—state-of-the-art and guidelines,” *J. Neural Eng.*, vol. 12, no. 3, art. 031001, 2015.",
    "jiang": "X. Jiang, G.-B. Bian, and Z. Tian, “Removal of artifacts from EEG signals: a review,” *Sensors*, vol. 19, no. 5, art. 987, 2019.",
    "gratton": "G. Gratton, M. G. H. Coles, and E. Donchin, “A new method for off-line removal of ocular artifact,” *Electroencephalogr. Clin. Neurophysiol.*, vol. 55, no. 4, pp. 468–484, 1983.",
    "schlogl": "A. Schlögl, C. Keinrath, D. Zimmermann, R. Scherer, R. Leeb, and G. Pfurtscheller, “A fully automated correction method of EOG artifacts in EEG recordings,” *Clin. Neurophysiol.*, vol. 118, no. 1, pp. 98–104, 2007.",
    "jung": "T.-P. Jung, S. Makeig, C. Humphries, T.-W. Lee, M. J. McKeown, V. Iragui, and T. J. Sejnowski, “Removing electroencephalographic artifacts by blind source separation,” *Psychophysiology*, vol. 37, no. 2, pp. 163–178, 2000.",
    "eeglab": "A. Delorme and S. Makeig, “EEGLAB: an open source toolbox for analysis of single-trial EEG dynamics including independent component analysis,” *J. Neurosci. Methods*, vol. 134, no. 1, pp. 9–21, 2004.",
    "mullen": "T. R. Mullen, C. A. E. Kothe, Y. M. Chi, A. Ojeda, T. Kerth, S. Makeig, T.-P. Jung, and G. Cauwenberghs, “Real-time neuroimaging and cognitive monitoring using wearable dry EEG,” *IEEE Trans. Biomed. Eng.*, vol. 62, no. 11, pp. 2553–2567, 2015.",
    "chang": "C.-Y. Chang, S.-H. Hsu, L. Pion-Tonachini, and T.-P. Jung, “Evaluation of artifact subspace reconstruction for automatic artifact components removal in multi-channel EEG recordings,” *IEEE Trans. Biomed. Eng.*, vol. 67, no. 4, pp. 1114–1121, 2020.",
    "blum": "S. Blum, N. S. J. Jacobsen, M. G. Bleichner, and S. Debener, “A Riemannian modification of artifact subspace reconstruction for EEG artifact handling,” *Front. Hum. Neurosci.*, vol. 13, art. 141, 2019.",
    "asrpy": "D. Kirchner (DiGyt), “asrpy: artifact subspace reconstruction in Python,” GitHub repository, https://github.com/DiGyt/asrpy.",
    "castellanos": "N. P. Castellanos and V. A. Makarov, “Recovering EEG brain signals: artifact suppression with wavelet enhanced independent component analysis,” *J. Neurosci. Methods*, vol. 158, no. 2, pp. 300–312, 2006.",
    "mammone": "N. Mammone, F. La Foresta, and F. C. Morabito, “Automatic artifact rejection from multichannel scalp EEG by wavelet ICA,” *IEEE Sensors J.*, vol. 12, no. 3, pp. 533–542, 2012.",
    "huang": "N. E. Huang *et al.*, “The empirical mode decomposition and the Hilbert spectrum for nonlinear and non-stationary time series analysis,” *Proc. R. Soc. Lond. A*, vol. 454, pp. 903–995, 1998.",
    "wu": "Z. Wu and N. E. Huang, “Ensemble empirical mode decomposition: a noise-assisted data analysis method,” *Adv. Adapt. Data Anal.*, vol. 1, no. 1, pp. 1–41, 2009.",
    "vmd": "K. Dragomiretskiy and D. Zosso, “Variational mode decomposition,” *IEEE Trans. Signal Process.*, vol. 62, no. 3, pp. 531–544, 2014.",
    "svmd": "M. Nazari and S. M. Sakhaei, “Successive variational mode decomposition,” *Signal Process.*, vol. 174, art. 107610, 2020.",
    "iclabel": "L. Pion-Tonachini, K. Kreutz-Delgado, and S. Makeig, “ICLabel: an automated electroencephalographic independent component classifier, dataset, and website,” *NeuroImage*, vol. 198, pp. 181–197, 2019.",
    "svmdfcm": "G. S. Sravanthi and L. D. Sharma, “EOG-free EEG using successive variational mode decomposition and fuzzy c-means clustering,” *Biomed. Signal Process. Control*, vol. 115, art. 109434, 2026.",
    "vmegmetv": "S. K. Noorbasha and K. Mallikarjuna, “EOG artifacts suppression from single channel EEG signals by VME-GMETV model,” *Biomed. Signal Process. Control*, vol. 88, art. 105622, 2024.",
    "fcm": "J. C. Bezdek, R. Ehrlich, and W. Full, “FCM: the fuzzy c-means clustering algorithm,” *Comput. Geosci.*, vol. 10, no. 2–3, pp. 191–203, 1984.",
    "vmdpy": "V. R. Carvalho, M. F. D. Moraes, A. P. Braga, and E. M. A. M. Mendes, “Evaluating five different adaptive decomposition methods for EEG signal seizure detection and classification,” *Biomed. Signal Process. Control*, vol. 62, art. 102073, 2020.",
    "rescnn": "W. Sun, Y. Su, X. Wu, and X. Wu, “A novel end-to-end 1D-ResCNN model to remove artifact from EEG signals,” *Neurocomputing*, vol. 404, pp. 108–121, 2020.",
    "denoisenet": "H. Zhang, M. Zhao, C. Wei, D. Mantini, Z. Li, and Q. Liu, “EEGdenoiseNet: a benchmark dataset for deep learning solutions of EEG denoising,” *J. Neural Eng.*, vol. 18, no. 5, art. 056057, 2021.",
    "deepsep": "J. Yu, C. Li, K. Lou, C. Wei, and Q. Liu, “Embedding decomposition for artifacts removal in EEG signals,” *J. Neural Eng.*, vol. 19, no. 2, art. 026052, 2022.",
    "icunet": "C.-H. Chuang, K.-Y. Chang, C.-S. Huang, and T.-P. Jung, “IC-U-Net: a U-Net-based denoising autoencoder using mixtures of independent components for automatic EEG artifact removal,” *NeuroImage*, vol. 263, art. 119586, 2022.",
    "art": "C.-H. Chuang, K.-Y. Chang, C.-S. Huang, and A.-M. Bessas, “Augmenting brain-computer interfaces with ART: an artifact removal transformer for reconstructing multichannel EEG signals,” *NeuroImage*, vol. 310, art. 121123, 2025.",
    "eegannet": "P. Sawangjai *et al.*, “EEGANet: removal of ocular artifacts from the EEG signal using generative adversarial networks,” *IEEE J. Biomed. Health Inform.*, vol. 26, no. 10, pp. 4913–4924, 2022.",
    "klados": "M. A. Klados and P. D. Bamidis, “A semi-simulated EEG/EOG dataset for the comparison of EOG artifact rejection techniques,” *Data Brief*, vol. 8, pp. 1004–1006, 2016.",
    "kobler": "R. J. Kobler, A. I. Sburlea, C. Lopes-Dias, A. Schwarz, M. Hirata, and G. R. Müller-Putz, “Corneo-retinal-dipole and eyelid-related eye artifacts can be corrected offline and online in electroencephalographic and magnetoencephalographic signals,” *NeuroImage*, vol. 218, art. 117000, 2020.",
    "higuchi": "T. Higuchi, “Approach to an irregular time series on the basis of the fractal theory,” *Physica D*, vol. 31, no. 2, pp. 277–283, 1988.",
    "gan": "I. Goodfellow *et al.*, “Generative adversarial nets,” in *Proc. NeurIPS*, 2014, pp. 2672–2680.",
    "sn": "T. Miyato, T. Kataoka, M. Koyama, and Y. Yoshida, “Spectral normalization for generative adversarial networks,” in *Proc. ICLR*, 2018.",
    "melgan": "K. Kumar *et al.*, “MelGAN: generative adversarial networks for conditional waveform synthesis,” in *Proc. NeurIPS*, 2019.",
    "salimans": "T. Salimans, I. Goodfellow, W. Zaremba, V. Cheung, A. Radford, and X. Chen, “Improved techniques for training GANs,” in *Proc. NeurIPS*, 2016.",
    "ema": "Y. Yazıcı, C.-S. Foo, S. Winkler, K.-H. Yap, G. Piliouras, and V. Chandrasekhar, “The unusual effectiveness of averaging in GAN training,” in *Proc. ICLR*, 2019.",
    "sgdr": "I. Loshchilov and F. Hutter, “SGDR: stochastic gradient descent with warm restarts,” in *Proc. ICLR*, 2017.",
    "unet": "O. Ronneberger, P. Fischer, and T. Brox, “U-Net: convolutional networks for biomedical image segmentation,” in *Proc. MICCAI*, 2015, pp. 234–241.",
    "lstm": "S. Hochreiter and J. Schmidhuber, “Long short-term memory,” *Neural Comput.*, vol. 9, no. 8, pp. 1735–1780, 1997.",
    "youden": "W. J. Youden, “Index for rating diagnostic tests,” *Cancer*, vol. 3, no. 1, pp. 32–35, 1950.",
}
ORDER = []


def c(*keys):
    for k in keys:
        if k not in ORDER:
            ORDER.append(k)
    return ", ".join(f"[{ORDER.index(k) + 1}]" for k in keys)


def signal_stats():
    """Numbers quoted next to the before/after signal figures (held-out pilot fold-0 example windows)."""
    from make_signal_figures import F7, F8, FP1, load
    ex, cn = load()
    st = {}
    for key, ei in (("osf_H", 0), ("osf_V", 1), ("osf_B", 1), ("osf_rest", 1)):
        x = np.array(ex["none"][key]["x"]); e = np.array(ex["none"][key]["eog"])[ei]
        for ch, nm in ((F7, "F7"), (F8, "F8")):
            rr = lambda v: abs(np.corrcoef(v, e)[0, 1])  # noqa: E731
            st[(key, nm)] = dict(before=rr(x[ch]), none=rr(np.array(ex["none"][key]["y"])[ch]),
                                 est=rr(np.array(ex["est"][key]["y"])[ch]), real=rr(np.array(ex["real"][key]["y"])[ch]),
                                 cnn=rr(np.array(cn[key]["y"])[ch]),
                                 removed=float(np.abs(x[ch] - np.array(ex["none"][key]["y"])[ch]).max()))
    k = ex["none"]["klados"]; x = np.array(k["x"]); s_ = np.array(k["s"])
    snr = lambda y, c: 10 * np.log10((s_[c] ** 2).sum() / ((y[c] - s_[c]) ** 2).sum())  # noqa: E731
    for md in ("none", "est", "real"):
        y = np.array(ex[md]["klados"]["y"])
        st[("klados", md)] = {"Fp1": snr(y, FP1), "F8": snr(y, F8)}
    st[("klados", "input")] = {"Fp1": snr(x, FP1), "F8": snr(x, F8)}
    return st


def add_svg(P, svg):
    """Give the picture just inserted an SVG version (Office svgBlip) with the PNG as fallback, so figure text stays
    selectable in Word and in the PDF."""
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    from docx.opc.packuri import PackURI
    from docx.opc.part import Part
    from docx.oxml import parse_xml
    from docx.oxml.ns import qn
    blip = P.doc.element.body.findall(".//" + qn("a:blip"))[-1]
    part = Part(PackURI(f"/word/media/{svg.stem}.svg"), "image/svg+xml", svg.read_bytes(), P.doc.part.package)
    rid = P.doc.part.relate_to(part, RT.IMAGE)
    blip.append(parse_xml(
        '<a:extLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:ext '
        'uri="{96DAC541-7B7A-43D3-8B79-37D633B846F1}"><asvg:svgBlip '
        'xmlns:asvg="http://schemas.microsoft.com/office/drawing/2016/SVG/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        f'r:embed="{rid}"/></a:ext></a:extLst>'))


# ============================================================================================================
def build(r, out, r3b_done, style='access'):
    P = Paper(TEMPLATE) if style == 'access' else Classic()

    def fig(name, cap, **kw):
        assert FIG_ORDER[P.fig] == name, (P.fig, name)
        P.figure(FIG / f"{name}.png", cap, **kw)
        svg = HERE / "figure_sources" / "final" / f"{name}.svg"
        if svg.exists():
            add_svg(P, svg)

    def eq_cont(text):
        """Continuation line of the previous equation (no number)."""
        p = P._p("Equation"); P._rich(p, "\t" + text)

    def tab(key, *a, **kw):
        assert TAB_ORDER[P.tab] == key, (P.tab, key)
        P.table(*a, **kw)
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        for row in P.doc.tables[-1].rows:                      # long text cells read better left-aligned
            for cell in row.cells:
                if len(cell.text) > 28:
                    for cp in cell.paragraphs:
                        cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    FN = r.final_name
    # ---------------------------------------------------------------- key numbers
    K = lambda m, key="snr", md="none", **k: r.kl(m, key, md, **k)  # noqa: E731
    O = lambda m, key, md="none", tag="always": r.osf(m, key, md, tag)  # noqa: E731
    F0 = dict(folds=(0,))
    raw_in = K("raw"); n_rec = len(r.kl_rec("pilot"))
    p_cnn = wilcoxon_p(r.kl_rec("pilot"), r.kl_rec("cnn"))
    p_vme = wilcoxon_p(r.kl_rec("pilot"), r.kl_rec("vme_gmetv"))
    fin = {md: K("final", md=md) for md in MODES}
    fin_d = {md: K("final", "dsnr", md) for md in MODES}
    pil = {md: K("pilot", md=md) for md in MODES}
    pil_d = {md: K("pilot", "dsnr", md) for md in MODES}
    cnn_d = {md: K("cnn", "dsnr", md) for md in MODES}
    vme_d, reg_d = K("vme_gmetv", "dsnr"), K("eog_reg", "dsnr")
    fin_in = K("final", "snr_in")
    av = r.av; th = av["threshold"]; win = av["winner"]; fac = av["faculty_v1"]
    det = r.final_det; eog = r.final_eog
    ci_p, ci_pw = r.clean_input("pilot"); ci_pg, ci_pgw = r.clean_input("pilot", tag="gated")
    ci_f, ci_fw = r.clean_input("final"); ci_c, ci_cw = r.clean_input("cnn")
    epochs = r.final_epochs
    st = r.stages
    s1 = st[0][1]
    S = signal_stats()
    BL = [("ICA + ICLabel", "ica_iclabel"), ("VME-GMETV", "vme_gmetv"), ("Plain VMD", "vmd_plain"), ("SVMD + FCM", "svmd_fcm")]
    bl_d = {m: K(m, "dsnr") for _, m in BL}                       # held-out folds 0-1
    bl_ci = {m: r.clean_input(m)[0] for _, m in BL}
    best_bl = max(bl_d, key=bl_d.get); bl_name = dict((m, n) for n, m in BL)
    ci_fg = r.clean_input("final", tag="gated")[0]
    W = r.wh["rows"] if r.wh else None
    if W:
        wh_raw, wh_asr = W["raw"], W["ASR k=20 whole head (all 19 ch)"]
        wh_n, wh_e, wh_r = (W[f"SF-GAN [{md}] + ASR k=20 back"] for md in ("none", "est", "real"))
        wh_asr_all = [W[f"ASR k={k} whole head (all 19 ch)"]["whole"]["snr"] for k in (10, 15, 20, 30)]
        wh_ci = r.wh["clean_input_change"]
        net_ms = 1000 * r.wh["seconds"]["sfgan_none_per_window"]
        asr_s = r.wh["seconds"]["ASR k=20_per_recording"]
    vmd_ms = r.ms("vmd_plain"); sf_ms = (net_ms + vmd_ms) if W else None
    times_longer = {10: "ten", 5: "five"}.get(round(epochs / 50), str(round(epochs / 50)))

    # ================================================================== title block
    abstract = (
        "Eye movements and blinks add large unwanted signals, called artifacts, to recordings of brain activity made with "
        "scalp electrodes (EEG). Most cleaning methods either need a recorded eye signal (EOG), which many headsets do not "
        "have, or change the brain signal along with the artifact. We clean the head in two regions. The seven frontal "
        "electrodes, where the eye signal is as large as the brain signal, are cleaned by SuperFrontal GAN. It splits each "
        f"channel into K = {win['K']} components by variational mode decomposition (VMD), and a network trained as a "
        "generative adversarial network (GAN) decides, moment by moment, how much of each component is eye signal. The "
        "twelve other electrodes, where the eye signal is about 17 dB weaker, are cleaned by artifact subspace "
        "reconstruction (ASR). The system needs no EOG at run time, and a detector leaves windows without an eye artifact "
        f"exactly unchanged. On {n_rec} held-out Klados recordings the EEG-only model raises the frontal signal-to-noise "
        f"ratio (SNR) by {f(pil_d['none'], 1)} dB, against {f(cnn_d['none'], 1)} dB for a trained CNN-LSTM and at most "
        f"{f(bl_d[best_bl], 1)} dB for four training-free methods (ICA with ICLabel, plain VMD, SVMD with fuzzy "
        "clustering and VME-GMETV). Passed clean EEG, those four methods change it by "
        f"{f(min(bl_ci.values()), 0, True)}–{f(max(bl_ci.values()), 0, True)} %; SuperFrontal GAN changes it by "
        f"{f(ci_f, 2, True)} %, and by exactly 0 with the detector."
        + (f" Over all 19 channels the regional pipeline reaches {f(wh_n['whole']['snr'])} dB against "
           f"{f(wh_asr['whole']['snr'])} dB for ASR applied to the whole head, and {f(wh_n['frontal']['snr'])} dB against "
           f"{f(wh_asr['frontal']['snr'])} dB at the front (fold-0 test recordings, in-sample for our model)." if W else "")
        + f" On real EEG from seven unseen participants (OSF dataset) the final model, without EOG, lowers the frontal "
        f"correlation with the EOG from {f(O('raw', 'corr_H'))} to {f(O('final', 'corr_H'))} for sideways movements and "
        f"from {f(O('raw', 'corr_B'))} to {f(O('final', 'corr_B'))} for blinks.")
    P.front("Regional Approach for EOG Artifact Removal",
            "SATYA SRINIVAS PALADUGU^{1}, SUNITA R^{2}, AND MANJU KHANNA^{3}",
            ["^{1}Amrita School of Artificial Intelligence, Bengaluru, Amrita Vishwa Vidyapeetham, Bengaluru, India "
             "(e-mail: bl.ai.u4aid24063@bl.students.amrita.edu)",
             "^{2}Amrita School of Engineering, Bengaluru, Amrita Vishwa Vidyapeetham, Bengaluru, India "
             "(e-mail: r_sunita@blr.amrita.edu)",
             "^{3}Amrita School of Computing, Bengaluru, Amrita Vishwa Vidyapeetham, Bengaluru, India "
             "(e-mail: k_manju@blr.amrita.edu)"],
            abstract,
            "Electroencephalography, ocular artifact removal, lateral eye movements, variational mode decomposition, "
            "generative adversarial network, artifact subspace reconstruction, regional processing, EOG-free correction.",
            note="Corresponding author: Satya Srinivas Paladugu (e-mail: bl.ai.u4aid24063@bl.students.amrita.edu).")

    # ================================================================== I. Introduction
    P.h1("Introduction")
    P.para("Electroencephalography (EEG) records the tiny electrical signals of the brain with electrodes placed on the "
           "scalp. It is used in clinics, in cognitive science and in brain–computer interfaces. The recording also "
           "picks up signals that do not come from the brain. The largest of these come from the eyes. The eye behaves "
           "like a small battery: the front of the eyeball is positive and the back is negative. Every time the eye "
           "turns, this battery turns with it, and every blink changes the electrical contact between the eyelid and "
           f"the eyeball {c('croft', 'plochl')}. The resulting signal reaches the scalp and is often ten times larger "
           "than the brain signal. Such unwanted signals are called artifacts. Removing them is a standard first step "
           f"before any analysis {c('uriguen', 'jiang')}. @T:glossary@ explains the technical terms used in this paper.",
           first=True)
    tab("glossary", "Terms used in this paper", ["Term", "Plain meaning"],
        [["EEG", "Brain activity recorded with electrodes on the scalp."],
         ["EOG", "Eye activity recorded with extra electrodes near the eyes (HEOG: left–right, VEOG: up–down)."],
         ["Artifact", "A recorded signal that does not come from the brain; here, the eyes."],
         ["Frontal", "The electrodes on the forehead (Fp1, Fp2, F3, F4, F7, F8, Fz), closest to the eyes."],
         ["dB", "A ratio on a log scale. 10 dB is a factor of 10 in power (3.2 in amplitude)."],
         ["SNR", "Signal-to-noise ratio: how large the clean EEG is compared with what is left wrong in the output."],
         ["Correlation", "How closely two signals move together: 1 is identical, 0 is unrelated."],
         ["VMD", "A method that splits one signal into a few components, each covering a narrow range of speeds."],
         ["GAN", "A neural network (generator) trained against a second network (discriminator) that tries to tell its output from real data."],
         ["ASR", "A standard method that repairs short bursts of strong interference using the other channels."],
         ["Detector, gate", "A network that decides whether a window contains an eye artifact; the gate applies the correction only if it does."],
         ["Held out", "Data that a model never saw during training. Only held-out results show how well it works on new people."],
         ["In-sample", "Data the model did see during training. These scores are too optimistic and are marked †."]],
        [0.8, 2.7])
    P.para("Two facts about eye artifacts shape this work. First, they depend on where the electrode is. The signal "
           "fades quickly with distance from the eyes. On the forehead the artifact can be larger than the brain signal. "
           "On the middle, side and back of the head it is a small, blurred copy, about 17 dB weaker in the Klados "
           "data we use. One cleaning rule for the whole head must therefore either clean the front too little or "
           "change the back too much. Second, looking left or right is harder to remove than a blink. A blink or an "
           "upward glance raises all forehead channels together, and the effect is strongest at Fp1 and Fp2, so it is "
           "easy to recognise in the EEG alone. A sideways glance raises one side of the forehead and lowers the other "
           "(F7 against F8). It also has a slow, step-like shape that overlaps the slow brain rhythms called delta "
           "waves. Without a sensor for horizontal eye movement, these sideways artifacts are the ones most often "
           "left behind.")
    P.para("Many recordings, including most from wearable and consumer headsets, contain no EOG channel. Methods that "
           f"subtract a recorded EOG {c('gratton', 'schlogl')} cannot be used on them. Methods that separate the "
           f"recording into independent sources (independent component analysis, ICA {c('jung', 'eeglab')}) need many "
           "electrodes and a long recording. This paper describes a system that needs neither.")
    P.para("Our system works region by region. At the front of the head, SuperFrontal GAN does the cleaning. It first "
           f"splits each channel into a few components, each covering a narrow range of speeds (variational mode "
           f"decomposition, VMD {c('vmd')}). A neural network, the generator, then decides for every component and every "
           "moment how much of it is eye signal. The generator is trained as a generative adversarial network (GAN "
           f"{c('gan')}). A second network, the discriminator, judges its output. This lets the generator learn from "
           "real recordings that have no clean reference, as well as from simulated ones that do. At the back of the "
           f"head, artifact subspace reconstruction (ASR {c('mullen', 'chang')}) does the cleaning. It leaves the EEG "
           "almost unchanged where the eye signal is weak. The contributions are:")
    P.bullets([
        "EEG-only correction. SuperFrontal GAN needs no EOG at run time. Without it, the held-out frontal SNR gain is "
        f"{f(pil_d['none'], 1)} dB, {f(pil_d['none'] - cnn_d['none'], 1)} dB above a trained CNN-LSTM and "
        f"{f(pil_d['none'] - bl_d[best_bl], 1)} dB above the best training-free method ({bl_name[best_bl]}). The same "
        "weights also accept a recorded EOG or an EOG estimated from the EEG by a second network (EOGNet).",
        "No damage to clean EEG. A detector applies the correction only to windows with an eye artifact. Clean EEG "
        f"passes unchanged with the detector, and changes by {f(ci_f, 2, True)} % without it; the four training-free "
        f"methods change it by {f(min(bl_ci.values()), 0, True)}–{f(max(bl_ci.values()), 0, True)} %.",
        ("A regional design that outperforms whole-head ASR. SuperFrontal GAN at the front and ASR at the back give "
         f"{f(wh_n['whole']['snr'])} dB over all 19 channels, against {f(wh_asr['whole']['snr'])} dB when ASR cleans the "
         f"whole head ({f(wh_n['frontal']['snr'])} against {f(wh_asr['frontal']['snr'])} dB at the front), with no EOG. "
         f"No ASR cutoff from k = 10 to 30 lifts whole-head ASR above {f(max(wh_asr_all))} dB." if W else
         "A regional design. VMD and a GAN generator clean the seven frontal electrodes. ASR cleans the twelve others."),
        (f"Practical run time. On a CPU the generator needs {f(net_ms, 0)} ms per 5-s window after VMD "
         f"({f(sf_ms, 0)} ms with VMD), less than ICA + ICLabel ({f(r.ms('ica_iclabel'), 0)} ms) and SVMD + FCM "
         f"({f(r.ms('svmd_fcm'), 0)} ms)." if W else "Run time is reported per window for every method."),
        f"Auto-VMD v2, a rule that picks K and α on training participants only (K = {win['K']}, α = {win['alpha']}), and "
        "a generator trained against five discriminators with loss terms that keep resting EEG and the α, β and γ "
        "rhythms unchanged.",
        "An evaluation that reports removal (on real eye movements) next to preservation (on resting and clean EEG), "
        "runs every method on the same windows, folds and scorer, and keeps held-out and in-sample results apart.",
    ])

    # ================================================================== II. Related work
    P.h1("Related work")
    P.h2("Subtracting the recorded EOG")
    P.para("The oldest method subtracts a scaled copy of the recorded EOG from every EEG channel. The scale factors are "
           f"found by least squares {c('gratton')} or from calibration data {c('schlogl')}. It is simple and needs only one "
           "or two extra electrodes. Its weakness is that the EOG electrodes also record some brain activity, so the "
           "subtraction removes some EEG together with the artifact. It also cannot be used when no EOG was recorded. "
           "On Klados the contamination was built by adding the provided EOG to clean EEG, so regression is circular "
           "there. We show it only as an upper reference.", first=True)
    P.h2("Source separation and ICA")
    P.para(f"ICA {c('jung')} splits a multichannel recording into statistically independent components. Components that "
           f"look ocular are picked, by eye, by their correlation with the EOG or by a classifier such as ICLabel "
           f"{c('iclabel')}, and removed. ICA is the standard choice in toolboxes such as EEGLAB {c('eeglab')}. Its "
           "limits come from what it needs. It needs many channels, because it cannot find more sources than there are "
           "electrodes. It needs enough data for a stable fit, and a new fit for each session. It removes whole "
           "components, so any brain activity that shares a component with the eye is lost. It is hard to use on a few "
           "frontal channels or in real time.")
    P.h2("Artifact subspace reconstruction")
    P.para(f"ASR {c('mullen', 'chang')} looks at short sliding windows. It compares the main patterns in each window "
           "with statistics from clean calibration data and rebuilds any pattern that is more than k standard "
           f"deviations too strong. It runs in real time and needs no EOG. A variant, Riemannian ASR {c('blum')}, changes how "
           "the patterns are measured. The cutoff k balances removal against damage: a low k removes more but also "
           "distorts clean EEG. ASR is built for large, rare bursts. It is not built for eye artifacts, which are "
           "frequent, slow and have a fixed spatial pattern.")
    P.h2("Decomposition and hybrid methods")
    P.para(f"A single-channel method splits each channel into components and removes the ones that look ocular. Wavelets "
           f"use a fixed set of building blocks. Empirical mode decomposition (EMD {c('huang')}) and its ensemble version "
           f"{c('wu')} adapt to the signal, but components can mix together. VMD {c('vmd')} finds K components, each "
           f"covering a narrow band of speeds, and estimates the bands and the components together. This makes it "
           f"robust to noise and gives components with a clear meaning. Successive VMD (SVMD {c('svmd')}) finds the "
           f"components one at a time without fixing K. Hybrid methods combine such a split with source separation or "
           f"clustering: wavelet-enhanced ICA {c('castellanos', 'mammone')}, SVMD with fuzzy c-means clustering of the "
           f"components {c('svmdfcm', 'fcm')}, and variational mode extraction with generalised Moreau-enhanced total "
           f"variation (VME-GMETV {c('vmegmetv')}). These methods need no training. The rule that decides which "
           "component is ocular is set by hand (a limit on speed, energy or cluster label), and a component is either "
           "kept or removed as a whole.")
    P.h2("Deep learning")
    P.para(f"Convolutional and recurrent networks learn directly how to turn contaminated EEG into clean EEG {c('rescnn')}. "
           f"EEGdenoiseNet {c('denoisenet')} supplies semi-synthetic training pairs and benchmarks. DeepSeparator "
           f"{c('deepsep')} separates artifact and brain signal inside the network. IC-U-Net {c('icunet')} trains a U-Net "
           f"on mixtures of independent components. ART {c('art')} applies a transformer to multichannel EEG. EEGANet "
           f"{c('eegannet')} trains a GAN to remove eye artifacts. Most of these models are trained and tested on "
           "synthetic single-channel mixtures with a known additive model. They treat all channels alike. They are "
           "rarely tested for what they do to EEG that contains no artifact.")
    P.h2("What is missing")
    P.para("No method above combines five things: (i) a different treatment for each region of the head, (ii) a "
           "decomposition whose components can be removed partly and moment by moment, not all or nothing, (iii) "
           "correction without an EOG at run time, using the EOG when one exists, (iv) training on real eye movements "
           "that have no clean reference, and (v) a guarantee that clean EEG passes unchanged. SuperFrontal GAN with an "
           "ASR back end is built around these five requirements.", first=True)

    # ================================================================== III. Data
    P.h1("Datasets and evaluation protocol")
    fig("rf_protocol", "Data and evaluation protocol. Klados (with clean truth) is used under a grouped "
             "cross-validation (held-out pilot) and for the final model (in-sample on Klados); the seven OSF test "
             "participants are held out from every model; clean EEG is passed through the whole pipeline to test "
             "preservation.", width=7.0, wide=True)
    P.h2("Klados: EEG with a known clean answer")
    P.para(f"The Klados dataset {c('klados')} has 53 recordings of 19-channel EEG (standard 10–20 electrode layout, 200 "
           "samples per second, 27 s each) from people with their eyes closed. Horizontal and vertical EOG (HEOG, VEOG) "
           "were recorded separately. The contaminated EEG was made by adding the EOG to the clean EEG with a separate "
           "weight for each channel. For every recording, three signals are therefore known: the contaminated EEG x, the "
           "clean EEG s and the artifact x − s. This allows exact scores (SNR, RRMSE, correlation). It has two "
           "limits. The contamination is a fixed linear mix for each recording. The weights are also the same on the "
           "left and the right, so a sideways glance never produces the opposite signs at F7 and F8 that a real head "
           "does.", first=True)
    P.para("The recordings come in pairs from the same person. We recover the pairs from the clean EEG and build five "
           "folds. Both recordings of a pair always fall in the same part (training, validation or test), so no person "
           "appears on both sides of a split. Each fold has 10 to 12 test and 6 validation recordings. Each recording is "
           "a test recording in exactly one fold.")
    P.h2("Simulated sideways glances")
    P.para("To teach the opposite signs that Klados lacks, every Klados window is also mixed in two more ways from the "
           "same clean EEG and EOG, using a field shaped like a real forehead. For horizontal movements the weights have "
           "opposite signs on the two sides (negative at Fp1, F3 and F7, positive at Fp2, F4 and F8, largest at F7 and "
           "F8, zero at Fz). For vertical movements they are positive and largest at Fp1 and Fp2. Each weight is varied "
           "by a random factor between 0.6 and 1.4. The share of horizontal against vertical comes from a Dirichlet(1, 1) "
           "distribution (a uniform random split), and the artifact-to-EEG ratio from 0.3 to 3. This gives 477 original "
           "and 954 physics windows. The physics windows are used in training. They are also reported separately for the "
           "test recordings as physics SNR. They never replace the original Klados test.")
    P.h2("OSF: real eye movements")
    P.para(f"The OSF dataset of Kobler et al. {c('kobler')} has real EEG with HEOG and VEOG from people who were asked to "
           "make horizontal and vertical eye movements, to blink, or to rest. Each trial lasts about 8 s. Thirty sessions "
           "from 27 participants could be read (2,822 windows). Fp1 and Fp2 were not recorded, so only five frontal "
           "channels are available. The missing channels are marked as missing and never treated as zero EEG. We split by "
           "participant, not by session: 17 for training, 3 for validation and 7 for testing (p01, p04, p12, p18, p21, "
           "p23, p24), with a fixed random seed. OSF has no clean reference. Its scores are therefore correlations with "
           "the EOG on eye trials and changes on resting trials, not SNR. The EOG is used in training as a removal "
           "target. It is never an input in the main, EOG-free mode.", first=True)
    P.h2("Preprocessing and windows")
    P.para("All signals are resampled to 200 samples per second and band-pass filtered to 0.5–40 Hz. A window has 1,024 "
           "samples (5.12 s). On Klados the windows overlap, with a step of 512 samples. On OSF we take two windows per "
           "trial. Each recording is divided by a robust measure of its frontal size before it enters the networks and "
           "multiplied back afterwards, so all scores are in the original units.", first=True)
    tab("regions", "Scalp regions and the method used in each", ["Region", "Electrodes", "Eye field", "Method"],
            [["Frontal", "Fp1 Fp2 F3 F4 F7 F8 Fz", "≥ EEG", "SuperFrontal GAN"], ["Central", "C3 C4 Cz", "weak", "ASR"],
             ["Temporal", "T3 T4 T5 T6", "weak", "ASR"], ["Parietal", "P3 P4 Pz", "weak", "ASR"],
             ["Occipital", "O1 O2", "weak", "ASR"]], [0.6, 1.35, 0.55, 0.65],
            note="Eye field relative to EEG on Klados: frontal input SNR −4 to +1 dB per fold; non-frontal EOG-to-EEG ratio "
                 "−17.1 dB.")
    P.h2("Three ways of testing")
    P.para(f"Held-out pilot. SuperFrontal GAN was trained on Klados folds 0 and 1 (50 epochs each) and tested on the {n_rec} "
           "test recordings of these folds, which it never saw. All Klados comparisons between methods use exactly "
           "these recordings. The training-free baselines and the CNN-LSTM were run on all five folds, and we take their "
           "folds 0 and 1. Every method is therefore scored on the same data.", first=True)
    P.para(f"Final model. For use in practice, one model ({FN}) was trained on all 53 Klados recordings and the 17 OSF "
           "training participants. Its Klados scores are computed on the fold-0 test recordings, which it saw during "
           "training. They are in-sample and are labelled so everywhere. They show what the model has learned to fit, "
           "not how well it works on new people. We train on all recordings because Klados is small (53 recordings, 26 "
           "people) and each fold leaves out a fifth of them, while the model we deliver should see everyone. Its "
           "performance on new people is measured on the OSF test participants, whom it never saw, and estimated on "
           "Klados by the pilot.")
    P.para("Clean-input test. The clean Klados EEG s is passed through the whole pipeline, with VMD recomputed on s. We "
           "report the relative change RMS(ŝ − s)/RMS(s) for each window (mean and worst). A cleaning method should leave "
           "clean EEG unchanged, so any change here is damage.")

    # ================================================================== IV. Design rationale
    P.h1("Design rationale")
    P.h2("Why work region by region")
    P.para("The eye signal depends on position. On the Klados frontal channels the input SNR is between −4 and +1 dB, "
           "which means artifact and EEG have similar power. On the other channels the EOG-to-EEG ratio is −17 dB. There "
           "is little to remove there, and the main risk is damage. The companion ASR study (Section VII-H) confirms "
           "this: the best ASR variants change the SNR at the back by no more than 0.1 dB, and the worst lower it by up "
           "to 14 dB. A regional design spends the learning effort where the artifact is, uses a careful standard method "
           "where it is not, and lets each part be scored with the measure that suits it. The learned part needs only "
           "the seven frontal channels, which suits headsets with few electrodes.", first=True)
    P.h2("Why VMD and not ICA")
    P.para("ICA needs many channels and a fit for each session. It removes whole components. It cannot run on one "
           "channel or on a single 5 s window. VMD works on one channel and one window and needs no fit. It splits the "
           "signal into components that each cover a narrow band of speeds. With K = 3 and α = 500, the slowest component "
           "(about 0.5–1 Hz) carries the eye movement and the blink, and the others carry the faster brain rhythms "
           "(@F:rf_vmd_example@). The components add up exactly to the input. A small remainder is kept as a fourth "
           "stream. Setting the gate to zero therefore returns the input unchanged. ICA gives no such guarantee once a "
           "component has been removed.", first=True)
    P.h2("Why VMD and not ASR at the front")
    P.para("ASR looks for rare bursts of strong interference. Eye movements are frequent, slow and have a fixed spatial "
           "pattern. At cutoffs that spare the EEG (k of 20 or more), ASR leaves most eye movements in place. At cutoffs "
           "that remove them, it distorts clean EEG. ASR also needs many channels and a calibration period.", first=True)
    P.h2("Why VMD and not other decompositions")
    P.para("Wavelets use a fixed set of building blocks that does not follow the eye band of a particular window. EMD and "
           "EEMD adapt but mix components and have no control over their width. SVMD and VME extract one or a few "
           "components and leave the rest as a residue. This suits blinks but not the wider spread of fast eye "
           "movements. VMD has two settings with a clear meaning, K and α, which we choose by a stated rule (Section "
           "V-C). It gives a fixed number of streams, which a network can open or close one by one.", first=True)
    P.h2("Why a learned gate and a GAN")
    P.para("A hand rule decides for each component and each window. But an eye artifact starts and stops inside a window "
           "and overlaps the slow delta band of the EEG. Our generator outputs a gate for each component and each "
           "moment, so it can remove the slow component during a glance and keep it between glances. Klados gives exact "
           "targets but only one kind of mixing. OSF gives real heads but no targets. Supervised losses can use only "
           "Klados. The discriminators need only examples of clean EEG (Klados clean windows and OSF resting windows), "
           "so real recordings can shape the generator too.", first=True)
    P.h2("Why the EOG is optional")
    P.para("When an EOG exists, it is the best evidence of what the eye did. When it does not, the frontal EEG itself "
           "carries most of that evidence. One generator takes either, with a flag that says which. Its EOG path starts "
           "as ordinary least-squares regression. With a recorded EOG the model therefore starts from the classical "
           "solution and learns corrections to it. Without an EOG that path is silent and the gated components do the "
           "work.", first=True)
    tab("design", "Comparison of design properties", ["Method", "Channels", "EOG", "Fit", "Partial", "Clean kept"],
            [["EOG regression", "any", "needed", "per session", "no", "no"],
             ["ICA (+ ICLabel)", "many", "no", "per session", "no", "no"],
             ["ASR", "many", "no", "calibration", "no", "approx."],
             ["Wavelet / EMD hybrids", "1", "no", "none", "no", "no"],
             ["SVMD + FCM, VME-GMETV", "1", "no", "none", "no", "no"],
             ["Deep end-to-end", "1 or many", "no", "trained", "yes", "not tested"],
             ["**SuperFrontal GAN (front)**", "**7 (+12 ctx)**", "**optional**", "**trained**", "**yes**", "**yes (tested)**"]],
            [1.9, 1.0, 0.85, 1.05, 0.7, 1.0], wide=True,
            note="Partial: a component can be removed in part and only for part of a window. Clean kept: clean input is "
                 "returned unchanged (tested in Section VII).")

    # ================================================================== V. Method
    P.h1("Method")
    fig("rf_regional", "The regional approach. Frontal channels are cleaned by SuperFrontal GAN, non-frontal channels by "
             "ASR; the non-frontal channels are also given to SuperFrontal GAN as read-only context.", width=7.0, wide=True)
    P.h2("Overview")
    P.para("A 19-channel window is first split by region (@F:rf_regional@). On the frontal path (@F:rf_frontal@), the "
           "detector looks at the window, VMD splits each frontal channel into components, and the generator estimates "
           "the artifact for all seven channels at once. That estimate is subtracted. On the non-frontal path, ASR "
           "cleans the whole recording. The two outputs are put back together into one 19-channel window.",
           first=True)
    fig("rf_frontal", "SuperFrontal GAN at inference. The eye reference is optional. In the main, EOG-free mode it is "
             "zero (or the EOGNet estimate). In gated mode, windows that the detector does not flag are returned unchanged.",
             width=7.0, wide=True)
    P.h2("Variational mode decomposition")
    P.para(f"Take one frontal channel x(t) of one window. VMD {c('vmd')} looks for K components u_{{k}}, each with a centre "
           "frequency ω_{k}, by solving", first=True)
    P.equation("min_{u,ω} Σ_{k} α‖∂_{t}[u_{k}^{A}(t) e^{−jω_{k}t}]‖² + ‖x − Σ_{k}u_{k}‖²")
    P.para("Here u_{k}^{A} = (δ(t) + j/(πt)) ∗ u_{k} is the analytic signal of component k, a version that carries its "
           "amplitude and phase. The first term measures how wide the frequency band of each component is, after "
           "shifting it to zero frequency. The second term measures how well the components add up to the signal. α sets "
           "how much a narrow band matters compared with a close fit. We use the vmdpy package "
           f"{c('vmdpy')} with uniform starting frequencies, no constant component, τ = 0 and tolerance 10^{{−6}}, on each "
           "channel divided by its RMS. The remainder r = x − Σ_{k} u_{k} is kept as an extra stream, so the K + 1 "
           "streams always add up exactly to the input. VMD is run on every window at inference, just as in training. "
           "It is a solver, not a learned layer. With K = 3 the components are sorted by centre frequency, and u_{1} is "
           "the slowest.")
    fig("rf_vmd_example", "VMD (K = 3, α = 500) of a contaminated Klados Fp1 window (fold-0 test recording "
             "8). The slowest component follows the true artifact x − s. The faster components carry brain rhythms.", width=3.4)
    P.h2("Auto-VMD v2: choosing K and α")
    P.para("We choose K and α on the 17 OSF training participants only. The EOG is used at design time, not at run "
           "time. First we compute a threshold: the average link between frontal EEG and EOG over every training trial "
           "and every observed frontal channel.", first=True)
    P.equation("τ = mean_{trials, channels} max(r_{H}, r_{V})")
    P.para(f"Here r_{{H}} (r_{{V}}) is the multiple correlation of the channel with HEOG (VEOG) at time shifts of up to ±5 "
           f"samples. This gives τ = {th['tau']:.3f} over {th['n']:,} trial-channels (plain Pearson correlation "
           f"{th['tau_plain']:.3f}; by condition: rest {th['tau_by_condition']['1']:.2f}, horizontal "
           f"{th['tau_by_condition']['2']:.2f}, vertical {th['tau_by_condition']['3']:.2f}, blink "
           f"{th['tau_by_condition']['4']:.2f}). Second, in each decomposition a component k counts as ocular when "
           "max(r_{kH}, r_{kV}) ≥ τ. Third, each setting is scored. Let E_{k} be the share of energy in component k. "
           "The capture C is the share of EOG-explained energy that falls in ocular components on eye trials. The false "
           "share F is the energy of calm EEG that is flagged as ocular on resting trials:")
    P.equation("C = Σ_{k∈eye} E_{k}r_{k}² / Σ_{k} E_{k}r_{k}²,   F = Σ_{k∈eye} E_{k}")
    P.equation("J = median(C) − mean(F)")
    P.para("Settings are excluded if VMD hit its iteration limit in more than 5 % of windows, or left more than 5 % of the "
           "energy in the remainder. We decomposed 20 training sessions (four trials per condition) with 22 settings "
           f"(K from 3 to 12, α from 500 to 4000). The rule selects K = {win['K']}, α = {win['alpha']} "
           "(@T:autovmd@, @F:rf_autovmd@).")
    P.h2("EOGNet: estimating the EOG from the EEG")
    P.para("EOGNet (@F:rf_networks@a) estimates the shape of the HEOG and VEOG from the EEG of the same window. Its input "
           "is the seven frontal channels with a mask that marks missing ones, two helper signals, and the twelve other "
           "channels with their mask. The first helper is the mean of the present frontal channels, which follows "
           "vertical movements and blinks. The second is F8 − F7, which follows sideways movements. A U-Net-style encoder "
           "(two convolution stages that halve the length, kernel 9) feeds a bidirectional LSTM "
           f"{c('unet', 'lstm')} with 96 units per direction. Two stages that double the length, with skip connections, "
           f"return the output to full length ({eog['params']:,} parameters). EOGNet is trained first, on the training "
           "windows of Klados and OSF, with the recorded EOG as target. The loss is (1 − correlation) + ½ L1 on signals "
           "scaled to unit RMS. We train for 30 epochs and keep the checkpoint with the best validation correlation. "
           "Then EOGNet is frozen. Its output is scaled to unit RMS. It gives the shape and timing of the eye signal, "
           "and the generator decides the size.", first=True)
    fig("rf_networks", "Networks of SuperFrontal GAN. (a) EOGNet. (b) Generator, shared over the seven frontal channels "
             "(slot = one-hot electrode code, spatial = 8 signals computed from all 19 channels). (c) Detector. (d) The five "
             "discriminators, used only in training.", width=7.0, wide=True)
    P.h2("The detector and the threshold θ")
    P.para("The detector (@F:rf_networks@c) decides whether a whole window contains an eye artifact. Three convolution "
           "blocks that halve the length (kernel 7, batch normalisation, GELU activation) look at the frontal channels, "
           f"the mask and the helper signals. They feed a bidirectional LSTM (64 units). Its outputs are averaged and "
           f"max-pooled into one score ({det['params']:,} parameters). Training uses binary cross-entropy on OSF "
           "training windows (rest = 0, eye trials = 1) and on Klados training windows (clean = 0, contaminated = 1 when "
           "the true artifact holds at least 5 % of the frontal energy). Windows are rescaled at random, and Fp1 and Fp2 "
           "are dropped at random so that Klados looks like OSF. We keep the checkpoint with the best validation AUROC "
           "(a score of how well eye windows are ranked above rest windows). The threshold θ is then chosen on the three "
           f"OSF validation participants by Youden's index {c('youden')} over a grid of 91 values from 0.05 to 0.95. "
           "The index is the true-positive rate minus the false-positive rate:", first=True)
    P.equation("θ = argmax_{t} [TPR(t) − FPR(t)]")
    P.para(f"For the final model θ = {det['theta']:.2f}. We fix θ before any test data is seen. The validation set is "
           "small, so the Youden curve is flat over a wide range and θ varies between training runs (0.26 and 0.88 in "
           "the two pilot folds). What matters is how often the detector fires, not θ itself (@T:eognet@).")
    P.h2("The generator")
    P.para(f"The generator (@F:rf_networks@b, {s1['params']:,} parameters) is a U-Net with a BiLSTM in the middle. It is "
           "applied to each frontal channel with the same weights. For channel c the input has 27 rows. These are the "
           "K + 1 = 4 VMD streams, the channel itself, the two helper signals, a one-hot code for the electrode, the two "
           "rows of the eye reference, a three-way flag (recorded, estimated, none) and eight spatial signals. The "
           "spatial signals are computed from all 19 channels with a 1 × 1 convolution. The network has two "
           "convolutions (kernel 9, 64 filters), two stages that halve the length (96 and 128 filters), a BiLSTM (96 "
           "per direction) at a quarter of the sampling rate, and two stages that double the length with skip "
           "connections. Three outputs together make up the artifact estimate:", first=True)
    P.equation("â = Σ_{k} m_{k}u_{k} + Σ_{a} β_{a}k_{a}e_{a} + 0.1 RMS(x) tanh h_{r}")
    P.para("Every term depends on time t, a is H or V, and the cleaned output is ŝ = x − â. The first term uses the gates "
           "m_{k}(t) = sigmoid(·), which lie between 0 and 1 and start almost closed (bias −4). In the second term, β_{a} "
           "is the joint least-squares fit of the eye reference e = (e_{H}, e_{V}) to the channel, which is the EOG "
           "regression solution. k_{a}(t) = 2 sigmoid(·), between 0 and 2, rescales it at each moment and starts at 1. "
           "With a recorded EOG the generator therefore starts as EOG regression. With no reference, e = 0 and this path "
           "is silent. The last term is a small correction limited to 10 % of the channel RMS. Missing channels (Fp1 and "
           "Fp2 on OSF) are masked in the input and in the output.")
    P.h2("The discriminators")
    P.para(f"Five discriminators with spectral normalisation {c('sn')} judge single-channel windows (@F:rf_networks@d). "
           f"Three multi-scale waveform judges D_{{wave}} {c('melgan')} look at the waveform at 200, 100 and 50 samples per "
           "second (by average pooling). Each is a stack of strided, grouped 1-D convolutions with LeakyReLU. A "
           "spectrogram judge D_{spec} looks at the log-magnitude short-time Fourier transform (STFT; 128-point Hann "
           "window, step 32) through 2-D convolutions. These four judges are unpaired. Their real examples are Klados "
           "clean windows and OSF resting windows. Their fake examples are generator outputs on Klados windows and OSF "
           "eye and resting windows. The fifth judge, D_{art}, is paired and is used only where clean EEG exists. It "
           "sees the contaminated input together with a removed part: (x, x − s) is real and (x, x − ŝ) is fake. It "
           "therefore judges whether the right thing was removed, not only whether the result looks clean. All judges use "
           "the hinge loss. Together they have 557 k parameters.", first=True)
    P.h2("The losses")
    P.para("The generator loss is a weighted sum of four groups: supervised, preservation, eye removal and adversarial "
           "terms (@F:rf_training@; weights in @T:settings@):", first=True)
    P.equation("L = L_{sup} + L_{SNR} + ½L_{art} + ½L_{band} + 2L_{HFD}")
    eq_cont("+ 5L_{idt} + 1.5L_{rest} + ½L_{keep} + L_{eog}")
    eq_cont("+ λ (L_{adv} + L_{fm})")
    P.bullets([
        "L_{sup}: L1 error plus a multi-resolution error on the log spectrogram between ŝ and the Klados clean EEG s "
        "(original and physics mixtures).",
        "L_{SNR} = log_{10}(Σ(ŝ − s)² / Σs²), which equals −SNR/10. It is the Klados score itself, averaged over the "
        "channels present.",
        "L_{art}: log-spectrogram error between the removed part x − ŝ and the true artifact x − s.",
        "L_{band}: absolute log band-power error over δ, θ, α, β and γ between ŝ and s.",
        f"L_{{HFD}}: absolute difference of the Higuchi fractal dimension {c('higuchi')}, a measure of how irregular a "
        "waveform is (k_{max} = 10), between ŝ and s on Klados and between ŝ and x on OSF resting windows.",
        "L_{idt} (identity): clean Klados EEG, split by VMD and passed through the generator, must come out unchanged "
        "(L1, weight 5).",
        "L_{rest}: on OSF resting windows ŝ must equal x (2 × L1 + ½ band-power error).",
        "L_{keep}: on OSF eye windows the α, β and γ power of ŝ must equal that of x, because eye artifacts lie below "
        "8 Hz.",
        "L_{eog}: on OSF eye windows, the ratio of the absolute covariance of ŝ with the trial's EOG to that of x. "
        "HEOG is used for horizontal trials and VEOG for vertical and blink trials, and vertical trials count twice. "
        "The EOG is used here as a training target only.",
        f"L_{{adv}} = −mean D(·) over the five judges. L_{{fm}} is the feature-matching loss {c('salimans')}, which compares "
        "the judges' internal features. λ = 0.05 is phased in linearly over epochs 2–12.",
    ])
    P.h2("Training")
    P.para("Each step draws 16 Klados windows (original and physics), 12 OSF eye windows and 8 OSF resting windows. Each "
           "window is scaled by a random factor between 0.7 and 1.4. Fp1 and Fp2 are dropped from half of the Klados "
           "windows. The source of the eye reference for each window is drawn with equal chance from recorded, estimated "
           "and none (modality dropout), so the EOG-free path is trained as much as the others. The generator uses Adam "
           f"(β = 0.5, 0.9) with a cosine learning-rate schedule {c('sgdr')} and gradient clipping at 5. The "
           "discriminators use Adam at 2 × 10^{−4}. Evaluation always uses an exponential moving average (EMA) of the "
           f"generator weights (decay 0.998) {c('ema')}. After every epoch the EMA model is scored on the Klados "
           "validation recordings and the OSF validation participants with a score fixed in advance. It is averaged over "
           "the three eye-reference sources:", first=True)
    P.equation("score = SNR/10 + (1 − RF) − 2 R_{rest}")
    P.para("Here SNR is measured on Klados validation, and RF (the share of eye covariance left) and the rest change "
           "R_{rest} on OSF validation. We keep two checkpoints per stage: the best score and the best validation SNR. "
           f"Training ran in stages on Kaggle GPUs (@F:rf_training@). Stage 1 ran for {len(s1['history'])} epochs at a "
           f"peak learning rate of 10^{{−3}} (best score at epoch {s1['best_epoch']}). Continuations then resumed from "
           "the previous best-SNR weights at a peak rate of 2 × 10^{−4}: "
           + ", ".join(f"{n} ({len(g['history'])} epochs, best score at epoch {g['best_epoch']})" for n, g in st[1:])
           + "."
           + f" The model reported as final ({FN}) is the best-SNR checkpoint of the last stage, {epochs} epochs in total. "
           "EOGNet and the detector are trained once, before the generator in stage 1, and reused unchanged.")
    fig("rf_training", "Losses and training schedule. Top: the four groups of generator losses. Bottom: "
             "training stages, the frozen EOGNet and detector, and the peak learning rate of each cosine cycle.", width=7.0,
             wide=True)
    LW = s1["weights"]
    tab("settings", "Training settings", ["Setting", "Value"],
            [["Window / sampling rate", "1,024 samples / 200 Hz"], ["VMD", f"K = {win['K']}, α = {win['alpha']}, tol 10⁻⁶"],
             ["Batch (Klados / OSF eye / OSF rest)", "16 / 12 / 8"], ["Steps per epoch", "120"],
             ["Loss weights sup, SNR, art, band", f"{LW['sup']}, {LW['snr']}, {LW['art']}, {LW['band']}"],
             ["Loss weights HFD, idt, rest, keep", f"{LW['hfd']}, {LW['idt']}, {LW['rest']}, {LW['keep']}"],
             ["Loss weights eog, fm; λ_adv", f"{LW['eog']}, {LW['fm']}; {s1['adv']}"],
             ["Generator / judge optimiser", "Adam (0.5, 0.9); cosine / 2 × 10⁻⁴"], ["EMA decay", "0.998"],
             ["Parameters: generator / EOGNet / Detector", f"{s1['params']:,} / {eog['params']:,} / {det['params']:,}"],
             ["Training time, stage 1 / later stages",
              f"{s1['seconds'] / 3600:.1f} h / " + " + ".join(f"{g['seconds'] / 3600:.1f}" for _, g in st[1:]) + " h"]],
            [1.85, 1.55])
    P.h2("Inference modes and gating")
    P.para("At run time the eye reference depends on what is available. In real mode it is the recorded HEOG and VEOG. "
           "In est mode it is the EOGNet estimate from the same window, which uses the EEG only. In none mode it is zero. "
           "The main claim of this report is the EEG-only setting, and both est and none use the EEG only. Each mode can "
           "run in always mode, where every window is corrected, or in gated mode. In gated mode the detector looks first, "
           "and windows with a score below θ are returned exactly unchanged. Always mode removes the most. Gated mode "
           "protects clean EEG. Section VIII discusses the trade-off.", first=True)
    P.h2("The non-frontal path: ASR")
    P.para(f"The twelve non-frontal channels are cleaned by ASR, using the asrpy package {c('asrpy')}. All 19 channels of "
           "a whole recording go into ASR, so the eye activity is part of what it measures. ASR is calibrated on the "
           "cleanest parts of the same recording. The non-frontal outputs are kept and cut into the same windows. The "
           "cutoff is k = 20 standard deviations, the value chosen on validation recordings in the companion ASR study. "
           "We report k = 10 and 30 for comparison. SuperFrontal GAN never changes the non-frontal channels.", first=True)

    # ================================================================== VI. Metrics
    P.h1("Metrics")
    P.para("On Klados the clean EEG s is known. We score the frontal channels, per channel first, then per window, then "
           "per recording. SNR compares the size of the clean EEG with the size of the error that is left, in dB. "
           "Higher is better. ΔSNR is the gain over the uncorrected input. RRMSE is the size of the error as a fraction "
           "of the size of the clean EEG. Lower is better.", first=True)
    P.equation("SNR = 10 log_{10}(Σs² / Σ(ŝ − s)²)")
    P.equation("ΔSNR = SNR − SNR_{in},   RRMSE = RMS(ŝ − s) / RMS(s)")
    P.para("Here SNR_{in} is the SNR of the uncorrected input. CC is the Pearson correlation of ŝ with s. Band error "
           "is |10 log_{10}(P_{ŝ}/P_{s})| for each frequency band (δ 0.5–4, θ 4–8, α 8–13, β 13–30, γ 30–40 Hz), and "
           "their mean. It shows whether each brain rhythm keeps its power. The Higuchi deviation |HFD(ŝ) − HFD(s)| "
           "shows whether the waveform keeps its irregularity. Physics SNR is the SNR on the physics-mixture copies of "
           "the test recordings. On OSF there is no clean EEG, so we score each participant first, with these measures:")
    P.bullets([
        "H / V / B leftover: the mean |r| (absolute correlation) between the output and the evaluation EOG. The HEOG is "
        "used on horizontal trials, and the VEOG on vertical and blink trials. Uncorrected values are 0.40 / 0.49 / 0.91. "
        "Lower is better.",
        "RF: Σ|cov(ŝ, e)| / Σ|cov(x, e)| over channels on eye trials. This is the fraction of the eye covariance that is left.",
        "Rest change: RMS(ŝ − x)/RMS(x) on resting trials. Lower means the resting EEG was changed less.",
        "Rest eye-correlation: max(|r_{H}|, |r_{V}|) on resting trials (uncorrected 0.459). It measures the slow eye drift "
        "that is present even at rest.",
        "Rest HFD change and rest 8–30 Hz change: |ΔHFD| and |Δ dB| of the α + β power on resting trials.",
    ])
    P.para("Clean-input change is RMS(ŝ − s)/RMS(s) when the input is the clean EEG. Paired comparisons use the Wilcoxon "
           f"signed-rank test over the {n_rec} recordings (Klados) or the 7 participants (OSF).")

    # ================================================================== VII. Results
    P.h1("Results")
    P.h2("Main comparison")
    F0f = (0,)
    def mrow(name, train, m, tag="always", ms="–"):
        fo = {} if m == "final" else dict(folds=F0f)
        ci = r.clean_input(m, "none", tag, folds=F0f) if m in ("cnn", "pilot") else r.clean_input(m, "none", tag)
        oo = lambda k: r.osf(m, k, "none", tag, folds=F0f)  # noqa: E731
        return [name, train, f(K(m, tag=tag, **fo)), f(ci[0], 2 if m in ("final", "pilot", "raw") else 1, True),
                f(oo("corr_H"), 3), f(oo("corr_V"), 3), f(oo("corr_B"), 3), f(oo("rest_change"), 3), ms]
    rows = [mrow("Uncorrected", "–", "raw")]
    rows += [mrow(n + " " + c(*cc), "no training", m, ms=f(r.ms(m), 0)) for (n, m), cc in
             zip(BL, [("jung", "iclabel"), ("vmegmetv",), ("vmd",), ("svmdfcm",)])]
    rows += [mrow("CNN-LSTM", "held out", "cnn"), mrow("SuperFrontal GAN, pilot", "held out", "pilot"),
             mrow("**SuperFrontal GAN, final**", "in-sample †", "final", ms=(f"{f(sf_ms, 0)} ᵃ" if W else "–")),
             mrow("SuperFrontal GAN, final, gated", "in-sample †", "final", tag="gated")]
    tab("main", "Main comparison of EEG-only methods (no EOG at run time), frontal channels",
            ["Method", "Klados status", "SNR dB", "Clean chg %", "H left", "V left", "B left", "Rest chg", "ms / window"], rows,
            [1.62, 0.78, 0.5, 0.58, 0.48, 0.48, 0.48, 0.55, 0.6], wide=True,
            note=f"Klados: the 11 fold-0 test recordings (input SNR {f(K('raw', **F0))} dB). “no training”: training-free method; "
                 "“held out”: fold-0 model that never saw these recordings; † in-sample, the final model was trained on all "
                 "53 recordings. Clean chg: change of clean EEG passed through the method. H/V/B left: |r| with the EOG on "
                 "the 7 held-out OSF participants (uncorrected 0.40 / 0.49 / 0.91). Rest chg: change of OSF resting trials. "
                 + (f"ᵃ Generator {f(net_ms, 0)} ms plus VMD {f(vmd_ms, 0)} ms (plain-VMD timing). " if W else "")
                 + "CPU run times, measured in separate runs.")
    P.para(f"@T:main@ and @F:rf_main@ put every EEG-only method side by side on the same windows and the same scorer. "
           f"On the fold-0 test recordings the training-free methods reach "
           f"{f(min(K(m, **F0) for _, m in BL))}–{f(max(K(m, **F0) for _, m in BL))} dB. The held-out models reach "
           f"{f(K('cnn', **F0))} dB (CNN-LSTM) and {f(K('pilot', **F0))} dB (SuperFrontal GAN pilot), and the final "
           f"SuperFrontal GAN reaches {f(fin['none'])} dB (in-sample). Each training-free method pays for its removal with "
           "the clean EEG. Plain VMD and SVMD + FCM drop the whole slow component, which leaves little eye signal on "
           f"sideways and vertical trials (H {f(O('vmd_plain', 'corr_H'), 3)}, V {f(O('vmd_plain', 'corr_V'), 3)} for "
           f"plain VMD) but changes clean EEG by {f(bl_ci['vmd_plain'], 0, True)} % and resting trials by "
           f"{f(O('vmd_plain', 'rest_change'), 0, True)} %. ICA + ICLabel changes clean EEG least among them "
           f"({f(bl_ci['ica_iclabel'], 0, True)} %) but removes almost no eye signal from 7 frontal channels (blink "
           f"leftover {f(O('ica_iclabel', 'corr_B'), 3)}). SuperFrontal GAN is the only method that removes the eye "
           f"signal (blink leftover {f(O('final', 'corr_B'), 3)}) and leaves clean EEG unchanged "
           f"({f(ci_f, 2, True)} % always, {f(ci_fg, 0, True)} % gated).", first=True)
    fig("rf_main", "Removal against damage for the EEG-only methods. (a) Klados SNR (fold-0 test recordings; "
        "† in-sample) against the change to clean EEG; the best place is top left. (b) Whole-head SNR (fold-0 test "
        "recordings, all 19 channels): uncorrected, ASR on the whole head, and the regional pipeline (SuperFrontal GAN "
        "at the front, ASR k = 20 at the back) with no, estimated and recorded EOG.", width=7.0, wide=True)
    P.h2("Auto-VMD v2")
    avt = av["table"]
    rows = []
    for k in dict.fromkeys(sorted(avt, key=lambda k: -avt[k]["J"])[:7] + ["4_2000", "8_2000"]):
        v = avt[k]; ok = v["cap_rate"] <= 0.05 and v["residual"] <= 0.05
        name = f"K = {v['K']}, α = {v['alpha']}" + (" (selected)" if k == f"{win['K']}_{win['alpha']}" else "")
        rows.append([("**" + name + "**") if "selected" in name else name, f(v["capture"], 3), f(v["false_rest"], 3),
                     f(v["J"], 3), f(100 * v["cap_rate"], 1), f(100 * v["residual"], 1) + ("" if ok else " †")])
    tab("autovmd", "Auto-VMD v2 on the OSF training participants", ["Setting", "Capture", "False", "J", "Cap %", "Rem. %"], rows,
            [1.2, 0.5, 0.45, 0.4, 0.4, 0.5], note="Capture: EOG-explained energy in ocular modes (eye trials). False: calm "
            "energy flagged as ocular (rest trials). Cap: share of windows at the VMD iteration cap. Rem.: median energy "
            "in the remainder. † excluded.")
    P.para(f"K = {win['K']}, α = {win['alpha']} has the highest score (J = {win['J']:.3f}). Its ocular components capture "
           f"{100 * win['capture']:.1f} % of the EOG-explained energy, against {100 * fac['capture']:.1f} % for "
           f"K = 3, α = 2000. The price is that it flags {100 * win['false_rest']:.1f} % of calm energy as ocular, "
           f"instead of {100 * fac['false_rest']:.1f} %. Its remainder is also smaller ({100 * win['residual']:.1f} % "
           f"against {100 * fac['residual']:.1f} %). A smaller α lets the slow component widen enough to hold the whole "
           "eye movement. A larger K spreads the eye activity over several narrow components, and none of them reaches τ. "
           "For K = 8 at α of 2000 or more, and for K = 10 and 12, no component is ocular (@F:rf_autovmd@).", first=True)
    fig("rf_autovmd", "Auto-VMD v2. (a) Score J for every (K, α); open markers are excluded settings. "
             "(b) Eye capture against brain cost; the ringed point is the selected setting.", width=7.0, wide=True)

    # ---------------------------------------------------------------- held-out Klados
    P.h2("Klados, held-out (2-fold pilot)")
    ref = r.kl_rec("pilot", "snr", "none")
    meth = [("Uncorrected", "raw", "none", "–"), ("EOG regression (oracle)*", "eog_reg", "none", "real"),
            ("VME-GMETV " + c("vmegmetv"), "vme_gmetv", "none", "no"), ("SVMD + FCM " + c("svmdfcm"), "svmd_fcm", "none", "no"),
            ("Plain VMD", "vmd_plain", "none", "no"), ("ICA + ICLabel", "ica_iclabel", "none", "no")]
    meth += [(f"CNN-LSTM ({ML[md]})", "cnn", md, md) for md in MODES]
    meth += [(f"**SuperFrontal GAN ({ML[md]})**" if md == "none" else f"SuperFrontal GAN ({ML[md]})", "pilot", md, md) for md in MODES]
    rows = []
    for name, m, md, _ in meth:
        p = None if (m == "pilot" and md == "none") or not r.has(m) else wilcoxon_p(ref, r.kl_rec(m, "snr", md))
        rows.append([name, f(K(m, md=md)), f(K(m, "dsnr", md)), f(K(m, "rrmse", md), 3), f(K(m, "cc", md), 3),
                     f(K(m, "band_mean", md)), f(K(m, "hfd_dev", md), 4), f(K(m, md=md, src="kphys")),
                     f(K(m, md=md, tag="gated")), pf(p)])
    tab("heldout", f"Klados test, frontal channels, held out ({n_rec} recordings of folds 0–1)",
            ["Method", "SNR dB", "ΔSNR", "RRMSE", "CC", "Band dB", "HFD dev.", "Phys. SNR", "Gated SNR", "p"], rows,
            [1.8, 0.55, 0.45, 0.58, 0.45, 0.55, 0.55, 0.55, 0.55, 0.5], wide=True,
            note="Mean over the same recordings for every method. * uses the true EOG; circular on Klados, shown as an "
                 "upper reference only. Phys.: physics-mixture copies of the "
                 "test recordings. Gated: Detector decides per window. p: Wilcoxon signed-rank test of SNR against SuperFrontal GAN "
                 "(no EOG) over recordings.")
    P.para(f"@T:heldout@ and @F:rf_klados@ compare the methods on the {n_rec} recordings that no trained model saw (input "
           f"SNR {f(raw_in)} dB). Without any eye reference, SuperFrontal GAN reaches {f(pil['none'])} dB (ΔSNR "
           f"{f(pil_d['none'])} dB). The CNN-LSTM trained on the same data reaches {f(K('cnn'))} dB (p {pf(p_cnn)}), and "
           f"VME-GMETV {f(K('vme_gmetv'))} dB (p {pf(p_vme)}). With the EEG-only EOGNet estimate SuperFrontal GAN reaches "
           f"{f(pil['est'])} dB. With the recorded EOG it reaches {f(pil['real'])} dB, close to EOG regression "
           f"({f(K('eog_reg'))} dB), which uses the very signals from which Klados was built. Band-power errors give "
           f"the same order: SuperFrontal GAN {f(K('pilot', 'band_mean'))} dB (no EOG) and "
           f"{f(K('pilot', 'band_mean', 'real'))} dB (recorded EOG), CNN-LSTM {f(K('cnn', 'band_mean'))} dB, VME-GMETV "
           f"{f(K('vme_gmetv', 'band_mean'))} dB, uncorrected {f(K('raw', 'band_mean'))} dB. The physics mixtures carry "
           f"sideways fields that Klados lacks. On them SuperFrontal GAN keeps {f(K('pilot', src='kphys'))} dB without "
           f"EOG, against {f(K('cnn', src='kphys'))} dB for the CNN-LSTM. The training-free methods stay between "
           f"{f(min(K(m) for _, m in BL))} and {f(max(K(m) for _, m in BL))} dB; the closest, {bl_name[best_bl]}, is "
           f"{f(pil_d['none'] - bl_d[best_bl], 1)} dB below SuperFrontal GAN without EOG.", first=True)
    P.para("**[Slot: five-fold cross-validation.]** The full training schedule is being cross-validated over all 53 "
           "Klados recordings in five grouped folds, which will give held-out SuperFrontal GAN and whole-head numbers "
           "for every recording. Until those results are added here, the two-fold pilot above is the held-out evidence.")
    fig("rf_klados", f"Klados test, held out ({n_rec} recordings). (a) SNR improvement over the input. (b) "
             "Mean band-power error over δ–γ (lower is better). Dashed: EOG regression with the true EOG (oracle).",
             width=7.0, wide=True)
    rows = []
    for name, m, md in [("Uncorrected", "raw", "none"), ("VME-GMETV", "vme_gmetv", "none"), ("CNN-LSTM, no EOG", "cnn", "none"),
                        ("SuperFrontal GAN, no EOG", "pilot", "none"), ("SuperFrontal GAN, est. EOG", "pilot", "est"),
                        ("SuperFrontal GAN, real EOG", "pilot", "real"), ("EOG regression*", "eog_reg", "none")]:
        rows.append([name] + [f(K(m, b, md)) for b in ("band_delta", "band_theta", "band_alpha", "band_beta", "band_gamma")])
    tab("bands", "Band-power error per band, held out (dB)", ["Method", "δ", "θ", "α", "β", "γ"], rows,
            [2.4, 0.6, 0.6, 0.6, 0.6, 0.6], wide=True, note="|10 log₁₀(P_out/P_clean)|, frontal channels, same recordings as "
            "@T:heldout@. * true EOG (oracle).")
    P.para("Most of the remaining error is in the δ and θ bands, which the eye artifact shares with the EEG. The α, β and "
           "γ bands are almost untouched by SuperFrontal GAN. This is what L_{keep} and the gating of the slow component "
           "are meant to achieve.")
    kin, kn, ke, kr = S[("klados", "input")], S[("klados", "none")], S[("klados", "est")], S[("klados", "real")]
    P.para(f"@F:rf_sig_klados@ shows one held-out Klados window (recording 8, fold 0, the window with the largest "
           f"artifact) on Fp1 and F8. The contaminated signal carries a large slow eye wave. Without EOG, SuperFrontal GAN "
           f"follows the clean truth closely, except at the largest swings (SNR on Fp1: {f(kin['Fp1'], 1)} → "
           f"{f(kn['Fp1'], 1)} dB; on F8: {f(kin['F8'], 1)} → {f(kn['F8'], 1)} dB). The EEG-only estimate improves this to "
           f"{f(ke['Fp1'], 1)} and {f(ke['F8'], 1)} dB, and the recorded EOG to {f(kr['Fp1'], 1)} and {f(kr['F8'], 1)} dB. "
           "The error traces show that the remaining error sits at the start and end of the eye movement, where the "
           "slow component changes fastest.")
    fig("rf_sig_klados", "Held-out Klados window (fold-0 test recording 8, pilot model) on Fp1 and F8. Top: contaminated "
        "input (red), clean truth (grey), SuperFrontal GAN without EOG (blue) and with the measured EOG (green, dashed). Bottom: "
        "error against the clean truth.", width=7.0, wide=True)

    # ---------------------------------------------------------------- final model on Klados
    P.h2(f"Klados, final model (in-sample)")
    rows = []
    for name, m, md, fo in ([("Uncorrected", "raw", "none", F0), ("EOG regression*", "eog_reg", "none", F0),
                             ("VME-GMETV", "vme_gmetv", "none", F0), ("Plain VMD", "vmd_plain", "none", F0),
                             ("SVMD + FCM", "svmd_fcm", "none", F0), ("ICA + ICLabel", "ica_iclabel", "none", F0),
                             ("CNN-LSTM, no EOG (held out)", "cnn", "none", F0),
                             ("SuperFrontal GAN pilot, no EOG (held out)", "pilot", "none", F0)]
                            + [(f"SuperFrontal GAN final, {ML[md]} †", "final", md, {}) for md in MODES]):
        ca, cw = (r.clean_input(m, md, folds=(0,)) if m in ("cnn", "pilot") else r.clean_input(m, md))
        rows.append([name, f(K(m, md=md, **fo)), f(K(m, "dsnr", md, **fo)), f(K(m, "rrmse", md, **fo), 3),
                     f(K(m, "cc", md, **fo), 3), f(K(m, "band_mean", md, **fo)), f(K(m, md=md, src="kphys", **fo)),
                     f(K(m, md=md, tag="gated", **fo)), f(ca, 2, True) + " / " + f(cw, 1, True)])
    tab("final", f"Klados fold-0 test recordings (11): final model {FN}, in-sample",
            ["Method", "SNR dB", "ΔSNR", "RRMSE", "CC", "Band dB", "Phys. SNR", "Gated SNR", "Clean-input % mean / worst"],
            rows, [1.9, 0.55, 0.45, 0.58, 0.45, 0.55, 0.55, 0.55, 0.95], wide=True,
            note="† in-sample: the final model was trained on all 53 Klados recordings, including these 11; the rows "
                 "marked held out are models that never saw them. * true EOG (oracle). Clean-input: relative change of "
                 "clean EEG passed through the pipeline (always mode).")
    P.para(f"On the fold-0 recordings (input SNR {f(fin_in)} dB) the final model reaches {f(fin['none'])} dB without EOG, "
           f"{f(fin['est'])} dB with the estimate and {f(fin['real'])} dB with the recorded EOG (CC "
           f"{f(K('final', 'cc', 'real'), 3)}). These numbers are in-sample and must not be compared with the held-out "
           f"rows. The pilot model never saw these recordings, and it reaches {f(K('pilot', **F0))} dB without EOG on the "
           f"same data. The gap between {f(fin['none'])} and {f(K('pilot', **F0))} dB has two causes mixed together: the "
           f"final model saw the recordings, and it trained {times_longer} times longer. The OSF results below separate the two, "
           "because the OSF test participants are held out from both models. The final model changes clean input by "
           f"{f(ci_f, 2, True)} % on average (worst window {f(ci_fw, 2, True)} %). This is also in-sample, because "
           f"L_{{idt}} saw this clean EEG. The held-out pilot changes clean input by {f(ci_p, 1, True)} % on average "
           f"(worst {f(ci_pw, 1, True)} %) in always mode and by {f(ci_pg, 2, True)} % (worst {f(ci_pgw, 1, True)} %) in "
           "gated mode.", first=True)

    # ---------------------------------------------------------------- OSF
    P.h2("OSF real eye movements (held out for every model)")
    rows = []
    osf_meth = ([("Uncorrected", "raw", "none"), ("EOG regression*", "eog_reg", "none"), ("VME-GMETV", "vme_gmetv", "none"),
                 ("SVMD + FCM", "svmd_fcm", "none"), ("Plain VMD", "vmd_plain", "none"), ("ICA + ICLabel", "ica_iclabel", "none")]
                + [(f"CNN-LSTM, {ML[md]}", "cnn", md) for md in MODES]
                + [(f"SuperFrontal GAN pilot, {ML[md]}", "pilot", md) for md in MODES]
                + [(f"**SuperFrontal GAN final, {ML[md]}**" if md == "none" else f"SuperFrontal GAN final, {ML[md]}", "final", md) for md in MODES])
    for name, m, md in osf_meth:
        rows.append([name, f(O(m, "corr_H", md), 3), f(O(m, "corr_V", md), 3), f(O(m, "corr_B", md), 3), f(O(m, "rf", md), 3),
                     f(O(m, "rest_change", md), 3), f(O(m, "rest_corr_max", md), 3), f(O(m, "rest_hfd", md), 4),
                     f(O(m, "rest_ab_db", md), 3)])
    tab("osf", "OSF test participants (7), frontal channels, always mode",
            ["Method", "H left", "V left", "B left", "RF", "Rest chg", "Rest |r|", "Rest HFD", "Rest 8–30 dB"], rows,
            [1.75, 0.55, 0.55, 0.55, 0.5, 0.6, 0.6, 0.6, 0.7], wide=True,
            note="H/V/B left: mean |r| of the output with the evaluation EOG on horizontal, vertical and blink trials. RF: "
                 "eye covariance left. Rest: change, max |r| with EOG, Higuchi change and α+β power change on rest trials. "
                 "* true EOG (oracle). Pilot rows: mean of the fold-0 and fold-1 models; "
                 "CNN-LSTM: folds 0–1.")
    P.para(f"OSF is real EEG from seven participants whom none of the models saw. SuperFrontal GAN gets no EOG in its main "
           f"mode. The final model reduces the horizontal leftover from {f(O('raw', 'corr_H'), 3)} to "
           f"{f(O('final', 'corr_H'), 3)}, the vertical leftover from {f(O('raw', 'corr_V'), 3)} to "
           f"{f(O('final', 'corr_V'), 3)} and the blink leftover from {f(O('raw', 'corr_B'), 3)} to "
           f"{f(O('final', 'corr_B'), 3)}. It removes {f(1 - O('final', 'rf'), 0, True)} % of the eye covariance (RF "
           f"{f(O('final', 'rf'), 3)}). Sideways movements matter most for this work. Without any EOG their leftover is "
           f"{f(O('final', 'corr_H'), 3)}, close to the {f(O('eog_reg', 'corr_H'), 3)} of EOG regression with the true "
           f"EOG. For blinks, SuperFrontal GAN ({f(O('final', 'corr_B'), 3)}) is far below the CNN-LSTM "
           f"({f(O('cnn', 'corr_B'), 3)}) and VME-GMETV ({f(O('vme_gmetv', 'corr_B'), 3)}). Vertical movements are the "
           f"hardest case for every EEG-only method ({f(O('final', 'corr_V'), 3)} left), because their slow, symmetric "
           "field looks like slow brain activity at the front. On resting trials the final model changes the signal by "
           f"{f(O('final', 'rest_change'), 1, True)} %, against {f(O('vme_gmetv', 'rest_change'), 1, True)} % for VME-GMETV "
           f"and {f(O('eog_reg', 'rest_change'), 1, True)} % for EOG regression. Part of this change is real eye drift "
           f"during rest: the correlation of resting trials with the EOG falls from {f(O('raw', 'rest_corr_max'), 3)} to "
           f"{f(O('final', 'rest_corr_max'), 3)}. The α+β power of resting trials changes by only "
           f"{f(O('final', 'rest_ab_db'), 3)} dB.", first=True)
    fig("rf_osf", "OSF test participants (held out), no EOG at inference. (a) Eye signal left on "
             "horizontal, vertical and blink trials. (b) Change to rest trials and their remaining correlation with the "
             "EOG. * true EOG (oracle).", width=7.0, wide=True)

    P.h2("Signals before and after (held out)")
    h7, h8, v7, v8 = S[("osf_H", "F7")], S[("osf_H", "F8")], S[("osf_V", "F7")], S[("osf_V", "F8")]
    b7, b8, r7, r8 = S[("osf_B", "F7")], S[("osf_B", "F8")], S[("osf_rest", "F7")], S[("osf_rest", "F8")]
    P.para("The numbers above are averages. @F:rf_sig_osf@ shows what they mean on single trials. For each kind of eye "
           "event it shows one OSF test window, the middle window of that condition in the test set, chosen before we "
           "looked at the outputs. We plot F7 and F8, the pair that carries sideways movements with opposite signs (OSF "
           "has no Fp1 and Fp2). The model is the held-out pilot (fold 0), so neither the participants nor the windows were "
           "seen in training. Red is the input, blue the output without EOG and purple the output with the EEG-only "
           "EOGNet estimate. Yellow marks where SuperFrontal GAN removed signal. The green trace below is the recorded EOG, "
           "shown for reference only.", first=True)
    P.bullets([
        f"Horizontal: the steps of the glance and the large swing near the end are removed on both sides. The correlation "
        f"with the HEOG falls from {f(h7['before'])} to {f(h7['none'])} on F7 and from {f(h8['before'])} to "
        f"{f(h8['none'])} on F8, without any EOG input. The removed parts are the slow swings that follow the HEOG.",
        f"Vertical: this window contains a small vertical movement, and the EEG-only model leaves it in place (output "
        f"equal to input, |r| {f(v7['before'])} and {f(v8['before'])}, unchanged). With the recorded EOG the same weights "
        f"lower F8 to {f(v8['real'])}. This is the known weak case of EOG-free correction.",
        f"Blink: every blink is found and its peak is cut by more than half without EOG (|r| {f(b7['before'])} → "
        f"{f(b7['none'])} on F7). With the EOGNet estimate the blinks almost disappear (|r| {f(b7['est'])} on F7 and "
        f"{f(b8['est'])} on F8). The slow baseline drift is removed as well.",
        f"Rest: nothing is removed (largest change {f(max(r7['removed'], r8['removed']), 2)} µV), so the resting EEG passes "
        "through unchanged.",
    ])
    fig("rf_sig_osf", "Held-out OSF test windows on F7 and F8 for each artifact type (pilot fold-0 model). Red: input; "
        "blue: SuperFrontal GAN without EOG; purple: SuperFrontal GAN with the EEG-only EOG estimate; yellow: segments where SuperFrontal GAN removed "
        "signal (no EOG); green: measured EOG (reference only, not an input). |r|: correlation with the EOG before and "
        "after.", width=7.0, wide=True)
    P.para(f"@F:rf_sig_compare@ puts the CNN-LSTM baseline on the same windows. On this horizontal window both remove "
           f"the glance, and the CNN-LSTM removes slightly more (F8 |r| {f(h8['cnn'])} against {f(h8['none'])} for "
           f"SuperFrontal GAN). On the blink window both cut the blink peaks, and SuperFrontal GAN also removes more of "
           f"the slow drift (F7 |r| {f(b7['cnn'])} against {f(b7['none'])}). Single windows vary. @F:rf_participants@ "
           "shows that the averages hold for every participant. For all seven, the final model brings the horizontal and "
           "blink correlation close to zero without EOG. The vertical correlation drops for every participant but is not "
           "removed.", first=True)
    fig("rf_sig_compare", "SuperFrontal GAN and the CNN-LSTM baseline on the same held-out OSF windows, both without EOG.",
        width=7.0, wide=True)
    fig("rf_participants", "Eye signal left per OSF test participant (held out), without EOG at inference: uncorrected "
        "(red), CNN-LSTM (orange, folds 0–1) and the final SuperFrontal GAN (blue).", width=7.0, wide=True)

    # ---------------------------------------------------------------- gating
    P.h2("Always against gated correction")
    rows = []
    for md in MODES:
        for tag in ("always", "gated"):
            ca, cw = r.clean_input("final", md, tag)
            rows.append([f"{ML[md]}, {tag}" if tag == "always" else f"   gated", f(K("final", md=md, tag=tag)),
                         f(K("final", md=md, src="kphys", tag=tag)), f(O("final", "corr_H", md, tag), 3),
                         f(O("final", "corr_V", md, tag), 3), f(O("final", "corr_B", md, tag), 3), f(O("final", "rf", md, tag), 3),
                         f(O("final", "rest_change", md, tag), 3), f(O("final", "rest_corr_max", md, tag), 3), f(cw, 2, True)])
    tab("gating", f"Final model {FN}: always and gated", ["Mode", "Klados dB†", "Phys. dB†", "H left", "V left", "B left", "RF",
                                                     "Rest chg", "Rest |r|", "Clean worst %†"], rows,
            [1.3, 0.62, 0.6, 0.55, 0.55, 0.55, 0.5, 0.6, 0.6, 0.75], wide=True,
            note="† Klados columns are in-sample for the final model. OSF columns are held out.")
    P.para(f"The detector fires on {f(det['osf_test']['fire_rate']['rest'], 1, True)} % of OSF test resting windows, on "
           f"{f(det['osf_test']['fire_rate']['H'], 0, True)} % of horizontal windows, {f(det['osf_test']['fire_rate']['V'], 0, True)} % "
           f"of vertical windows and {f(det['osf_test']['fire_rate']['B'], 0, True)} % of blink windows. On clean Klados "
           f"windows it fires on {f(det['klados_test']['fire_clean'], 0, True)} %. Gating therefore cuts the rest change "
           f"without EOG from {f(O('final', 'rest_change'), 1, True)} % to {f(O('final', 'rest_change', tag='gated'), 1, True)} % "
           f"and makes the clean-input change exactly zero. The horizontal leftover hardly moves "
           f"({f(O('final', 'corr_H'), 3)} → {f(O('final', 'corr_H', tag='gated'), 3)}). The cost falls on the eye events "
           f"that the detector misses: the vertical leftover rises to {f(O('final', 'corr_V', tag='gated'), 3)} and the "
           f"blink leftover to {f(O('final', 'corr_B', tag='gated'), 3)}. @F:rf_gating@ shows the trade-off. Each arrow "
           "goes from always to gated, toward better protection of the EEG and more eye signal left.", first=True)
    fig("rf_gating", "Removal against preservation on OSF (held out). Filled: always; open: gated; arrows "
             "connect the two for each eye-reference source.", width=3.4)

    P.h2("Neural preservation of resting EEG")
    pa = r.osf_part("final", "rest_change", "none"); pg = r.osf_part("final", "rest_change", "none", "gated")
    worst = max(pa, key=pa.get)
    P.para(f"@F:rf_sig_rest@ looks at resting EEG directly. On the held-out resting window of @F:rf_sig_osf@, the output "
           f"of the pilot model differs from the input by at most {f(max(r7['removed'], r8['removed']), 2)} µV. The "
           "spectra before and after lie on top of each other over the whole 0.5–40 Hz range, including the α and β "
           "bands. Across participants, the final model in always mode changes resting trials by between "
           f"{f(min(pa.values()), 0, True)} % and {f(max(pa.values()), 0, True)} %. The largest change is for {worst}, whose "
           f"resting trials carry the strongest eye drift (resting |r| with the EOG {f(r.osf_part('final', 'rest_raw_max')[worst])} "
           f"before and {f(r.osf_part('final', 'rest_corr_max')[worst])} after). Most of that change is therefore eye "
           f"signal that was removed. With the detector gate the change falls to at most {f(max(pg.values()), 0, True)} %. "
           f"The α+β change is only {f(O('final', 'rest_ab_db'), 3)} dB in always mode. Together these results show "
           "that what SuperFrontal GAN takes from resting EEG is slow eye drift, not brain rhythm.", first=True)
    fig("rf_sig_rest", "Resting EEG before and after. (a) Held-out OSF rest window on F7 and F8 (pilot model): input "
        "(thick, light red) and output without EOG (blue). (b) Mean spectrum of the five recorded frontal channels of "
        "that window before and after. (c) Rest-trial change per OSF test participant for the final model, always and "
        "gated.", width=7.0, wide=True)

    # ---------------------------------------------------------------- pilot vs final
    P.h2("Pilot against final model")
    rows = []
    for md in MODES:
        rows.append([ML[md], f(pil[md]), f(fin[md]) + " †", f(O("pilot", "corr_H", md), 3) + " / " + f(O("final", "corr_H", md), 3),
                     f(O("pilot", "corr_B", md), 3) + " / " + f(O("final", "corr_B", md), 3),
                     f(O("pilot", "rest_change", md), 3) + " / " + f(O("final", "rest_change", md), 3)])
    tab("pilot", "2-fold pilot (50 ep) against final model", ["Eye ref.", "Pilot dB", "Final dB", "H left P/F", "B left P/F",
                                                         "Rest P/F"], rows, [0.75, 0.48, 0.55, 0.62, 0.62, 0.55],
            note=f"Pilot Klados: held out, {n_rec} recordings. Final Klados: † in-sample, fold-0 recordings. OSF: both held "
                 "out, same 7 participants.")
    P.para(f"The OSF test participants are unseen by both models, so the OSF columns compare them fairly. The final "
           f"model removes much more blink signal without EOG ({f(O('pilot', 'corr_B'), 3)} → {f(O('final', 'corr_B'), 3)}) "
           f"and keeps the horizontal leftover low ({f(O('pilot', 'corr_H'), 3)} → {f(O('final', 'corr_H'), 3)}). Its "
           f"rest change grows from {f(O('pilot', 'rest_change'), 3)} to {f(O('final', 'rest_change'), 3)}. Longer "
           "training made the correction more aggressive, and gating offsets this.", first=True)

    # ---------------------------------------------------------------- EOGNet & Detector
    P.h2("EOGNet and Detector")
    rows = []
    for name, d_, e_ in [(f"Pilot fold {k}", r.pilot_det[k], r.pilot_eog[k]) for k in PILOT_FOLDS] + [(f"Final ({FN})", det, eog)]:
        rows.append([name, f(e_["klados_test"][0], 3) + " / " + f(e_["klados_test"][1], 3),
                     f(e_["osf_test"][0], 3) + " / " + f(e_["osf_test"][1], 3), f(d_["theta"], 2), f(d_["osf_test"]["auroc"], 3),
                     f(d_["osf_test"]["balanced_acc"], 3), f(d_["klados_test"]["fire_contaminated"], 2) + " / " +
                     f(d_["klados_test"]["fire_clean"], 2)])
    tab("eognet", "EOGNet correlation with the true EOG and Detector quality",
            ["Model", "EOGNet Klados H / V", "EOGNet OSF H / V", "θ", "OSF AUROC", "OSF bal. acc.", "Klados fire cont. / clean"],
            rows, [1.3, 1.0, 1.0, 0.4, 0.65, 0.7, 1.0], wide=True,
            note="Test data. EOGNet and Klados Detector numbers of the final model are in-sample on Klados; OSF numbers are "
                 "held out for all models.")
    P.para(f"EOGNet recovers the shape of the eye signal from the EEG alone. On held-out OSF participants its correlation "
           f"with the recorded HEOG is {f(eog['osf_test'][0], 3)} and with the VEOG {f(eog['osf_test'][1], 3)}, even "
           f"without Fp1 and Fp2 (in-sample Klados: {f(eog['klados_test'][0], 3)} / {f(eog['klados_test'][1], 3)}; "
           f"held-out pilot on Klados: {f(r.pilot_eog[0]['klados_test'][0], 3)} / {f(r.pilot_eog[0]['klados_test'][1], 3)}). "
           "Sideways movements are estimated as well as vertical ones, because F8 − F7 is a strong cue. On unseen "
           f"participants the detector separates eye trials from resting trials with AUROC {f(det['osf_test']['auroc'], 3)} "
           "(1 is perfect, 0.5 is chance).", first=True)
    fig("rf_gates", "Mean generator gate per VMD stream on OSF test windows (final model, no EOG). The "
             "generator opens the slowest mode for eye events and keeps it nearly closed at rest; the faster modes and the "
             "remainder stay closed.", width=3.4)
    g = r.gates("none")
    P.para(f"@F:rf_gates@ shows what the generator does without EOG. The slowest component is let through at "
           f"{f(g['rest'][0], 2)} on resting windows, {f(g['H'][0], 2)} on horizontal, {f(g['V'][0], 2)} on vertical and "
           f"{f(g['B'][0], 2)} on blink windows (0 is closed, 1 is fully open). The second component opens slightly for "
           f"blinks ({f(g['B'][1], 2)}), because their sharp edges reach above 4 Hz. The component with the faster brain "
           "rhythms and the remainder stay closed. The removal is therefore concentrated in the frequency band and the "
           "time where the eye artifact lies.")

    # ---------------------------------------------------------------- regions / whole head
    P.h2("Non-frontal region and whole head")
    a2 = r.asr["part2_12ch"]
    rows = [[x[0], x[1], f(x[2]), f"{x[3]:+.2f}", f(x[6], 3), f(x[7], 4)] for x in a2["test_paper_setting"]]
    tab("asr", "ASR family on the 12 non-frontal channels (companion study)", ["Method", "Cutoff", "SNR dB", "ΔSNR", "RMSE µV", "CC"],
            rows, [1.35, 0.5, 0.45, 0.45, 0.5, 0.45],
            note=f"11 Klados test recordings × 12 channels (random 31/11/11 split of the companion study, not the grouped "
                 f"folds). EOG-to-EEG ratio on these channels: {a2['eog_to_eeg_db']} dB. With cutoffs tuned on validation "
                 "every ASR variant chose k = 80–120, i.e. no correction.")
    P.para(f"At the back of the head the eye signal is {abs(a2['eog_to_eeg_db']):.0f} dB below the EEG. Standard ASR and "
           "rASR at k = 20 change the non-frontal SNR by +0.04 and +0.03 dB. Every more aggressive variant lowers it, by "
           "0.5 dB for E-ASR and up to 13.8 dB for ASR-GEV. When the cutoff is tuned on validation recordings, every "
           "variant chooses no correction at all. This is the evidence for the regional design. At the back the best a "
           "method can do is leave the EEG alone, and standard ASR at k = 20 does that while still catching rare large "
           "bursts. @F:rf_regions@ shows the same by region.", first=True)
    if r.wh:
        regs = ["frontal", "central", "temporal", "parietal", "occipital", "non-frontal", "whole"]
        keep = [("Uncorrected", "raw"),
                ("ASR (k = 20) on all 19 channels", "ASR k=20 whole head (all 19 ch)"),
                ("ASR (k = 15) on all 19 channels", "ASR k=15 whole head (all 19 ch)"),
                ("Uncorrected front + ASR (k = 20) back", "raw front + ASR k=20 back"),
                ("SuperFrontal GAN (no EOG), back unchanged", "SF-GAN [none] + back unchanged"),
                ("**SuperFrontal GAN (no EOG) + ASR (k = 20) back**", "SF-GAN [none] + ASR k=20 back"),
                ("SuperFrontal GAN (no EOG) + ASR (k = 10) back", "SF-GAN [none] + ASR k=10 back"),
                ("SuperFrontal GAN (no EOG) + ASR (k = 30) back", "SF-GAN [none] + ASR k=30 back"),
                ("SuperFrontal GAN (est. EOG) + ASR (k = 20) back", "SF-GAN [est] + ASR k=20 back"),
                ("SuperFrontal GAN (real EOG) + ASR (k = 20) back", "SF-GAN [real] + ASR k=20 back")]
        rows = [[lab] + [f(W[k][g]["snr"]) for g in regs] for lab, k in keep]
        tab("wholehead", "Whole head on Klados fold-0 test recordings: SNR (dB) per region",
                ["Configuration", "Frontal", "Central", "Temporal", "Parietal", "Occipital", "Non-front.", "Whole"], rows,
                [2.6, 0.6, 0.6, 0.65, 0.65, 0.65, 0.7, 0.55], wide=True,
                note=f"{len(r.wh['recordings'])} recordings ({r.wh['windows']} windows), in-sample for SuperFrontal GAN; ASR "
                     "has no training. ASR is asrpy on the whole 19-channel recording, calibrated per recording. The "
                     f"cutoff k = {r.wh['k_val']:.0f} was chosen on {len(r.wh['val']['recordings'])} validation recordings "
                     "by the whole-head SNR of the regional pipeline; k = 10, 15 and 30 are a sensitivity check. "
                     "Window-level means.")
        d = lambda g: wh_n[g]["snr"] - W["SF-GAN [none] + back unchanged"][g]["snr"]  # noqa: E731
        vbest = max((10, 15, 20, 30), key=lambda k: r.wh["val"]["rows"][f"ASR k={k} whole head (all 19 ch)"]["whole"]["snr"])
        P.para(f"@T:wholehead@ compares the regional design with ASR applied to the whole head, on all 19 channels of the "
               f"fold-0 test recordings. Whole-head ASR at k = 20 raises the whole-head SNR from "
               f"{f(wh_raw['whole']['snr'])} to {f(wh_asr['whole']['snr'])} dB, but reaches only "
               f"{f(wh_asr['frontal']['snr'])} dB at the front. There the eye artifact is too large and too frequent for a "
               "method built to repair rare bursts. The regional pipeline, SuperFrontal GAN without EOG at the front and "
               f"the same ASR at the back, reaches {f(wh_n['frontal']['snr'])} dB at the front and "
               f"{f(wh_n['whole']['snr'])} dB over the whole head: "
               f"{f(wh_n['whole']['snr'] - wh_asr['whole']['snr'], 1)} dB above whole-head ASR overall and "
               f"{f(wh_n['frontal']['snr'] - wh_asr['frontal']['snr'], 1)} dB at the front, with no EOG. With the "
               f"EEG-only EOG estimate it reaches {f(wh_e['whole']['snr'])} dB, and with the recorded EOG "
               f"{f(wh_r['whole']['snr'])} dB. The result does not depend on the ASR cutoff. Whole-head ASR's own best "
               f"cutoff on the validation recordings is k = {vbest}, and between k = 10 and 30 its whole-head SNR on test "
               f"stays between {f(min(wh_asr_all))} and {f(max(wh_asr_all))} dB.", first=True)
        P.para(f"At the back, ASR at k = 20 helps the central ({d('central'):+.1f} dB) and temporal ({d('temporal'):+.1f} dB) "
               f"regions and costs the occipital region {abs(d('occipital')):.1f} dB, where the eye signal is weakest. "
               f"Passed clean EEG, ASR at k = 20 changes the frontal channels by {f(wh_ci['ASR k=20 front'], 0, True)} % "
               f"and the back by {f(wh_ci['ASR k=20 back'], 0, True)} % (k = 10: {f(wh_ci['ASR k=10 back'], 0, True)} %; "
               f"k = 30: {f(wh_ci['ASR k=30 back'], 0, True)} % at the back). SuperFrontal GAN changes clean frontal EEG by "
               f"{f(ci_f, 2, True)} %. ASR needs about {asr_s:.1f} s per recording on a CPU.")
    else:
        tab("wholehead", "Whole head on Klados fold-0 test recordings: SNR (dB) per region",
                ["Configuration", "Frontal", "Central", "Temporal", "Parietal", "Occipital", "Non-front.", "Whole"],
                [[n] + ["pending"] * 7 for n in ["Uncorrected", "Uncorrected front + ASR k = 20 back",
                                                 "SuperFrontal GAN (no EOG) + back unchanged", "SuperFrontal GAN (no EOG) + ASR k = 20 back",
                                                 "SuperFrontal GAN (no EOG) + ASR k = 10 / 30 back"]],
                [2.6, 0.6, 0.6, 0.65, 0.65, 0.65, 0.7, 0.55], wide=True,
                note="Filled from wholehead.json (SuperFrontal GAN front + asrpy ASR back, all 19 channels scored by region) when the "
                     "run is available; re-run build_final_report.py --wholehead wholehead.json.")
        P.para("The whole-head evaluation on the grouped folds (SuperFrontal GAN at the front with ASR at k = 10, 20 and 30 at the "
               "back, all 19 channels scored by region) is running; until it is available, @F:rf_regions@ shows the "
               "per-region evidence from the companion study.", first=True)
    fig("rf_regions", "SNR per scalp region. " + (
        "All 19 channels of the Klados fold-0 test recordings, final model in-sample at the front." if r.wh else
        "Non-frontal regions in the companion ASR study: ASR and rASR leave each region unchanged, more aggressive "
        "variants lower it."), width=7.0, wide=True)

    # ---------------------------------------------------------------- curves
    P.h2("Training curves")
    hist, starts = r.history()
    P.para(f"@F:rf_curves@ follows the final model over its {epochs} epochs. The Klados validation SNR (in-sample for the "
           f"final model) rises quickly in the first 50 epochs and then slowly with each restart of the learning rate. "
           f"Without EOG it goes from {f(hist[49]['none_snr'])} dB at epoch 50 to {f(hist[-1]['none_snr'])} dB at the last "
           f"epoch, and with the recorded EOG from {f(hist[49]['real_snr'])} to {f(hist[-1]['real_snr'])} dB. On the "
           f"held-out OSF validation participants, the eye covariance left (RF) settles by epoch 50 (no EOG: "
           f"{f(hist[49]['none_rf'], 3)} at epoch 50 and {f(hist[-1]['none_rf'], 3)} at the end), while the rest change "
           f"creeps up ({f(hist[49]['none_rest'], 3)} → {f(hist[-1]['none_rest'], 3)}). The later continuations "
           "therefore mostly improve the fit to Klados, while the behaviour on real data was already set. The score, "
           "which counts the rest change twice, flattens accordingly.", first=True)
    fig("rf_curves", "Training of the final model (EMA weights, after every epoch). (a) Klados validation SNR "
             "(in-sample for this model). (b) OSF validation participants (held out): RF (solid) and rest change (dotted); "
             "colour = eye-reference source. (c) Peak learning rate of each stage. Dash-dot lines: stage restarts.",
             width=7.0, wide=True)

    # ================================================================== VIII. Discussion of metrics
    P.h1("Discussion of the metrics")
    P.h2("What each metric says")
    tab("metrics", "Metrics, what they measure and how we weigh them",
            ["Metric", "Measures", "Ideal", "Weight"],
            [["SNR, ΔSNR, RRMSE", "distance to clean EEG", "high / low", "primary (Klados)"],
             ["CC", "shape agreement", "1", "secondary"],
             ["Band error δ–γ", "spectral preservation", "0", "primary"],
             ["Higuchi deviation", "waveform complexity", "0", "secondary"],
             ["Physics SNR", "lateral fields", "high", "secondary"],
             ["H / V / B leftover", "eye left, real EEG", "0", "primary (OSF)"],
             ["RF", "eye covariance left", "0", "secondary"],
             ["Rest change", "change to calm EEG", "small", "primary"],
             ["Rest eye-corr.", "eye drift at rest", "low", "secondary"],
             ["Clean-input change", "damage to clean EEG", "0", "primary"]],
            [0.95, 1.05, 0.55, 0.85])
    P.para("No single metric is enough. Klados SNR measures how close the output is to the clean EEG, but only under one "
           "artificial, symmetric mixing. OSF leftover measures how much eye signal is left in real EEG, but not what was "
           "lost with it. Rest change and clean-input change measure what was lost, but not what was removed. A method "
           "that returns its input unchanged scores perfectly on preservation and fails on removal. Plain VMD shows the "
           f"opposite: dropping the slowest component leaves little eye signal on OSF (H {f(O('vmd_plain', 'corr_H'), 3)}) "
           f"but changes clean EEG by {f(bl_ci['vmd_plain'], 0, True)} %. EOG regression scores "
           "almost perfectly on OSF leftover, because it subtracts the EOG by construction, and fails on preservation "
           f"(it changes resting trials by {f(O('eog_reg', 'rest_change'), 1, True)} %). We therefore read the metrics in "
           "pairs, removal against preservation. We treat held-out Klados ΔSNR, OSF leftover, rest change and "
           "clean-input change as primary.", first=True)
    P.h2("Why 10–18 dB and not 30–60 dB")
    P.para(f"Our SNR compares the power of the clean EEG with the power of the error left, on every frontal channel and "
           f"every window, including windows with little artifact. It is averaged in dB over channels and recordings. An "
           f"SNR of 10 dB means that the error left is about 32 % of the EEG amplitude (RRMSE "
           f"{f(K('pilot', 'rrmse'), 2)} for the held-out pilot without EOG). 18 dB means about 13 %. Papers often report "
           f"30–60 dB. Those numbers usually come from a different setting: single-channel synthetic mixtures at a chosen "
           f"input SNR {c('denoisenet')}, scored only on contaminated segments, sometimes as an improvement over a very "
           "low input, or with the artifact model known to the method. On our protocol, even EOG regression with the "
           f"exact EOG from which Klados was built reaches only {f(K('eog_reg'))} dB. The reason is that the EOG "
           "channels also contain brain activity, which regression then removes. Values far above this ceiling on Klados "
           "would point to leakage of the clean reference, not to better cleaning. Comparisons should use ΔSNR on "
           "identical recordings, which is what @T:heldout@ reports.", first=True)
    P.h2("Why correlation leftover, rest change and clean input matter")
    P.para("Real EEG has no clean reference. On OSF the only direct evidence of removal is how much of the output still "
           "follows the EOG. Correlation does not depend on scale and is computed for each condition, so it shows "
           "separately whether sideways movements, vertical movements and blinks were removed. RF adds the amplitude. A "
           "method can lower the correlation just by distorting the signal, so every leftover number must be read "
           "together with the rest change. The rest change is an upper bound on damage, not damage itself. OSF resting "
           "trials contain slow eye drift (resting correlation with the EOG "
           f"{f(O('raw', 'rest_corr_max'), 3)}), and removing it is correct. The clean-input test removes this "
           "ambiguity. The input contains no artifact, so any change is damage. A cleaner that runs on every window of a "
           "long recording must pass this test.", first=True)
    P.h2("How gating trades removal for preservation")
    P.para("Gating moves the decision about whether to correct from the generator to the detector. When the detector is "
           "right, gating costs nothing: clean windows pass unchanged and eye windows are corrected as before. Its errors "
           f"have two costs. False alarms on resting windows ({f(det['osf_test']['fire_rate']['rest'], 1, True)} %) are "
           "corrected unnecessarily, and missed eye windows are not corrected at all. Vertical movements are missed most "
           f"often (the detector fires on {f(det['osf_test']['fire_rate']['V'], 0, True)} % of them), which is why the "
           "vertical leftover is the largest cost of gating. Always mode is the better choice when artifacts are frequent "
           "and removal matters most, for example in frontal ERP analysis. Gated mode is better when long stretches of "
           "clean EEG must not be touched, for example in spectral or connectivity analysis. Lowering θ moves gated mode "
           "toward always mode.", first=True)
    P.h2("Why in-sample and held-out differ")
    P.para(f"The final model's Klados SNR ({f(fin['none'])} dB without EOG) is higher than the held-out pilot's "
           f"({f(pil['none'])} dB on folds 0–1, {f(K('pilot', **F0))} dB on fold 0 alone). There are two reasons that we "
           f"cannot separate on Klados: the final model saw those recordings, and it trained {times_longer} times longer. Klados has "
           "only 26 people and one mixing model, so a large network can fit single recordings closely. We therefore "
           "judge generalisation from data the final model did not see. On the OSF test participants it is better than "
           f"the pilot on blinks ({f(O('pilot', 'corr_B'), 3)} → {f(O('final', 'corr_B'), 3)} left) and slightly worse on "
           f"sideways movements ({f(O('pilot', 'corr_H'), 3)} → {f(O('final', 'corr_H'), 3)}). The pilot's held-out Klados numbers estimate how the "
           "model does on Klados for new people. A five-fold cross-validation of the full training schedule would give a "
           "tighter estimate (Section IX).", first=True)

    # ================================================================== IX. Limitations
    P.h1("Limitations")
    P.bullets([
        "Klados is small (53 recordings, 26 people). Its contamination is linear with left–right symmetric weights, and "
        "the order of its channels follows the published electrode list. The physics mixtures add sideways fields but "
        "remain linear.",
        f"Held-out Klados results come from a 2-fold, 50-epoch pilot ({n_rec} recordings). A five-fold "
        "cross-validation of the full schedule is still running, and each setting was trained with one random seed.",
        "The final model's Klados numbers, including its clean-input test, are in-sample.",
        "OSF has seven test participants, no clean reference and no Fp1 and Fp2. OSF scores are correlations and changes, "
        "not reconstruction accuracy.",
        "θ is chosen on three validation participants and varies between runs. The detector misses about half of the "
        "vertical eye movements.",
        "Run times are CPU times from separate runs. The SuperFrontal GAN time adds the VMD time of the plain-VMD run "
        "to the generator time, because the whole-head run used precomputed VMD components.",
        "The 12-channel ASR study comes from a companion study with its own random split. The whole-head "
        + ("comparison (@T:wholehead@) uses the fold-0 recordings, which are in-sample for the final model." if r.wh else
           "evaluation on the grouped folds is pending."),
        "Only eye artifacts are targeted. Muscle and movement artifacts are left to other methods.",
    ])

    # ================================================================== X. Conclusion
    P.h1("Conclusion")
    P.para("Eye artifacts depend on where the electrode is, and sideways eye movements are the part that EEG-only methods "
           "handle worst. We clean the frontal electrodes with SuperFrontal GAN, a VMD-based generator trained "
           "adversarially, and the other electrodes with ASR. Without any EOG, SuperFrontal GAN improves the held-out "
           f"Klados SNR by {f(pil_d['none'], 1)} dB, against {f(cnn_d['none'], 1)} dB for a trained CNN-LSTM and at most "
           f"{f(bl_d[best_bl], 1)} dB for ICA + ICLabel, plain VMD, SVMD + FCM and VME-GMETV. Those methods change clean "
           f"EEG by {f(min(bl_ci.values()), 0, True)}–{f(max(bl_ci.values()), 0, True)} %; SuperFrontal GAN changes it "
           f"by {f(ci_f, 2, True)} %, and the detector gate leaves it exactly unchanged."
           + (f" Over the whole head the regional pipeline reaches {f(wh_n['whole']['snr'])} dB against "
              f"{f(wh_asr['whole']['snr'])} dB for whole-head ASR (in-sample for our model)." if W else "")
           + f" On unseen real EEG it lowers the frontal correlation with the horizontal EOG from {f(O('raw', 'corr_H'))} "
           f"to {f(O('final', 'corr_H'))} and with blinks from {f(O('raw', 'corr_B'))} to {f(O('final', 'corr_B'))}. The "
           "same weights use a recorded EOG when one exists. Next steps are the five-fold cross-validation of the final "
           "schedule, a held-out whole-head evaluation, and recordings with natural, unconstrained eye movements.",
           first=True)
    P.h1("Code and data availability")
    P.para("Code, result files and figure sources are in the public repository "
           "github.com/saltypal/Lateral-eye-Artifact-removal (branch super-frontal-v1-gan). Klados and OSF are public "
           f"datasets {c('klados', 'kobler')}. Every number in this report is read from the saved result files by "
           "docs/ieee_report/build_final_report.py.", first=True)

    P.references([REFS[k] for k in ORDER])
    P.save(out)
    print("saved", out)
    unused = [k for k in REFS if k not in ORDER]
    if unused:
        print("uncited references (dropped):", unused)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default=None, help="run dir with gan3.json, detector.json, eognet.json (default r2)")
    ap.add_argument("--stage", action="append", default=[], help="extra training stage NAME=path/to/gan3.json (e.g. r3b)")
    ap.add_argument("--wholehead", default=None)
    ap.add_argument("--style", choices=["access", "classic"], default="access")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    a.out = a.out or str(HERE / ('Regional_Lateral_Eye_IEEE.docx' if a.style == 'access' else 'Regional_Lateral_Eye_IEEE_Classic.docx'))
    stages = None
    if a.stage:
        stages = [("Stage 1 (150 ep)", EXP / "kaggle_v3final/runs/final/gan3.json"),
                  ("r1 (+50)", REPO / "results/kaggle_v3final_r1/runs/final/gan3.json"),
                  ("r2 (+50)", REPO / "results/kaggle_v3final_r2/runs/final/gan3.json")] + \
                 [tuple(s.split("=", 1)) for s in a.stage]
    wh = a.wholehead or (str(REPO / "results/wholehead/wholehead.json")
                         if (REPO / "results/wholehead/wholehead.json").exists() else None)
    r = Results(a.final, wholehead=wh, stages=stages)
    build(r, a.out, any("r3b" in n for n, _ in r.stages), a.style)


if __name__ == "__main__":
    main()
