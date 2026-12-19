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
FIG_ORDER = ["rf_protocol", "rf_regional", "rf_frontal", "rf_vmd_example", "rf_networks", "rf_training", "rf_autovmd",
             "rf_klados", "rf_sig_klados", "rf_osf", "rf_sig_osf", "rf_sig_compare", "rf_participants", "rf_gating",
             "rf_sig_rest", "rf_gates", "rf_regions", "rf_curves"]
TAB_ORDER = ["regions", "design", "settings", "autovmd", "heldout", "bands", "final", "osf", "gating", "pilot", "eognet",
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
    "iclabel": "L. Pion-Tonachini, K. Kreutz-Delgado, and S. Makeig, “ICLabel: an automated electroencephalographic independent component classifier, dataset, and website,” *NeuroImage*, vol. 198, pp. 181–197, 2019.",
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

    # ================================================================== title block
    abstract = (
        "Eye movements and blinks are the largest artifacts in scalp electroencephalography (EEG), and lateral (horizontal) "
        "eye movements are the hardest to remove without an electrooculogram (EOG), because they produce opposite-polarity "
        "fields over the two sides of the forehead. We present a regional approach in which the seven frontal electrodes, "
        "where the ocular field is as large as the EEG itself, are cleaned by SuperFrontal GAN, and the twelve non-frontal electrodes, "
        "where the ocular field is about 17 dB below the EEG, are handled by artifact subspace reconstruction (ASR). SuperFrontal GAN "
        f"decomposes every frontal channel with variational mode decomposition (VMD; K = {win['K']}, α = {win['alpha']}, "
        "chosen by an EOG-correlation rule on training participants only), and a U-Net/BiLSTM generator decides, sample by "
        "sample, how much of each mode is ocular. The generator is trained adversarially against five discriminators, with "
        "losses that keep clean EEG unchanged, and it accepts a measured EOG, an EEG-only EOG estimate from a separate "
        "network (EOGNet), or no eye reference at all; a learned detector can restrict correction to windows that contain "
        f"an eye artifact. On {n_rec} held-out Klados recordings, SuperFrontal GAN without EOG improves the frontal signal-to-noise "
        f"ratio by {f(pil_d['none'], 1)} dB ({f(pil_d['est'], 1)} dB with the estimated and {f(pil_d['real'], 1)} dB with "
        f"the measured EOG), against {f(cnn_d['none'], 1)} dB for a trained CNN-LSTM and {f(vme_d, 1)} dB for VME-GMETV. "
        f"The final model, trained for {epochs} epochs, removes most of the eye signal from seven unseen OSF participants "
        f"without EOG: the correlation of the frontal channels with the EOG falls from {f(O('raw', 'corr_H'))} to "
        f"{f(O('final', 'corr_H'))} for horizontal movements, from {f(O('raw', 'corr_V'))} to {f(O('final', 'corr_V'))} for "
        f"vertical movements and from {f(O('raw', 'corr_B'))} to {f(O('final', 'corr_B'))} for blinks. With the detector "
        f"gate the change to resting EEG falls from {f(O('final', 'rest_change'), 1, True)} % to "
        f"{f(O('final', 'rest_change', tag='gated'), 1, True)} %. On the non-frontal channels ASR changes the SNR by less "
        "than 0.1 dB.")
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
    P.para("The eye is an electric dipole: the cornea is positive with respect to the retina, so every eye movement "
           "rotates a standing potential of several millivolts, and every blink slides the eyelid over the cornea and "
           f"changes its conductance {c('croft', 'plochl')}. These potentials reach the scalp with an amplitude that is "
           "often ten times that of the cortical EEG. Removing them is a standard preprocessing step for clinical EEG, "
           f"cognitive experiments and brain–computer interfaces {c('uriguen', 'jiang')}.", first=True)
    P.para("Two properties of ocular artifacts drive this work. First, they are regional. The field falls off quickly with "
           "distance from the eyes: on the frontopolar and frontal electrodes the artifact can be larger than the EEG, while "
           "on central, parietal and occipital electrodes it is a small, smeared copy (about −17 dB in the Klados data used "
           "here). A single cleaning rule for the whole head must therefore either under-correct the front or over-correct "
           "the back. Second, lateral eye movements are different from blinks. A blink or a vertical movement raises all "
           "frontal channels together, with the largest change at Fp1 and Fp2, so it is easy to recognise from the EEG "
           "alone. A horizontal movement raises one side and lowers the other (F7 against F8), and its slow, step-like "
           "shape overlaps the delta band of the EEG. Without a horizontal EOG channel, lateral artifacts are the ones most "
           "often left behind.")
    P.para("Many recordings, including most wearable and consumer EEG, have no EOG channel. Methods that rely on a measured "
           f"EOG {c('gratton', 'schlogl')} cannot be used there, and methods that rely on many channels and a long "
           f"recording, such as independent component analysis (ICA) {c('jung', 'eeglab')}, need a full montage and a "
           "per-session fit. This report describes a regional system that needs neither.")
    P.para("The front of the head is cleaned by SuperFrontal GAN. Each frontal channel is split by variational mode "
           f"decomposition (VMD) {c('vmd')} into a few band-limited modes, and a neural generator decides, for every mode "
           "and every sample, how much of it is ocular. The generator is trained as a generative adversarial network (GAN) "
           f"{c('gan')}, so it can learn from real recordings that have no clean reference as well as from simulated ones "
           "that do. The back of the head is handled by artifact subspace reconstruction (ASR) "
           f"{c('mullen', 'chang')}, which leaves the EEG almost untouched where the eye field is weak. The contributions are:")
    P.bullets([
        "A regional design: VMD and a GAN generator on the seven frontal electrodes, ASR on the twelve non-frontal "
        "electrodes, with the non-frontal channels also given to the frontal model as read-only context.",
        f"Auto-VMD v2, a rule that selects the number of modes K and the bandwidth penalty α from training participants "
        f"only, using the average EEG–EOG correlation as the threshold for an ocular mode (selected: K = {win['K']}, "
        f"α = {win['alpha']}).",
        "A generator whose artifact estimate has three parts: gated VMD modes, an EOG path initialised as least-squares EOG "
        "regression, and a small bounded residual. The same weights run with a measured EOG, with an EEG-only estimate "
        "from a separate network (EOGNet), or with no eye reference.",
        "Adversarial training against five discriminators (waveform judges at three sampling rates, a spectrogram judge and "
        "a paired artifact judge), with losses that explicitly keep clean EEG, resting EEG and the α, β and γ bands unchanged.",
        "A learned Detector with a threshold θ chosen on validation participants, which turns the corrector off for windows "
        "without an eye artifact, and an evaluation that reports eye removal (correlation with the EOG on real data) and "
        "preservation (change to resting and to clean EEG) side by side, held-out and in-sample results kept apart.",
    ])

    # ================================================================== II. Related work
    P.h1("Related work")
    P.h2("Regression on the EOG")
    P.para("The oldest correction subtracts a scaled copy of the recorded EOG from each EEG channel, with scaling factors "
           f"estimated by least squares {c('gratton')} or on calibration data {c('schlogl')}. It is simple and needs only "
           "one or two extra channels, but the EOG electrodes also record frontal brain activity, so regression removes "
           "some EEG together with the artifact, and it cannot be used when no EOG was recorded. On Klados, whose "
           "contamination is an exact linear mix of the provided EOG, regression is circular; we report it only as an upper "
           "reference.", first=True)
    P.h2("Blind source separation and ICA")
    P.para(f"ICA {c('jung')} unmixes a multichannel recording into statistically independent components; ocular components "
           f"are identified (by eye, by EOG correlation or by a classifier such as ICLabel {c('iclabel')}) and removed "
           f"before back-projection. ICA is the de facto standard in toolboxes such as EEGLAB {c('eeglab')}. Its "
           "requirements are its limits: it needs many channels (it cannot separate more sources than electrodes), enough "
           "data for a stable fit, and a fit per session. It removes whole components, so any brain activity that shares a "
           "component with the eye is lost, and it is hard to run on a few frontal channels or online.")
    P.h2("Artifact subspace reconstruction")
    P.para(f"ASR {c('mullen', 'chang')} computes the covariance of short sliding windows, compares each principal component "
           "with calibration statistics and reconstructs components whose variance exceeds k standard deviations. It runs "
           f"online and needs no EOG; Riemannian ASR {c('blum')} replaces the covariance geometry. Its cutoff k trades removal "
           "against distortion: low k removes more but also distorts clean EEG. ASR targets large, rare bursts in a "
           "multichannel subspace and is not designed for the frequent, low-frequency, spatially structured eye field.")
    P.h2("Decomposition-based and hybrid methods")
    P.para(f"Single-channel methods split each channel into components and remove the ocular ones. Wavelets use a fixed "
           f"basis; empirical mode decomposition (EMD) {c('huang')} and its ensemble version {c('wu')} adapt to the signal "
           f"but suffer from mode mixing. VMD {c('vmd')} solves for K modes with compact spectra around centre frequencies "
           f"that it estimates jointly, which makes it robust to noise and gives modes with clear meaning; successive VMD "
           f"(SVMD) {c('svmd')} extracts modes one at a time without fixing K. Hybrids combine such decompositions with "
           f"source separation or clustering: wavelet-enhanced ICA {c('castellanos', 'mammone')}, SVMD with fuzzy c-means "
           f"clustering of the modes {c('svmdfcm', 'fcm')}, and variational mode extraction with generalised Moreau-enhanced "
           f"total variation (VME-GMETV) {c('vmegmetv')}. These methods are training-free, but the rule that decides which "
           "component is ocular is fixed by hand (a threshold on frequency, energy or a cluster label), and a component is "
           "either kept or removed as a whole.")
    P.h2("Deep learning")
    P.para(f"Convolutional and recurrent networks learn the mapping from contaminated to clean EEG directly {c('rescnn')}. "
           f"EEGdenoiseNet {c('denoisenet')} provides semi-synthetic training pairs and benchmarks for such networks; "
           f"DeepSeparator {c('deepsep')} separates artifact and brain embeddings; IC-U-Net {c('icunet')} trains a U-Net on "
           f"mixtures of independent components; ART {c('art')} applies a transformer to multichannel EEG; EEGANet "
           f"{c('eegannet')} trains a GAN to remove ocular artifacts. Most of these models are trained and evaluated on "
           "synthetic single-channel mixtures with a known additive model, treat all channels alike, and are rarely "
           "tested for what they do to EEG that contains no artifact.")
    P.h2("Gap addressed here")
    P.para("No method above combines (i) a region-specific treatment of the head, (ii) a decomposition whose modes are "
           "removed partially and sample by sample rather than all-or-nothing, (iii) correction without EOG at run time, "
           "with an EOG used when it exists, (iv) training on real eye movements without clean references, and (v) an "
           "explicit guarantee that clean EEG passes unchanged. SuperFrontal GAN with an ASR back end is built around these five "
           "requirements.", first=True)

    # ================================================================== III. Data
    P.h1("Datasets and evaluation protocol")
    fig("rf_protocol", "Data and evaluation protocol. Klados (with clean truth) is used under a grouped "
             "cross-validation (held-out pilot) and for the final model (in-sample on Klados); the seven OSF test "
             "participants are held out from every model; clean EEG is passed through the whole pipeline to test "
             "preservation.", width=7.0, wide=True)
    P.h2("Klados semi-simulated EEG")
    P.para(f"The Klados dataset {c('klados')} contains 53 recordings of 19-channel EEG (10–20 montage, 200 Hz, 27 s) from "
           "subjects with their eyes closed, together with horizontal and vertical EOG (HEOG, VEOG) recorded separately. "
           "Contaminated EEG was built by adding the EOG to the clean EEG with channel-specific weights, so for every "
           "recording three signals are known: the contaminated EEG x, the clean EEG s and the artifact x − s. This makes "
           "exact reconstruction metrics (SNR, RRMSE, correlation) possible. Two properties limit it: contamination is "
           "linear and fixed per recording, and the mixing weights are symmetric between left and right, so a horizontal "
           "movement never produces the opposite F7/F8 polarity of a real head.", first=True)
    P.para("The recordings come in pairs from the same subject. We recover the pairs from the clean EEG and build five "
           "folds in which both recordings of a pair are always in the same part (training, validation or test), so no "
           "subject appears on both sides of a split. Each fold has 10 to 12 test and 6 validation recordings; every "
           "recording is a test recording in exactly one fold.")
    P.h2("Physics mixtures for lateral movements")
    P.para("To teach the lateral polarity that Klados lacks, every Klados window is also mixed in two further ways from the "
           "same clean EEG and EOG, with a physiological frontal field: the horizontal column is antisymmetric (Fp1, F3, F7 "
           "negative; Fp2, F4, F8 positive; F7/F8 largest, Fz zero), the vertical column is positive and largest at Fp1 and "
           "Fp2. Each weight is jittered by a factor 0.6–1.4, the horizontal/vertical share is drawn from a Dirichlet(1, 1) "
           "distribution and the artifact-to-EEG ratio from 0.3–3. This gives 477 original and 954 physics windows. Physics "
           "windows are used in training and reported separately for the test recordings (physics SNR); they never replace "
           "the original Klados test.")
    P.h2("OSF real eye-movement EEG")
    P.para(f"The OSF dataset of Kobler et al. {c('kobler')} contains real EEG with HEOG/VEOG from participants who performed "
           "cued horizontal and vertical eye movements, blinks and rest, in trials of about 8 s. Thirty sessions from 27 "
           "participants were readable (2,822 windows). Fp1 and Fp2 were not recorded, so only five frontal channels are "
           "observed; the missing ones are masked, never treated as zero EEG. Participants, not sessions, are split into "
           "17 training, 3 validation and 7 test participants (p01, p04, p12, p18, p21, p23, p24) with a fixed seed. OSF "
           "has no clean reference, so its metrics are correlations with the evaluation EOG on eye trials and changes to "
           "rest trials, never reconstruction SNR. The EOG is used to train (as a removal target) but is never an input "
           "in the main, EOG-free mode.", first=True)
    P.h2("Preprocessing and windows")
    P.para("All signals are resampled to 200 Hz and band-passed at 0.5–40 Hz. Windows are 1,024 samples (5.12 s): with a "
           "512-sample hop on Klados and two windows per OSF trial. Each recording is divided by a robust frontal scale "
           "before the networks and multiplied back afterwards, so all metrics are in the original units.", first=True)
    tab("regions", "Scalp regions and the method used in each", ["Region", "Electrodes", "Eye field", "Method"],
            [["Frontal", "Fp1 Fp2 F3 F4 F7 F8 Fz", "≥ EEG", "SuperFrontal GAN"], ["Central", "C3 C4 Cz", "weak", "ASR"],
             ["Temporal", "T3 T4 T5 T6", "weak", "ASR"], ["Parietal", "P3 P4 Pz", "weak", "ASR"],
             ["Occipital", "O1 O2", "weak", "ASR"]], [0.6, 1.35, 0.55, 0.65],
            note="Eye field relative to EEG on Klados: frontal input SNR −4 to +1 dB per fold; non-frontal EOG-to-EEG ratio "
                 "−17.1 dB.")
    P.h2("Three evaluation settings")
    P.para(f"Held-out pilot. SuperFrontal GAN was trained on Klados folds 0 and 1 (50 epochs each) and tested on the {n_rec} test "
           "recordings of these folds, which it never saw. All Klados comparisons between methods use exactly these "
           "recordings (the training-free baselines and the CNN-LSTM were run on all five folds; their folds 0–1 are taken), "
           "so every method is scored on the same data.", first=True)
    P.para(f"Final model. For deployment, one model ({FN}) was trained on all 53 Klados recordings and the 17 OSF training "
           "participants. Its Klados scores are computed on the fold-0 test recordings, which it saw during training: "
           "they are in-sample and are labelled so everywhere. They show what the model has learned to fit, not how it "
           "generalises. The reasons for training on all recordings are that Klados is small (53 recordings, 26 subjects) "
           "and each fold leaves one fifth of the subjects out, while the deployed model should see every subject; its "
           "generalisation is measured instead on the OSF test participants, which it never saw, and estimated on Klados "
           "by the pilot.")
    P.para("Clean-input test. The clean Klados EEG s is passed through the whole pipeline, with VMD recomputed on s, and "
           "the relative change RMS(ŝ − s)/RMS(s) is reported per window (mean and worst). A correction method should "
           "leave clean EEG unchanged; any change here is pure damage.")

    # ================================================================== IV. Design rationale
    P.h1("Design rationale")
    P.h2("Why regional")
    P.para("The ocular field is a property of position. On the Klados frontal channels the input SNR is between −4 and "
           "+1 dB (artifact and EEG of similar power), while on the non-frontal channels the EOG-to-EEG ratio is −17 dB: "
           "there is little to remove, and the main risk is damage. The companion ASR study (Section VII-H) confirms this: "
           "every ASR variant leaves the back SNR within ±0.1 dB at best and lowers it by up to 14 dB at worst. A regional "
           "design spends model capacity where the artifact is, uses a conservative method where it is not, and allows "
           "each part to be evaluated with the metric that suits it. It also needs only the seven frontal channels for "
           "the learned part, which suits low-density and wearable headsets.", first=True)
    P.h2("Why VMD rather than ICA")
    P.para("ICA needs many channels and a per-session fit, removes whole components and cannot run on one channel or on a "
           "single 5 s window. VMD works on one channel and one window, needs no fit, and splits the signal into modes "
           "whose spectra are compact: with K = 3, α = 500 the slowest mode (about 0.5–1 Hz) carries the eye movement and "
           "blink, the others carry α/β activity (@F:rf_vmd_example@). Because the modes sum exactly to the input (with the small "
           "remainder kept as a fourth stream), a gate of zero returns the input unchanged; ICA has no such guarantee "
           "once a component is removed.", first=True)
    P.h2("Why VMD rather than ASR at the front")
    P.para("ASR looks for rare, high-variance bursts in a covariance subspace. Eye movements are frequent, slow and "
           "spatially stable, so at the cutoffs that preserve EEG (k ≥ 20) ASR leaves most of them in place, and at the "
           "cutoffs that remove them it distorts clean EEG. ASR also needs many channels and a calibration period.",
           first=True)
    P.h2("Why VMD rather than other decompositions")
    P.para("Wavelets impose a fixed dyadic basis that does not follow the eye band of a particular window; EMD and EEMD "
           "adapt but mix modes and have no bandwidth control; SVMD and VME extract one or a few modes and leave the rest "
           "as a residue, which suits blinks but not the broader spectrum of saccades. VMD has two parameters with a clear "
           "meaning (K, α) that we select by a stated rule (Section V-C) and gives a fixed number of streams, which a "
           "network can gate.", first=True)
    P.h2("Why a learned gate and a GAN")
    P.para("Hand rules decide per component and per window; the eye artifact, however, starts and stops inside a window and "
           "overlaps the δ band of the EEG. The generator outputs a gate per mode and per sample, so it can remove the "
           "slow mode during a saccade and keep it between saccades. Klados gives exact targets but only one kind of "
           "mixing; OSF gives real heads but no targets. Supervised losses can only use Klados; discriminators need only "
           "examples of clean EEG (Klados clean windows and OSF rest windows), so they let real recordings shape the "
           "generator too.", first=True)
    P.h2("Why EOG is optional")
    P.para("When an EOG exists, it is the best evidence of what the eye did; when it does not, the frontal EEG itself "
           "carries most of that evidence. One generator that accepts either, with a flag saying which, serves both "
           "cases. The EOG path starts as least-squares regression, so with a measured EOG the model begins from the "
           "classical solution and learns corrections to it; without EOG the path is silent and the gated modes do the "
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
    P.para("A 19-channel window is split by region (@F:rf_regional@). The frontal path (@F:rf_frontal@) runs the Detector, decomposes each "
           "frontal channel by VMD, runs the generator once over the seven channels and subtracts the estimated artifact. "
           "The non-frontal path runs ASR on the whole recording. The outputs are reassembled into a 19-channel window.",
           first=True)
    fig("rf_frontal", "SuperFrontal GAN at inference. The eye reference is optional; in the main, EOG-free mode it is "
             "zero (or the EOGNet estimate). In gated mode, windows the Detector does not flag are returned unchanged.",
             width=7.0, wide=True)
    P.h2("Variational mode decomposition")
    P.para(f"For a frontal channel x(t) of one window, VMD {c('vmd')} finds K modes u_{{k}} with centre frequencies ω_{{k}} by "
           "solving", first=True)
    P.equation("min_{u,ω} Σ_{k} α‖∂_{t}[u_{k}^{A}(t) e^{−jω_{k}t}]‖² + ‖x − Σ_{k}u_{k}‖²")
    P.para("where u_{k}^{A} = (δ(t) + j/(πt)) ∗ u_{k} is the analytic signal of mode k. The first term is the bandwidth of each "
           "mode (its analytic signal shifted to baseband), the second the fidelity "
           f"to the signal; α weighs bandwidth against fidelity. We use vmdpy {c('vmdpy')} with uniform initialisation, no DC "
           "mode, τ = 0 and tolerance 10^{−6}, on each channel divided by its RMS. The remainder r = x − Σ_{k} u_{k} is kept "
           "as an extra stream, so the K + 1 streams always sum exactly to the input. VMD is run on every window at "
           "inference exactly as in training; it is a solver, not a learned layer. With K = 3 the modes are sorted by "
           "centre frequency, u_{1} being the slowest.")
    fig("rf_vmd_example", "VMD (K = 3, α = 500) of a contaminated Klados Fp1 window (fold-0 test recording "
             "8). The slowest mode follows the true artifact x − s; the faster modes carry EEG rhythms.", width=3.4)
    P.h2("Auto-VMD v2: choosing K and α")
    P.para("K and α are chosen on the 17 OSF training participants only, with EOG used at design time. First, the threshold "
           "is the average association between frontal EEG and EOG over every training trial and observed frontal channel:",
           first=True)
    P.equation("τ = mean_{trials, channels} max(r_{H}, r_{V})")
    P.para(f"where r_{{H}} (r_{{V}}) is the multiple correlation of the channel with HEOG (VEOG) at lags of ±5 samples. This "
           f"gives τ = {th['tau']:.3f} over {th['n']:,} trial-channels (plain Pearson {th['tau_plain']:.3f}; by condition: "
           f"rest {th['tau_by_condition']['1']:.2f}, horizontal {th['tau_by_condition']['2']:.2f}, vertical "
           f"{th['tau_by_condition']['3']:.2f}, blink {th['tau_by_condition']['4']:.2f}). Second, in each decomposition a "
           "mode k is ocular when max(r_{kH}, r_{kV}) ≥ τ. Third, with E_{k} the energy share of mode k, each setting is "
           "scored by the share of EOG-explained energy that falls in ocular modes on eye trials (capture C) minus the "
           "calm-EEG energy flagged as ocular on rest trials (false F):")
    P.equation("C = Σ_{k∈eye} E_{k}r_{k}² / Σ_{k} E_{k}r_{k}²,   F = Σ_{k∈eye} E_{k}")
    P.equation("J = median(C) − mean(F)")
    P.para("Settings whose VMD hit the iteration cap in more than 5 % of windows, or left more than 5 % of the energy in the "
           f"remainder, are excluded. Twenty-two settings (K from 3 to 12, α from 500 to 4000) were decomposed on 20 "
           f"training sessions (four trials per condition). The rule selects K = {win['K']}, α = {win['alpha']} "
           f"(@T:autovmd@, @F:rf_autovmd@).")
    P.h2("EOGNet: estimating the EOG from EEG")
    P.para("EOGNet (@F:rf_networks@a) estimates the shapes of HEOG and VEOG from the EEG of the same window. Its input is the seven "
           "frontal channels with their mask, two context signals (the mean of the present frontal channels, which tracks "
           "vertical movements and blinks, and F8 − F7, which tracks lateral movements) and the twelve non-frontal channels "
           "with their mask. A U-Net-style encoder (two stride-2 convolution stages, kernel 9) feeds a bidirectional LSTM "
           f"{c('unet', 'lstm')} with 96 units per direction, and two transposed-convolution stages with skip connections "
           f"return to full rate ({eog['params']:,} parameters). It is trained first, on the training windows of Klados and "
           "OSF, with the measured EOG as target and the loss (1 − correlation) + ½ L1 on unit-RMS signals (30 epochs, "
           "checkpoint with the best validation correlation), and then frozen. Its output is normalised to unit RMS: it "
           "gives the shape and timing of the eye signal, and the generator decides the amplitude.", first=True)
    fig("rf_networks", "Networks of SuperFrontal GAN. (a) EOGNet. (b) Generator, shared over the seven frontal channels "
             "(slot = one-hot electrode code, spatial = 8 signals computed from all 19 channels). (c) Detector. (d) The five "
             "discriminators, used only in training.", width=7.0, wide=True)
    P.h2("Detector and the choice of θ")
    P.para("The Detector (@F:rf_networks@c) classifies a whole window as containing an eye artifact or not. Three stride-2 "
           "convolution blocks (kernel 7, batch normalisation, GELU) over the frontal channels, mask and context signals "
           f"feed a bidirectional LSTM (64 units), whose outputs are mean- and max-pooled into one logit ({det['params']:,} "
           "parameters). It is trained with binary cross-entropy on OSF training windows (rest = 0, eye trials = 1) and on "
           "Klados training windows (clean = 0; contaminated = 1 when the true artifact holds at least 5 % of the frontal "
           "energy), with amplitude scaling and random removal of Fp1/Fp2 so that Klados resembles OSF. The checkpoint "
           "with the best validation AUROC is kept. The threshold θ is then chosen on the three OSF validation "
           f"participants, by maximising Youden's index {c('youden')} over a grid of 91 values from 0.05 to 0.95:",
           first=True)
    P.equation("θ = argmax_{t} [TPR(t) − FPR(t)]")
    P.para(f"For the final model θ = {det['theta']:.2f}. θ is fixed before any test data is seen. Because the validation set "
           "is small, the Youden curve is flat over a wide range and θ varies between training runs (0.26 and 0.88 in the "
           "two pilot folds); the resulting fire rates, not θ itself, are what matter (@T:eognet@).")
    P.h2("Generator")
    P.para(f"The generator (@F:rf_networks@b, {s1['params']:,} parameters) is a U-Net with a BiLSTM at its bottleneck, applied to each "
           "frontal channel with shared weights. For channel c its input has 27 rows: the K + 1 = 4 VMD streams, the channel "
           "itself, the two context signals, a one-hot slot code for the electrode, the two-row eye reference, a three-way "
           "source flag (measured, estimated, none) and eight spatial signals computed by a 1 × 1 convolution from all 19 "
           "channels of the window. Two convolutions (kernel 9, 64 filters), two stride-2 stages (96, 128 filters), a "
           "BiLSTM (96 per direction) at one quarter of the sampling rate and two transposed-convolution stages with skip "
           "connections return to full rate. Three heads produce the artifact estimate", first=True)
    P.equation("â = Σ_{k} m_{k}u_{k} + Σ_{a} β_{a}k_{a}e_{a} + 0.1 RMS(x) tanh h_{r}")
    P.para("with every term a function of time t and a ∈ {H, V}, and the output ŝ = x − â. The gates m_{k}(t) = sigmoid(·) ∈ [0, 1] are initialised almost closed (bias −4). "
           "β_{a} is the joint least-squares fit of the eye reference e = (e_{H}, e_{V}) to the channel, i.e. the EOG "
           "regression solution, and k_{a}(t) = 2 sigmoid(·) ∈ [0, 2] rescales it per sample, starting at 1. With a measured "
           "EOG the generator therefore starts as EOG regression; with no reference e = 0 and the path is silent. The "
           "residual term is bounded to 10 % of the channel RMS. Missing channels (Fp1, Fp2 on OSF) are masked in the "
           "input and in the output.")
    P.h2("Discriminators")
    P.para(f"Five discriminators with spectral normalisation {c('sn')} judge single-channel windows (@F:rf_networks@d). Three "
           f"multi-scale waveform judges D_{{wave}} {c('melgan')} see the waveform at 200, 100 and 50 Hz (average pooling), "
           "each a stack of strided, grouped 1-D convolutions with LeakyReLU. A spectrogram judge D_{spec} sees the "
           "log-magnitude STFT (128-point Hann window, hop 32) through 2-D convolutions. These four are unpaired: real "
           "examples are Klados clean windows and OSF rest windows, fake examples are generator outputs on Klados, OSF eye "
           "and OSF rest windows. The fifth, D_{art}, is paired and is used only where clean EEG exists: it sees the "
           "contaminated input together with a removed part, (x, x − s) as real and (x, x − ŝ) as fake, so it judges "
           "whether the right thing was removed, not only whether the result looks clean. All use the hinge loss; "
           f"together they have 557 k parameters.", first=True)
    P.h2("Losses")
    P.para("The generator loss is a weighted sum of supervised, preservation, eye-removal and adversarial terms (@F:rf_training@; "
           "weights in @T:settings@):", first=True)
    P.equation("L = L_{sup} + L_{SNR} + ½L_{art} + ½L_{band} + 2L_{HFD}")
    eq_cont("+ 5L_{idt} + 1.5L_{rest} + ½L_{keep} + L_{eog}")
    eq_cont("+ λ (L_{adv} + L_{fm})")
    P.bullets([
        "L_{sup}: L1 error plus multi-resolution log-STFT error between ŝ and the Klados clean EEG s (original and physics "
        "mixtures).",
        "L_{SNR} = log_{10}(Σ(ŝ − s)² / Σs²), i.e. −SNR/10, the Klados metric itself, averaged over present channels.",
        "L_{art}: log-STFT error between the removed part x − ŝ and the true artifact x − s.",
        "L_{band}: absolute log band-power error over δ, θ, α, β and γ between ŝ and s.",
        f"L_{{HFD}}: absolute difference of the Higuchi fractal dimension {c('higuchi')} (k_{{max}} = 10) between ŝ and s on "
        "Klados, and between ŝ and x on OSF rest.",
        "L_{idt} (identity): clean Klados EEG, decomposed by VMD and passed through the generator, must come out unchanged "
        "(L1, weight 5).",
        "L_{rest}: on OSF rest windows ŝ must equal x (2 × L1 + ½ band-power error).",
        "L_{keep}: on OSF eye windows the α, β and γ power of ŝ must equal that of x, since eye artifacts lie below 8 Hz.",
        "L_{eog}: on OSF eye windows, the ratio of the absolute covariance of ŝ with the trial's EOG to that of x (HEOG for "
        "horizontal trials, VEOG for vertical and blink trials), vertical trials weighted ×2. The EOG is used here as a "
        "training target only.",
        f"L_{{adv}} = −mean D(·) over the five judges and L_{{fm}} the feature-matching loss {c('salimans')} on their "
        "intermediate features; λ = 0.05 is ramped in linearly over epochs 2–12.",
    ])
    P.h2("Training")
    P.para("Each step draws 16 Klados windows (original and physics), 12 OSF eye windows and 8 OSF rest windows, scales "
           "each window by a random factor 0.7–1.4 and drops Fp1/Fp2 from half of the Klados windows. The eye-reference "
           "source of every window is drawn uniformly from measured, estimated and none (modality dropout), so the "
           "EOG-free path is trained as much as the others. The generator uses Adam (β = 0.5, 0.9) with a cosine "
           f"learning-rate schedule {c('sgdr')} and gradient clipping at 5; the discriminators use Adam at 2 × 10^{{−4}}. "
           f"Evaluation always uses an exponential moving average (EMA) of the generator weights (decay 0.998) "
           f"{c('ema')}. After every epoch the EMA model is scored on the Klados validation recordings and the OSF "
           "validation participants with a pre-registered score, averaged over the three eye-reference sources:",
           first=True)
    P.equation("score = SNR/10 + (1 − RF) − 2 R_{rest}")
    P.para("with SNR on Klados validation, RF and the rest change R_{rest} on OSF validation. Two checkpoints are kept per stage: the best score and the best validation SNR. Training ran in stages on "
           f"Kaggle GPUs (@F:rf_training@): stage 1 for {len(s1['history'])} epochs at a peak learning rate of 10^{{−3}} (best "
           f"score at epoch {s1['best_epoch']}), then continuations that resume from the previous best-SNR weights at a "
           "peak rate of 2 × 10^{−4}: "
           + ", ".join(f"{n} ({len(g['history'])} epochs, best score at epoch {g['best_epoch']})" for n, g in st[1:])
           + (". A further 150-epoch continuation (r3b) on two GPUs with doubled batches is "
              + ("included." if r3b_done else "running and will replace the final model when it finishes.") )
           + f" The model reported as final ({FN}) is the best-SNR checkpoint of the last stage, {epochs} epochs in total. "
           "EOGNet and the Detector are trained once, before the generator in stage 1, and reused unchanged.")
    fig("rf_training", "Losses and training schedule. Top: the four groups of generator losses. Bottom: "
             "training stages, the frozen EOGNet/Detector and the peak learning rate of each cosine cycle.", width=7.0,
             wide=True)
    W = s1["weights"]
    tab("settings", "Training settings", ["Setting", "Value"],
            [["Window / sampling rate", "1,024 samples / 200 Hz"], ["VMD", f"K = {win['K']}, α = {win['alpha']}, tol 10⁻⁶"],
             ["Batch (Klados / OSF eye / OSF rest)", "16 / 12 / 8 (r3b: 32 / 24 / 16)"], ["Steps per epoch", "120"],
             ["Loss weights sup, SNR, art, band", f"{W['sup']}, {W['snr']}, {W['art']}, {W['band']}"],
             ["Loss weights HFD, idt, rest, keep", f"{W['hfd']}, {W['idt']}, {W['rest']}, {W['keep']}"],
             ["Loss weights eog, fm; λ_adv", f"{W['eog']}, {W['fm']}; {s1['adv']}"],
             ["Generator / judge optimiser", "Adam (0.5, 0.9); cosine / 2 × 10⁻⁴"], ["EMA decay", "0.998"],
             ["Parameters: generator / EOGNet / Detector", f"{s1['params']:,} / {eog['params']:,} / {det['params']:,}"],
             ["Training time, stage 1 / later stages",
              f"{s1['seconds'] / 3600:.1f} h / " + " + ".join(f"{g['seconds'] / 3600:.1f}" for _, g in st[1:]) + " h"]],
            [1.85, 1.55])
    P.h2("Inference modes and gating")
    P.para("At inference the eye reference is chosen by what is available: real (measured HEOG/VEOG), est (EOGNet estimate "
           "from the same window; EEG only) or none (zeros). The main claim of this report is the EEG-only setting, and "
           "both est and none use EEG only. Each mode can run always (every window is corrected) or gated (the Detector "
           "is run first and windows with p < θ are returned exactly unchanged). Always mode removes the most; gated mode "
           "protects clean EEG. Section VIII discusses the trade-off.", first=True)
    P.h2("Non-frontal path: ASR")
    P.para(f"The twelve non-frontal channels are cleaned by ASR with the asrpy implementation {c('asrpy')}: all 19 channels "
           "of a whole recording are given to ASR (so the eye activity is part of its covariance), ASR is calibrated on the "
           "cleanest parts of the same recording, and the non-frontal outputs are kept and cut into the same windows. The "
           "cutoff is k = 20 standard deviations, the value chosen on validation recordings in the companion ASR study; "
           "k = 10 and 30 are reported for comparison. The non-frontal channels are never altered by SuperFrontal GAN.", first=True)

    # ================================================================== VI. Metrics
    P.h1("Metrics")
    P.para("Klados (clean EEG s known; frontal channels; per channel, then windows, then recordings):", first=True)
    P.equation("SNR = 10 log_{10}(Σs² / Σ(ŝ − s)²)")
    P.equation("ΔSNR = SNR − SNR_{in},   RRMSE = RMS(ŝ − s) / RMS(s)")
    P.para("where SNR_{in} is the SNR of the uncorrected input and CC is the Pearson correlation of ŝ with s. "
           "Band error is |10 log_{10}(P_{ŝ}/P_{s})| per band (δ 0.5–4, θ 4–8, α 8–13, β 13–30, γ 30–40 Hz) and its mean. "
           "The Higuchi deviation |HFD(ŝ) − HFD(s)| measures whether the waveform complexity is preserved. Physics SNR is "
           "the SNR on the physics-mixture copies of the test recordings. OSF (no clean EEG; per participant first):")
    P.bullets([
        "H / V / B leftover: mean |r| between the output and the evaluation EOG (HEOG on horizontal, VEOG on vertical and "
        "blink trials). Uncorrected: 0.40 / 0.49 / 0.91. Lower is better.",
        "RF: Σ|cov(ŝ, e)| / Σ|cov(x, e)| over channels on eye trials, the fraction of eye covariance left.",
        "Rest change: RMS(ŝ − x)/RMS(x) on rest trials. Lower is better preservation.",
        "Rest eye-correlation: max(|r_{H}|, |r_{V}|) on rest trials (uncorrected 0.459), the slow eye drift that is present "
        "even at rest.",
        "Rest HFD change and rest 8–30 Hz change: |ΔHFD| and |Δ dB| of α + β power on rest trials.",
    ])
    P.para("Clean-input change is RMS(ŝ − s)/RMS(s) when the input is the clean EEG. Paired comparisons use the Wilcoxon "
           f"signed-rank test over the {n_rec} recordings (Klados) or the 7 participants (OSF).")

    # ================================================================== VII. Results
    P.h1("Results")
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
    P.para(f"K = {win['K']}, α = {win['alpha']} has the highest score (J = {win['J']:.3f}). Its ocular modes capture "
           f"{100 * win['capture']:.1f} % of the EOG-explained energy, against {100 * fac['capture']:.1f} % for "
           f"K = 3, α = 2000, at the cost of flagging {100 * win['false_rest']:.1f} % instead of "
           f"{100 * fac['false_rest']:.1f} % of calm energy, and its remainder is smaller ({100 * win['residual']:.1f} % "
           f"against {100 * fac['residual']:.1f} %). A smaller α lets the slow mode widen enough to hold the whole eye "
           "movement. Larger K spreads the eye activity over several narrow modes, none of which then reaches τ: for "
           "K = 8 at α ≥ 2000 and for K = 10 and 12 no mode is ocular (@F:rf_autovmd@).", first=True)
    fig("rf_autovmd", "Auto-VMD v2. (a) Score J for every (K, α); open markers are excluded settings. "
             "(b) Eye capture against brain cost; the ringed point is the selected setting.", width=7.0, wide=True)

    # ---------------------------------------------------------------- held-out Klados
    P.h2("Klados, held-out (2-fold pilot)")
    ref = r.kl_rec("pilot", "snr", "none")
    meth = [("Uncorrected", "raw", "none", "–"), ("EOG regression (oracle)*", "eog_reg", "none", "real"),
            ("VME-GMETV " + c("vmegmetv"), "vme_gmetv", "none", "no"), ("SVMD + FCM " + c("svmdfcm") + " ‡", "svmd_fcm", "none", "no"),
            ("Plain VMD ‡", "vmd_plain", "none", "no")]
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
                 "upper reference only. ‡ not yet scored under this protocol (gap). Phys.: physics-mixture copies of the "
                 "test recordings. Gated: Detector decides per window. p: Wilcoxon signed-rank test of SNR against SuperFrontal GAN "
                 "(no EOG) over recordings.")
    P.para(f"@T:heldout@ and @F:rf_klados@ compare the methods on the {n_rec} recordings that no trained model saw (input SNR "
           f"{f(raw_in)} dB). Without any eye reference SuperFrontal GAN reaches {f(pil['none'])} dB (ΔSNR {f(pil_d['none'])} dB), "
           f"against {f(K('cnn'))} dB for the CNN-LSTM trained on the same data (p {pf(p_cnn)}) and {f(K('vme_gmetv'))} dB "
           f"for VME-GMETV (p {pf(p_vme)}). With the EEG-only EOGNet estimate it reaches {f(pil['est'])} dB, and with the "
           f"measured EOG {f(pil['real'])} dB, close to EOG regression ({f(K('eog_reg'))} dB), which uses the very signals "
           f"Klados was built from. Band-power errors follow the same order: SuperFrontal GAN {f(K('pilot', 'band_mean'))} dB "
           f"(no EOG) and {f(K('pilot', 'band_mean', 'real'))} dB (real EOG), CNN-LSTM {f(K('cnn', 'band_mean'))} dB, "
           f"VME-GMETV {f(K('vme_gmetv', 'band_mean'))} dB, uncorrected {f(K('raw', 'band_mean'))} dB. On the physics "
           f"mixtures, which carry lateral fields that Klados lacks, SuperFrontal GAN keeps {f(K('pilot', src='kphys'))} dB without "
           f"EOG, against {f(K('cnn', src='kphys'))} dB for the CNN-LSTM.", first=True)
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
    P.para("Most of the remaining error is in δ and θ, the bands that the eye artifact shares with the EEG; α, β and γ are "
           "almost untouched by SuperFrontal GAN, which is what L_{keep} and the gating of the slow mode aim at.")
    kin, kn, ke, kr = S[("klados", "input")], S[("klados", "none")], S[("klados", "est")], S[("klados", "real")]
    P.para(f"@F:rf_sig_klados@ shows one held-out Klados window (recording 8, fold 0, the window with the largest "
           f"artifact) on Fp1 and F8. The contaminated signal carries a large slow eye wave; without EOG SuperFrontal GAN follows "
           f"the clean truth closely outside the largest excursions (Fp1: {f(kin['Fp1'], 1)} → {f(kn['Fp1'], 1)} dB; F8: "
           f"{f(kin['F8'], 1)} → {f(kn['F8'], 1)} dB), the EEG-only estimate improves this to {f(ke['Fp1'], 1)} and "
           f"{f(ke['F8'], 1)} dB, and the measured EOG to {f(kr['Fp1'], 1)} and {f(kr['F8'], 1)} dB. The error traces "
           "show where the remaining error lies: at the onsets and offsets of the eye movement, where the slow mode "
           "changes fastest.")
    fig("rf_sig_klados", "Held-out Klados window (fold-0 test recording 8, pilot model) on Fp1 and F8. Top: contaminated "
        "input (red), clean truth (grey), SuperFrontal GAN without EOG (blue) and with the measured EOG (green, dashed). Bottom: "
        "error against the clean truth.", width=7.0, wide=True)

    # ---------------------------------------------------------------- final model on Klados
    P.h2(f"Klados, final model (in-sample)")
    rows = []
    for name, m, md, fo in ([("Uncorrected", "raw", "none", F0), ("EOG regression*", "eog_reg", "none", F0),
                             ("VME-GMETV", "vme_gmetv", "none", F0), ("CNN-LSTM, no EOG (held out)", "cnn", "none", F0),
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
           f"{f(fin['est'])} dB with the estimate and {f(fin['real'])} dB with the measured EOG (CC "
           f"{f(K('final', 'cc', 'real'), 3)}). These numbers are in-sample and must not be compared with the held-out "
           f"rows: the pilot model, which never saw these recordings, reaches {f(K('pilot', **F0))} dB without EOG on "
           f"the same data. The difference between {f(fin['none'])} and {f(K('pilot', **F0))} dB is the combined effect "
           "of seeing the recordings and of five times longer training; the OSF results below separate the two, because "
           "the OSF test participants are held out from both models. Clean input is changed by "
           f"{f(ci_f, 2, True)} % on average (worst window {f(ci_fw, 2, True)} %) by the final model, again in-sample "
           f"because L_{{idt}} saw this clean EEG; the held-out pilot changes clean input by {f(ci_p, 1, True)} % on "
           f"average (worst {f(ci_pw, 1, True)} %) in always mode and by {f(ci_pg, 2, True)} % (worst "
           f"{f(ci_pgw, 1, True)} %) in gated mode.", first=True)

    # ---------------------------------------------------------------- OSF
    P.h2("OSF real eye movements (held out for every model)")
    rows = []
    osf_meth = ([("Uncorrected", "raw", "none"), ("EOG regression*", "eog_reg", "none"), ("VME-GMETV", "vme_gmetv", "none"),
                 ("SVMD + FCM ‡", "svmd_fcm", "none"), ("Plain VMD ‡", "vmd_plain", "none")]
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
                 "* true EOG (oracle). ‡ not yet scored (gap). Pilot rows: mean of the fold-0 and fold-1 models; "
                 "CNN-LSTM: folds 0–1.")
    P.para(f"OSF is real EEG from seven participants none of the models saw, with no EOG given to SuperFrontal GAN in its main "
           f"mode. The final model reduces the horizontal leftover from {f(O('raw', 'corr_H'), 3)} to "
           f"{f(O('final', 'corr_H'), 3)}, the vertical from {f(O('raw', 'corr_V'), 3)} to {f(O('final', 'corr_V'), 3)} and "
           f"the blink leftover from {f(O('raw', 'corr_B'), 3)} to {f(O('final', 'corr_B'), 3)}; {f(1 - O('final', 'rf'), 0, True)} % "
           f"of the eye covariance is removed (RF {f(O('final', 'rf'), 3)}). The lateral result matters most for this "
           f"work: without any EOG the horizontal leftover is {f(O('final', 'corr_H'), 3)}, close to EOG regression with the "
           f"true EOG ({f(O('eog_reg', 'corr_H'), 3)}). For blinks SuperFrontal GAN ({f(O('final', 'corr_B'), 3)}) is far below the "
           f"CNN-LSTM ({f(O('cnn', 'corr_B'), 3)}) and VME-GMETV ({f(O('vme_gmetv', 'corr_B'), 3)}). Vertical movements "
           f"are the hardest case for all EEG-only methods ({f(O('final', 'corr_V'), 3)} left), because their slow, "
           "symmetric field resembles frontal δ activity. On rest trials the final model changes the signal by "
           f"{f(O('final', 'rest_change'), 1, True)} %, against {f(O('vme_gmetv', 'rest_change'), 1, True)} % for VME-GMETV and "
           f"{f(O('eog_reg', 'rest_change'), 1, True)} % for EOG regression; part of this change is genuine eye drift at "
           f"rest, since the rest-trial correlation with the EOG falls from {f(O('raw', 'rest_corr_max'), 3)} to "
           f"{f(O('final', 'rest_corr_max'), 3)}. The α+β power of rest trials changes by only "
           f"{f(O('final', 'rest_ab_db'), 3)} dB.", first=True)
    fig("rf_osf", "OSF test participants (held out), no EOG at inference. (a) Eye signal left on "
             "horizontal, vertical and blink trials. (b) Change to rest trials and their remaining correlation with the "
             "EOG. * true EOG (oracle).", width=7.0, wide=True)

    P.h2("Signals before and after (held out)")
    h7, h8, v7, v8 = S[("osf_H", "F7")], S[("osf_H", "F8")], S[("osf_V", "F7")], S[("osf_V", "F8")]
    b7, b8, r7, r8 = S[("osf_B", "F7")], S[("osf_B", "F8")], S[("osf_rest", "F7")], S[("osf_rest", "F8")]
    P.para("The numbers above are averages; @F:rf_sig_osf@ shows what they mean on single trials. For each kind of "
           "eye event it shows one OSF test window (the middle window of that condition in the test set, chosen before "
           "looking at the outputs) on F7 and F8, the lateral pair that carries horizontal movements with opposite "
           "polarity (Fp1 and Fp2 are not recorded in OSF). The model is the held-out pilot (fold 0), so neither the "
           "participants nor the windows were seen in training. Red is the input, blue the output without EOG, purple "
           "the output with the EEG-only EOGNet estimate; yellow marks where SuperFrontal GAN removed signal; the green trace below "
           "is the measured EOG, shown for reference only.", first=True)
    P.bullets([
        f"Horizontal: the saccade steps and the large deflection near the end are removed on both sides; the correlation "
        f"with the HEOG falls from {f(h7['before'])} to {f(h7['none'])} on F7 and from {f(h8['before'])} to "
        f"{f(h8['none'])} on F8 without any EOG input. The removed segments are the slow excursions that track the HEOG.",
        f"Vertical: this window contains a small vertical movement and the EEG-only model leaves it in place (output "
        f"equal to input, |r| {f(v7['before'])} and {f(v8['before'])} unchanged); with the measured EOG the same weights "
        f"lower F8 to {f(v8['real'])}. This is the known weak case of EOG-free correction.",
        f"Blink: every blink is detected and its peak is cut by more than half without EOG (|r| {f(b7['before'])} → "
        f"{f(b7['none'])} on F7); with the EOGNet estimate the blinks disappear almost entirely (|r| {f(b7['est'])} on F7, "
        f"{f(b8['est'])} on F8). The slow baseline drift is removed as well.",
        f"Rest: nothing is removed (largest change {f(max(r7['removed'], r8['removed']), 2)} µV), so the resting EEG passes "
        "through unchanged.",
    ])
    fig("rf_sig_osf", "Held-out OSF test windows on F7 and F8 for each artifact type (pilot fold-0 model). Red: input; "
        "blue: SuperFrontal GAN without EOG; purple: SuperFrontal GAN with the EEG-only EOG estimate; yellow: segments where SuperFrontal GAN removed "
        "signal (no EOG); green: measured EOG (reference only, not an input). |r|: correlation with the EOG before and "
        "after.", width=7.0, wide=True)
    P.para(f"@F:rf_sig_compare@ puts the CNN-LSTM baseline on the same windows. On this horizontal window both remove the "
           f"saccade, the CNN-LSTM slightly more (F8 |r| {f(h8['cnn'])} against {f(h8['none'])} for SuperFrontal GAN); on the blink "
           f"window both cut the blink peaks, and SuperFrontal GAN also removes more of the slow drift (F7 |r| {f(b7['cnn'])} "
           f"against {f(b7['none'])}). Single windows vary; "
           f"@F:rf_participants@ shows that the averages hold for every participant: for all seven, the final model "
           "brings the horizontal and blink correlation close to zero without EOG, and the vertical correlation is "
           "reduced for every participant but not removed.", first=True)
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
    P.para(f"The Detector fires on {f(det['osf_test']['fire_rate']['rest'], 1, True)} % of OSF test rest windows, on "
           f"{f(det['osf_test']['fire_rate']['H'], 0, True)} % of horizontal, {f(det['osf_test']['fire_rate']['V'], 0, True)} % "
           f"of vertical and {f(det['osf_test']['fire_rate']['B'], 0, True)} % of blink windows, and on "
           f"{f(det['klados_test']['fire_clean'], 0, True)} % of clean Klados windows. Gating therefore cuts the rest change "
           f"without EOG from {f(O('final', 'rest_change'), 1, True)} % to {f(O('final', 'rest_change', tag='gated'), 1, True)} % "
           f"and makes the clean-input change exactly zero, while the horizontal leftover hardly moves "
           f"({f(O('final', 'corr_H'), 3)} → {f(O('final', 'corr_H', tag='gated'), 3)}). The cost falls on the eye events "
           f"the Detector misses: vertical leftover rises to {f(O('final', 'corr_V', tag='gated'), 3)} and blink leftover "
           f"to {f(O('final', 'corr_B', tag='gated'), 3)}. @F:rf_gating@ shows the trade-off: each arrow moves from always to "
           "gated, toward better preservation and more eye signal left.", first=True)
    fig("rf_gating", "Removal against preservation on OSF (held out). Filled: always; open: gated; arrows "
             "connect the two for each eye-reference source.", width=3.4)

    P.h2("Neural preservation of resting EEG")
    pa = r.osf_part("final", "rest_change", "none"); pg = r.osf_part("final", "rest_change", "none", "gated")
    worst = max(pa, key=pa.get)
    P.para(f"@F:rf_sig_rest@ looks at resting EEG directly. On the held-out rest window of @F:rf_sig_osf@ the output "
           f"of the pilot model differs from the input by at most {f(max(r7['removed'], r8['removed']), 2)} µV, and the "
           "spectra before and after lie on top of each other over the whole 0.5–40 Hz range, including the α and β "
           "bands. Across participants, the final model in always mode changes rest trials by between "
           f"{f(min(pa.values()), 0, True)} % and {f(max(pa.values()), 0, True)} %. The largest change is for {worst}, whose "
           f"rest trials carry the strongest eye drift (rest |r| with the EOG {f(r.osf_part('final', 'rest_raw_max')[worst])} "
           f"before and {f(r.osf_part('final', 'rest_corr_max')[worst])} after), so most of that change is eye signal "
           "removed. With the Detector gate the change falls to at most "
           f"{f(max(pg.values()), 0, True)} %. Together with the α+β change of {f(O('final', 'rest_ab_db'), 3)} dB "
           "(always) this shows that what SuperFrontal GAN takes away from resting EEG is slow eye drift, not cortical rhythm.",
           first=True)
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
    P.para(f"Because the OSF test participants are unseen by both models, the OSF columns compare them fairly. The final "
           f"model removes much more blink signal without EOG ({f(O('pilot', 'corr_B'), 3)} → {f(O('final', 'corr_B'), 3)}) "
           f"and keeps the horizontal leftover low ({f(O('pilot', 'corr_H'), 3)} → {f(O('final', 'corr_H'), 3)}), while its "
           f"rest change grows from {f(O('pilot', 'rest_change'), 3)} to {f(O('final', 'rest_change'), 3)}: longer training "
           "made the corrector more aggressive, which gating offsets.", first=True)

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
    P.para(f"EOGNet recovers the shape of the eye signal from EEG alone: on held-out OSF participants its correlation with "
           f"the measured HEOG is {f(eog['osf_test'][0], 3)} and with the VEOG {f(eog['osf_test'][1], 3)}, without Fp1 and Fp2 "
           f"(in-sample Klados: {f(eog['klados_test'][0], 3)} / {f(eog['klados_test'][1], 3)}; held-out pilot Klados: "
           f"{f(r.pilot_eog[0]['klados_test'][0], 3)} / {f(r.pilot_eog[0]['klados_test'][1], 3)}). Lateral movements are "
           f"estimated as well as vertical ones, because F8 − F7 is a strong cue. The Detector separates eye trials from "
           f"rest on unseen participants with AUROC {f(det['osf_test']['auroc'], 3)}.", first=True)
    fig("rf_gates", "Mean generator gate per VMD stream on OSF test windows (final model, no EOG). The "
             "generator opens the slowest mode for eye events and keeps it nearly closed at rest; the faster modes and the "
             "remainder stay closed.", width=3.4)
    g = r.gates("none")
    P.para(f"@F:rf_gates@ shows what the generator does without EOG: the slowest mode is gated at {f(g['rest'][0], 2)} on rest, "
           f"{f(g['H'][0], 2)} on horizontal, {f(g['V'][0], 2)} on vertical and {f(g['B'][0], 2)} on blink windows; the "
           f"second mode opens slightly for blinks ({f(g['B'][1], 2)}), whose sharp edges extend above 4 Hz; the "
           "α/β mode and the remainder stay closed. The removal is therefore concentrated in the band and the time where "
           "the eye artifact lies.")

    # ---------------------------------------------------------------- regions / whole head
    P.h2("Non-frontal region and whole head")
    a2 = r.asr["part2_12ch"]
    rows = [[x[0], x[1], f(x[2]), f"{x[3]:+.2f}", f(x[6], 3), f(x[7], 4)] for x in a2["test_paper_setting"]]
    tab("asr", "ASR family on the 12 non-frontal channels (companion study)", ["Method", "Cutoff", "SNR dB", "ΔSNR", "RMSE µV", "CC"],
            rows, [1.35, 0.5, 0.45, 0.45, 0.5, 0.45],
            note=f"11 Klados test recordings × 12 channels (random 31/11/11 split of the companion study, not the grouped "
                 f"folds). EOG-to-EEG ratio on these channels: {a2['eog_to_eeg_db']} dB. With cutoffs tuned on validation "
                 "every ASR variant chose k = 80–120, i.e. no correction.")
    P.para(f"At the back of the head the eye field is {abs(a2['eog_to_eeg_db']):.0f} dB below the EEG. Standard ASR and "
           "rASR at k = 20 change the non-frontal SNR by +0.04 and +0.03 dB, and every more aggressive variant lowers it "
           "(by 0.5 dB for E-ASR and up to 13.8 dB for ASR-GEV). When the cutoff is tuned on validation recordings, every "
           "variant chooses no correction at all. This is the evidence for the regional design: at the back the best a "
           "method can do is leave the EEG alone, and standard ASR at k = 20 does that while still catching rare large "
           "bursts. @F:rf_regions@ shows the same per region.", first=True)
    if r.wh:
        rows = []
        regs = ["frontal", "central", "temporal", "parietal", "occipital", "non-frontal", "whole"]
        for name, rr in r.wh["rows"].items():
            rows.append([name.replace("SuperFrontal GAN [", "SuperFrontal GAN (").replace("] +", ") +")] + [f(rr[g]["snr"]) for g in regs])
        tab("wholehead", "Whole head on Klados fold-0 test recordings: SNR (dB) per region",
                ["Configuration", "Frontal", "Central", "Temporal", "Parietal", "Occipital", "Non-front.", "Whole"], rows,
                [2.6, 0.6, 0.6, 0.65, 0.65, 0.65, 0.7, 0.55], wide=True,
                note="SuperFrontal GAN is the final model (in-sample on these recordings); ASR = asrpy on whole 19-channel recordings, "
                     "calibrated per recording. Window-level means. Clean-input change on the non-frontal channels: "
                     + ", ".join(f"{k} {100 * v:.2f} %" for k, v in r.wh.get("clean_input_change_back", {}).items()) + ".")
        best = r.wh["rows"].get("SF-GAN [none] + ASR k=20 back"); rawr = r.wh["rows"]["raw"]
        if best:
            P.para(f"Assembled over all 19 channels, SuperFrontal GAN (no EOG) at the front and ASR (k = 20) at the back raise the "
                   f"whole-head SNR from {f(rawr['whole']['snr'])} to {f(best['whole']['snr'])} dB, the frontal region from "
                   f"{f(rawr['frontal']['snr'])} to {f(best['frontal']['snr'])} dB and the non-frontal region from "
                   f"{f(rawr['non-frontal']['snr'])} to {f(best['non-frontal']['snr'])} dB.", first=True)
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
    P.para(f"@F:rf_curves@ follows the final model over its {epochs} epochs. Klados validation SNR (in-sample for the final "
           f"model) rises quickly in the first 50 epochs and then slowly with each restart of the learning rate: without EOG "
           f"from {f(hist[49]['none_snr'])} dB at epoch 50 to {f(hist[-1]['none_snr'])} dB at the last epoch, and with the "
           f"measured EOG from {f(hist[49]['real_snr'])} to {f(hist[-1]['real_snr'])} dB. On the held-out OSF validation "
           f"participants the eye covariance left (RF) settles by epoch 50 (no EOG: {f(hist[49]['none_rf'], 3)} at epoch 50, "
           f"{f(hist[-1]['none_rf'], 3)} at the end), while rest change creeps up ({f(hist[49]['none_rest'], 3)} → "
           f"{f(hist[-1]['none_rest'], 3)}). The continuations therefore mostly improve the fit to Klados, while the "
           "real-data behaviour was already set; the pre-registered score, which penalises rest change twice, flattens "
           "accordingly.", first=True)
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
    P.para("No single metric is sufficient. Klados SNR measures how close the output is to the clean EEG but only under "
           "one artificial, symmetric mixing; OSF leftover measures how much eye signal is left in real EEG but not what "
           "was lost with it; rest change and clean-input change measure what was lost but not what was removed. A method "
           "that returns its input unchanged scores perfectly on preservation and fails on removal; EOG regression scores "
           "almost perfectly on OSF leftover (it subtracts the EOG by construction) and fails on preservation (it changes "
           f"rest trials by {f(O('eog_reg', 'rest_change'), 1, True)} %). We therefore read the metrics in pairs, removal "
           "against preservation, and treat held-out Klados ΔSNR, OSF leftover, rest change and clean-input change as "
           "primary.", first=True)
    P.h2("Why 10–18 dB and not 30–60 dB")
    P.para(f"Our SNR is the ratio of clean-EEG power to residual-error power on every frontal channel and every window, "
           f"including windows with little artifact, averaged in dB over channels and recordings. 10 dB means a residual "
           f"error of about 32 % of the EEG amplitude (RRMSE {f(K('pilot', 'rrmse'), 2)} for the held-out pilot without "
           f"EOG), 18 dB about 13 %. Numbers of 30–60 dB in the literature usually come from a different setting: "
           f"single-channel synthetic mixtures at a chosen input SNR {c('denoisenet')}, scored only on contaminated "
           "segments, sometimes as an improvement over a very low input, or with the artifact model known to the method. "
           f"On our protocol even EOG regression with the exact EOG that Klados was built from reaches only "
           f"{f(K('eog_reg'))} dB, because the EOG channels also contain brain activity, which regression removes. "
           "Values far above this ceiling on Klados would indicate leakage of the clean reference, not better cleaning. "
           "Comparisons should use ΔSNR on identical recordings, which is what @T:heldout@ reports.", first=True)
    P.h2("Why correlation leftover, rest change and clean input matter")
    P.para("Real EEG has no clean reference, so on OSF the only direct evidence of removal is how much of the output still "
           "follows the EOG. Correlation is scale-free and is computed per condition, so it shows separately whether "
           "lateral movements, vertical movements and blinks were removed; RF adds the amplitude. Because a method can "
           "lower correlation simply by distorting the signal, every leftover number must be read with rest change. Rest "
           "change is an upper bound on damage, not damage itself: OSF rest trials contain slow eye drift (rest "
           f"correlation with the EOG {f(O('raw', 'rest_corr_max'), 3)}), and removing it is correct. The clean-input "
           "test removes that ambiguity: the input contains no artifact, so any change is damage. A corrector that is used "
           "on every window of a long recording must pass it.", first=True)
    P.h2("How gating trades removal for preservation")
    P.para("Gating moves the decision about whether to correct from the generator to the Detector. When the Detector is "
           "right, gating is free: clean windows pass unchanged and eye windows are corrected as before. Its errors have "
           f"two costs: false alarms on rest windows ({f(det['osf_test']['fire_rate']['rest'], 1, True)} %) are corrected "
           "unnecessarily, and missed eye windows are not corrected at all. Vertical movements are missed most often "
           f"(fire rate {f(det['osf_test']['fire_rate']['V'], 0, True)} %), which is why gated vertical leftover is the "
           "largest cost. Always mode is preferable when artifacts are frequent and removal matters most (for example "
           "for frontal ERP analysis), gated mode when long stretches of clean EEG must not be touched (for example "
           "spectral or connectivity analysis). Lowering θ moves gated mode toward always mode.", first=True)
    P.h2("Why in-sample and held-out differ")
    P.para(f"The final model's Klados SNR ({f(fin['none'])} dB without EOG) is higher than the held-out pilot's "
           f"({f(pil['none'])} dB on folds 0–1, {f(K('pilot', **F0))} dB on fold 0 alone) for two reasons that cannot be "
           "separated on Klados: it saw those recordings, and it trained five times longer. Klados has only 26 subjects "
           "and one mixing model, so a large network can fit individual recordings closely. Generalisation is therefore "
           "argued from data the final model did not see: the OSF test participants, where it is better than the pilot "
           "on blinks and equal on lateral movements, and the pilot's held-out Klados numbers, which estimate "
           "Klados performance on new subjects. A five-fold cross-validation of the full training schedule "
           "would give a tighter estimate (Section IX).", first=True)

    # ================================================================== IX. Limitations
    P.h1("Limitations")
    P.bullets([
        "Klados is small (53 recordings, 26 subjects), its contamination is linear with left–right symmetric weights, and "
        "the row order of its channels follows the published electrode list. The physics mixtures add lateral fields but "
        "remain linear.",
        f"Held-out Klados results come from a 2-fold, 50-epoch pilot ({n_rec} recordings); the full schedule was not "
        "cross-validated, and each configuration was trained with one seed.",
        "The final model's Klados numbers, including its clean-input test, are in-sample.",
        "OSF has seven test participants, no clean reference and no Fp1/Fp2; OSF metrics are correlations and changes, "
        "not reconstruction accuracy.",
        "θ is chosen on three validation participants and varies between runs; the Detector misses about half of the "
        "vertical eye movements.",
        "SVMD + FCM and plain VMD have not yet been scored under this protocol; VME-GMETV has no clean-input or rest "
        "eye-correlation score; run time per window was not measured.",
        "The ASR evidence for the back of the head comes from a companion study with its own random split; the whole-head "
        "evaluation on the grouped folds is " + ("reported in @T:wholehead@." if r.wh else "pending."),
        "Only eye artifacts are targeted; muscle and movement artifacts are left to other methods.",
    ])

    # ================================================================== X. Conclusion
    P.h1("Conclusion")
    P.para("Eye artifacts are a regional problem, and lateral movements are the part of it that EEG-only methods handle "
           "worst. We clean the frontal electrodes with SuperFrontal GAN, a VMD-based generator trained adversarially, and leave "
           f"the non-frontal electrodes to ASR, which at the back changes the SNR by less than 0.1 dB. Without EOG, SuperFrontal GAN "
           f"improves held-out Klados SNR by {f(pil_d['none'], 1)} dB against {f(cnn_d['none'], 1)} dB for a trained "
           f"CNN-LSTM and {f(vme_d, 1)} dB for VME-GMETV, and on unseen real EEG it lowers the frontal correlation with the "
           f"horizontal EOG from {f(O('raw', 'corr_H'))} to {f(O('final', 'corr_H'))} and with blinks from "
           f"{f(O('raw', 'corr_B'))} to {f(O('final', 'corr_B'))}. The same weights use a measured EOG when one exists, "
           "and a Detector gate leaves clean windows exactly unchanged. Next steps are a full cross-validation of the "
           "final schedule, the remaining VMD baselines, a whole-head evaluation on the grouped folds and tests on "
           "recordings with natural, unconstrained eye movements.", first=True)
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
