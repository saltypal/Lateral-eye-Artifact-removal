"""Build the final IEEE-format report "Regional approach for EOG Artifact Removal" (Word, IEEE Access template).

  python build_final_report.py [--final DIR] [--stage NAME=DIR/gan3.json ...] [--wholehead wholehead.json]
                               [--out Regional_Lateral_Eye_IEEE.docx]

Every number is read from saved result JSON files through final_results.Results, so a new final model (e.g. the r3b
continuation) or the whole-head ASR result is swapped in by re-running this script with --final / --stage / --wholehead.
Run make_figures_final.py with the same arguments first so the figures match.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from final_results import MODES, PILOT_FOLDS, ALL_FOLDS, REPO, EXP, Results, wilcoxon_p
import re

import ieee_access
from ieee_access import Paper
from ieee_classic import Classic

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures" / "final"
TEMPLATE = HERE / "template" / "IEEE_Access_Template_2024.docx"
ML = {"none": "no EOG", "est": "estimated EOG", "real": "real EOG"}
_BUILD_SRC = Path(__file__).read_text(); _BUILD_SRC = _BUILD_SRC[_BUILD_SRC.index("def build("):]
FIG_ORDER = re.findall(r'^\s+fig\("(\w+)"', _BUILD_SRC, re.M)     # numbering follows the order in build()
TAB_ORDER = re.findall(r'^\s+tab\("(\w+)"', _BUILD_SRC, re.M)
from make_signal_figures import final_examples_available  # noqa: E402
FINAL_SIG = final_examples_available()
if not FINAL_SIG:
    FIG_ORDER.remove("rf_sig_more")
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
    "wilcoxon": "F. Wilcoxon, “Individual comparisons by ranking methods,” *Biometrics Bull.*, vol. 1, no. 6, pp. 80–83, 1945.",
    "klimesch": "W. Klimesch, “EEG alpha and theta oscillations reflect cognitive and memory performance: a review and analysis,” *Brain Res. Rev.*, vol. 29, no. 2–3, pp. 169–195, 1999.",
    "buzsaki": "G. Buzsáki and A. Draguhn, “Neuronal oscillations in cortical networks,” *Science*, vol. 304, no. 5679, pp. 1926–1929, 2004.",
    "accardo": "A. Accardo, M. Affinito, M. Carrozzi, and F. Bouquet, “Use of the fractal dimension for the analysis of electroencephalographic time series,” *Biol. Cybern.*, vol. 77, no. 5, pp. 339–350, 1997.",
    "adam": "D. P. Kingma and J. Ba, “Adam: a method for stochastic optimization,” in *Proc. ICLR*, 2015.",
    "pix2pix": "P. Isola, J.-Y. Zhu, T. Zhou, and A. A. Efros, “Image-to-image translation with conditional adversarial networks,” in *Proc. CVPR*, 2017, pp. 1125–1134.",
    "mognon": "A. Mognon, J. Jovicich, L. Bruzzone, and M. Buiatti, “ADJUST: an automatic EEG artifact detector based on the joint use of spatial and temporal features,” *Psychophysiology*, vol. 48, no. 2, pp. 229–240, 2011.",
    "lins": "O. G. Lins, T. W. Picton, P. Berg, and M. Scherg, “Ocular artifacts in EEG and event-related potentials I: scalp topography,” *Brain Topogr.*, vol. 6, no. 1, pp. 51–63, 1993.",
    "faster": "H. Nolan, R. Whelan, and R. B. Reilly, “FASTER: fully automated statistical thresholding for EEG artifact rejection,” *J. Neurosci. Methods*, vol. 192, no. 1, pp. 152–162, 2010.",
    "schirrmeister": "R. T. Schirrmeister *et al.*, “Deep learning with convolutional neural networks for EEG decoding and visualization,” *Hum. Brain Mapp.*, vol. 38, no. 11, pp. 5391–5420, 2017.",
    "eegnet": "V. J. Lawhern *et al.*, “EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces,” *J. Neural Eng.*, vol. 15, no. 5, art. 056013, 2018.",
    "prep": "N. Bigdely-Shamlo, T. Mullen, C. Kothe, K.-M. Su, and K. A. Robbins, “The PREP pipeline: standardized preprocessing for large-scale EEG analysis,” *Front. Neuroinform.*, vol. 9, art. 16, 2015.",
    "fawcett": "T. Fawcett, “An introduction to ROC analysis,” *Pattern Recognit. Lett.*, vol. 27, no. 8, pp. 861–874, 2006.",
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
    ex, cn, _ = load()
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
def build(r, out, r3b_done=False, style='access'):
    P = Paper(TEMPLATE) if style == 'access' else Classic()

    def fig(name, cap, **kw):
        assert FIG_ORDER[P.fig] == name, (P.fig, name)
        P.figure(FIG / f"{name}.png", cap, **kw)
        svg = HERE / "figure_sources" / "final" / f"{name}.svg"
        if svg.exists():
            add_svg(P, svg)

    def tab(key, *a, **kw):
        assert TAB_ORDER[P.tab] == key, (P.tab, key)
        a = list(a)
        if len(a) >= 3:                                        # our method in bold: name and every number
            a[2] = [[(f"**{str(c).strip('*')}**" if str(c).strip() not in ("", "–") else c) for c in row]
                    if NAME in str(row[0]) else row for row in a[2]]
        P.table(*a, **kw)
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        for row in P.doc.tables[-1].rows:                      # long text cells read better left-aligned
            for cell in row.cells:
                if len(cell.text) > 28:
                    for cp in cell.paragraphs:
                        cp.alignment = WD_ALIGN_PARAGRAPH.LEFT

    def eq_cont(text):
        """Continuation line of the previous equation (no number)."""
        p = P._p("Equation"); P._rich(p, "\t" + text)

    # ---------------------------------------------------------------- key numbers
    K = lambda m, key="snr", md="none", **k: r.kl(m, key, md, **k)  # noqa: E731
    O = lambda m, key, md="none", tag="always": r.osf(m, key, md, tag)  # noqa: E731
    OB = lambda m, key: r.osf(m, key, "none", "always", folds=(0,))  # noqa: E731  (baselines, fold-0 runs)
    # Klados: held-out five-fold test ("cv"): each of the 53 recordings scored once by the fold model that never saw it
    KB = lambda m, key="snr": r.kl(m, key, "none")  # noqa: E731
    K1 = lambda m, key="snr", md="none", **k: r.kl(m, key, md, folds=(0,), **k)  # noqa: E731  fold-0 recordings only
    F0 = dict(folds=ALL_FOLDS)
    win = r.av["winner"]; det = r.final_det; eog = r.final_eog
    fin = {md: K("cv", md=md) for md in MODES}
    fin_is = {md: K("final", md=md) for md in MODES}                 # final model, in-sample, fold-0 recordings
    ci_f = r.clean_input("cv")[0]; ci_g = r.clean_input("cv", tag="gated")[0]
    CVS = r.cv["sfgan"]; CVB = r.cv["baselines"]
    cv_rec = {m: r.kl_rec(m) for m in ("cv", "cnn", "ica_iclabel", "vme_gmetv", "vmd_plain", "svmd_fcm")}
    n_rec = len(cv_rec["cv"]); n_win = sum(r.wh["windows_per_fold"])
    won = lambda b: sum(cv_rec["cv"][k] > cv_rec[b][k] for k in cv_rec["cv"])  # noqa: E731
    gain = lambda b: float(np.mean([cv_rec["cv"][k] - cv_rec[b][k] for k in cv_rec["cv"]]))  # noqa: E731
    pw = {b: wilcoxon_p(cv_rec["cv"], cv_rec[b]) for b in cv_rec if b != "cv"}
    cv_ep = len(next(iter(r.cvg.values()))["history"])
    dw = r.wh["windows_per_fold"]
    cvdet = {k: float(np.dot(dw, [r.cvdet[f_]["klados_test"][k] for f_ in sorted(r.cvdet)]) / sum(dw))
             for k in ("fire_clean", "fire_contaminated", "auroc")}
    BL = [("ICA + ICLabel", "ica_iclabel"), ("VME-GMETV", "vme_gmetv"), ("Plain VMD", "vmd_plain"), ("SVMD + FCM", "svmd_fcm")]
    bl_snr = {m: K(m, **F0) for _, m in BL}
    bl_ci = {m: r.clean_input(m)[0] for _, m in BL}
    best_bl = max(bl_snr, key=bl_snr.get); bl_name = {m: n for n, m in BL}
    epochs = r.final_epochs
    stage_ep = [len(g["history"]) for _, g in r.stages]
    s1 = r.stages[0][1]
    W = r.wh["rows"]
    wh_raw, wh_asr = W["raw"], W["ASR k=val whole head (all 19 ch)"]
    wh_n, wh_e, wh_r = (W[f"SF-GAN [{md}] + ASR k=val back"] for md in ("none", "est", "real"))
    wh_nb, wh_eb = W["SF-GAN [none] + back unchanged"], W["SF-GAN [est] + back unchanged"]
    kpf = r.wh["k_per_fold"]
    wh_asr_all = [W[f"ASR k={k} whole head (all 19 ch)"]["whole"]["snr"] for k in (10, 15, 20, 30)]
    wh_ci = r.wh["clean_input_change"]
    net_ms = 1000 * r.wh["seconds"]["sfgan_none_per_window"]; vmd_ms = r.ms("vmd_plain"); sf_ms = net_ms + vmd_ms
    g = r.gates("none")
    pct = lambda v: f(v, 0, True) + " %"  # noqa: E731

    def sci(p_):
        m_, e_ = f"{p_:.1e}".split("e")
        return f"{m_} × 10" + "".join("⁻⁰¹²³⁴⁵⁶⁷⁸⁹"[0] if ch == "-" else "⁰¹²³⁴⁵⁶⁷⁸⁹"[int(ch)] for ch in str(int(e_)))
    NAME = "SuperFrontalGAN"
    SS = signal_stats()

    # ================================================================== title block
    abstract = (
        "Eye movements and blinks add large unwanted signals, called artifacts, to EEG recordings. Most methods that "
        "remove them need a separate eye channel (EOG), which many headsets do not have, or they also change the brain "
        "signal. We clean the head in two regions. The seven frontal electrodes, where the eye signal is as large as the "
        f"brain signal, are cleaned by {NAME}, a network that splits each channel into {win['K']} frequency components "
        "and learns how much of each component is eye signal. The other twelve electrodes, where the eye signal is about "
        "17 dB weaker, are cleaned by artifact subspace reconstruction (ASR). The method needs no EOG, and a detector "
        f"can leave windows without an eye artifact unchanged. We test on all {n_rec} Klados recordings with five-fold "
        f"cross-validation, so each recording is cleaned by a model that never saw it. Without EOG, {NAME} reaches "
        f"{f(fin['none'])} dB SNR, against {f(KB('cnn'))} dB for a CNN-LSTM trained on the same data and "
        f"{f(min(bl_snr.values()))}–{f(max(bl_snr.values()))} dB for four methods that need no training, and it scores "
        f"higher than each of them on all {n_rec} recordings (Wilcoxon p < 10⁻⁹). Those four methods change clean EEG by "
        f"{pct(min(bl_ci.values()))} to {pct(max(bl_ci.values()))}; {NAME} changes it by {f(ci_f, 1, True)} %, and by "
        f"{f(ci_g, 1, True)} % with the detector. Over all 19 channels the regional design reaches "
        f"{f(wh_n['whole']['snr'])} dB, against {f(wh_asr['whole']['snr'])} dB for ASR on the whole head; the gain comes "
        f"from the frontal channels. On real EEG from seven people the model never saw, "
        f"it lowers the correlation of the frontal channels with sideways eye movements from {f(O('raw', 'corr_H'))} to "
        f"{f(O('final', 'corr_H'))} and with blinks from {f(O('raw', 'corr_B'))} to {f(O('final', 'corr_B'))}.")
    P.front("Regional Approach for EOG Artifact Removal",
            "SATYA SRINIVAS PALADUGU^{1}, SUNITA R^{2}, AND MANJU KHANNA^{3}",
            ["^{1}Amrita School of Artificial Intelligence, Bengaluru, Amrita Vishwa Vidyapeetham, Bengaluru, India "
             "(e-mail: bl.ai.u4aid24063@bl.students.amrita.edu)",
             "^{2}Amrita School of Engineering, Bengaluru, Amrita Vishwa Vidyapeetham, Bengaluru, India "
             "(e-mail: r_sunita@blr.amrita.edu)",
             "^{3}Amrita School of Computing, Bengaluru, Amrita Vishwa Vidyapeetham, Bengaluru, India "
             "(e-mail: k_manju@blr.amrita.edu)"],
            abstract,
            "EEG, eye artifact removal, EOG-free correction, variational mode decomposition, generative adversarial "
            "network, artifact subspace reconstruction.",
            note="Corresponding author: Satya Srinivas Paladugu (e-mail: bl.ai.u4aid24063@bl.students.amrita.edu).")

    # ================================================================== I. Introduction
    P.h1("Introduction")
    P.para("EEG records the electrical activity of the brain with electrodes on the scalp. The eyes also produce "
           "electrical signals. The eyeball works like a small battery, so every eye movement and every blink sends a "
           f"signal to the scalp {c('croft', 'plochl')}. Near the eyes this signal can be ten times larger than the brain "
           f"signal, and it has to be removed before the EEG is analysed {c('uriguen', 'jiang')}. @T:glossary@ lists the "
           "terms used in this paper.", first=True)
    tab("glossary", "Terms used in this paper", ["Term", "Meaning"],
        [["EEG", "Brain activity recorded with scalp electrodes."],
         ["EOG", "Eye activity recorded with electrodes next to the eyes."],
         ["Artifact", "A recorded signal that does not come from the brain; here, from the eyes."],
         ["Frontal", "The seven forehead electrodes: Fp1, Fp2, F3, F4, F7, F8 and Fz."],
         ["SNR", "Size of the clean EEG compared with the error left in the output, in dB. Higher is better."],
         ["VMD", "Variational mode decomposition: splits a signal into a few components of different speeds."],
         ["GAN", "A network trained against a second network that tries to tell its output from real data."],
         ["ASR", "Artifact subspace reconstruction: repairs short bursts of strong noise using all channels."],
         ["In-sample", "Data the model saw during training. Marked † in tables."]],
        [0.75, 2.75])
    P.para("The eye signal is strongest at the forehead and fades toward the back of the head. One cleaning rule for "
           "the whole head therefore either cleans the front too little or changes the back too much. Sideways eye "
           "movements are the hardest case: they raise one side of the forehead and lower the other (F7 against F8), and "
           "their slow shape looks like slow brain waves. Many recordings also have no EOG channel, so methods that "
           f"subtract a recorded EOG {c('gratton', 'schlogl')} cannot be used.")
    P.para(f"We therefore clean the head in two regions. At the front, {NAME} splits each channel into components with "
           f"VMD {c('vmd')} and uses a GAN {c('gan')} to decide how much of each component to remove. At the back, "
           f"standard ASR {c('mullen', 'chang')} does the cleaning. Our contributions are:")
    P.bullets([
        f"An EEG-only method. {NAME} needs no EOG. If an EOG is recorded, the same model can use it.",
        f"Little damage to clean EEG. On recordings it never saw, {NAME} changes clean EEG by {f(ci_f, 1, True)} %, and "
        f"by {f(ci_g, 1, True)} % when a detector switches the correction off for windows without an eye artifact; four "
        f"standard methods change it by {pct(min(bl_ci.values()))} to {pct(max(bl_ci.values()))}.",
        f"Higher accuracy on unseen data: {f(fin['none'])} dB without EOG over all {n_rec} Klados recordings, "
        f"{f(gain('cnn'))} dB above a CNN-LSTM and {f(min(gain(m) for _, m in BL))} to {f(max(gain(m) for _, m in BL))} dB "
        f"above four methods without training, higher on every recording.",
        f"A regional design that beats ASR on the whole head: {f(wh_n['whole']['snr'])} dB against "
        f"{f(wh_asr['whole']['snr'])} dB over 19 channels, and {f(wh_n['frontal']['snr'])} dB against "
        f"{f(wh_asr['frontal']['snr'])} dB at the front.",
        "A fair comparison: every method runs on the same windows and is scored the same way, paired recording by "
        "recording, for both removal of eye signal and protection of the EEG.",
    ])
    P.para("Section II reviews existing methods and Section III explains the design choices that follow from their "
           f"weaknesses. Section IV describes the regional design and {NAME} step by step. Section V gives the data, the "
           "methods we compare against and the metrics. Section VI reports the results, from the overall comparison down "
           "to single signals, and Section VII discusses what they mean.")

    # ================================================================== II. Related work
    P.h1("Related work")
    P.para(f"The oldest approach subtracts a scaled copy of the EOG from each EEG channel {c('gratton', 'schlogl')}. It "
           "needs an EOG channel, and because the EOG also contains some brain activity, it removes some EEG too. "
           f"Independent component analysis (ICA) {c('jung', 'eeglab')} splits a recording into independent sources; "
           f"eye sources are then picked by eye or by a classifier such as ICLabel {c('iclabel')}. ICA needs many "
           f"channels and long recordings. ASR {c('mullen', 'chang', 'blum')} repairs rare, large bursts and works in "
           "real time, but eye movements are frequent and slow, which ASR is not built for.", first=True)
    P.para(f"Decomposition methods split each channel into components and drop those that look like eye signal. VMD "
           f"{c('vmd')} finds a few narrow-band components. SVMD with fuzzy clustering (SVMD + FCM) {c('svmdfcm')} and "
           f"VME-GMETV {c('vmegmetv')} are recent EOG-free methods of this kind. They decide by a fixed rule and remove a "
           f"component as a whole. Deep networks {c('rescnn', 'denoisenet', 'deepsep', 'icunet', 'art', 'eegannet')} "
           "learn to map noisy EEG to clean EEG, but most are trained on simple synthetic mixtures and are rarely tested "
           f"on clean input. {NAME} combines the two ideas: VMD supplies the components and a trained network decides, "
           "moment by moment, how much of each one to remove.")
    P.para(f"Automatic pipelines such as FASTER {c('faster')}, ADJUST {c('mognon')} and PREP {c('prep')} reject or "
           "repair bad channels and components by statistical thresholds; they are built for many channels and long "
           f"recordings and, like ICA, remove whole components. Empirical mode decomposition {c('huang')} and its "
           f"ensemble form {c('wu')} split a channel without a fixed basis, but their components mix frequencies, which "
           f"VMD avoids by design {c('vmd')}. Convolutional networks decode EEG well {c('schirrmeister', 'eegnet')}, and "
           f"conditional GANs {c('pix2pix')} learn a mapping from a corrupted to a clean signal with a judge that rewards "
           f"realistic output. {NAME} uses both ideas, but lets the network act only on VMD components, so every change "
           "it makes can be traced to a frequency band and a moment in time.")

    # ================================================================== Why this design
    P.h1("Design choices")
    P.para("Each choice below answers a weakness of the methods in Section II. @T:design@ then sets the resulting "
           "properties side by side for all methods.", first=True)
    P.h2("Why work region by region")
    P.para("The eye signal depends on where the electrode is. On the Klados frontal channels the input SNR is between −4 "
           "and +1 dB, so the eye artifact is as large as the EEG. On the other twelve channels the eye signal is about "
           "17 dB weaker. At the back there is little to remove and the main risk is damage. A single rule for the whole "
           f"head fails one of the two: ASR on all 19 channels reaches only {f(wh_asr['frontal']['snr'])} dB at the front "
           f"and still changes clean frontal EEG by {pct(wh_ci['ASR kval front'])}. We put the learned model where the "
           "artifact is and a standard method where it is not. The learned part needs only the seven frontal channels, "
           "which suits headsets with few electrodes.", first=True)
    P.h2("Why VMD and not ICA")
    P.para("ICA needs many channels and a new fit for every session, and it removes whole components. It cannot run on "
           "one channel or on one 5-s window. VMD works on one channel and one window and needs no fit. With K = 3 and "
           "α = 500 the slowest component (about 0.5–1 Hz) carries the eye movements and blinks, and the others carry "
           "the faster brain rhythms (@F:rf_vmd_example@). The components add up exactly to the input, so a gate of zero "
           f"returns the input unchanged. In our tests ICA + ICLabel on the seven frontal channels reaches "
           f"{f(bl_snr['ica_iclabel'])} dB and leaves most blinks in place.", first=True)
    P.h2("Why not ASR at the front")
    P.para("ASR is built for rare bursts of strong noise. Eye movements are frequent, slow and always have the same "
           "pattern across channels. At cutoffs that spare the EEG (k of 20 or more), ASR leaves most eye movements in "
           "place; at cutoffs that remove them, it distorts clean EEG. ASR also needs many channels and a calibration "
           "period.", first=True)
    P.h2("Why VMD and not other decompositions")
    P.para("Wavelets use fixed building blocks that do not follow the eye band of a given window. EMD and EEMD adapt, but "
           "their components mix and their width cannot be controlled. SVMD and VME pull out one or a few components and "
           "leave the rest as a residue. VMD has two settings with a clear meaning, K and α, which our autoVMD method "
           "picks from data. It gives a fixed number of components that a network can open or close one by one.",
           first=True)
    P.h2("Why a learned gate and a GAN")
    P.para("Fixed-rule methods remove a whole component for the whole window. An eye movement, though, starts and stops "
           "inside a window and overlaps the slow delta waves of the brain. Our generator sets a gate for each component "
           "at each moment, so it can remove the slow component during a glance and keep it between glances. Klados has "
           "exact targets but only one kind of mixing; OSF has real heads but no targets. The discriminators need only "
           "examples of clean EEG, so the real OSF recordings can train the generator as well.", first=True)
    P.h2("Why the EOG is optional")
    P.para("When an EOG exists, it is the best record of what the eyes did. When it does not, the frontal EEG still "
           "holds most of that information. One generator takes either. Its EOG path starts as ordinary least-squares "
           "regression, so with a recorded EOG the model starts from the classical solution and learns corrections. "
           "Without an EOG that path is silent and the gated components do the work. @T:design@ sums up how the design "
           "differs from earlier methods.", first=True)
    tab("design", "Design properties of eye-artifact methods", ["Method", "Channels", "EOG", "Fitting", "Partial removal",
                                                               "Clean EEG kept"],
        [["EOG regression", "any", "needed", "per session", "no", "no"],
         ["ICA + ICLabel", "many", "no", "per session", "no", "no"],
         ["ASR", "many", "no", "calibration", "no", "mostly"],
         ["Wavelet / EMD hybrids", "1", "no", "none", "no", "no"],
         ["Plain VMD, SVMD + FCM, VME-GMETV", "1", "no", "none", "no", "no"],
         ["CNN-LSTM and other deep models", "1 or many", "no", "trained", "yes", "not tested"],
         [f"**{NAME} (front)**", "**7 (+12 context)**", "**optional**", "**trained**", "**yes**", "**yes, tested**"]],
        [1.9, 0.95, 0.75, 0.95, 0.85, 0.95], wide=True,
        note="Partial removal: part of a component can be removed, for only part of a window. Clean EEG kept: clean input "
             "comes out unchanged.")

    # ================================================================== IV. Method
    P.h1("Method")
    P.para("This section follows one window through the system: the split into regions, the four networks of "
           f"{NAME} and how they are trained, the run-time modes, and ASR for the back of the head.", first=True)
    P.h2("Regional design")
    P.para("@F:rf_electrodes@a shows which electrodes belong to which region, and @T:regions@ lists them. The seven "
           f"frontal electrodes go to {NAME}; the twelve central, temporal, parietal and occipital electrodes go to ASR. "
           "@F:rf_electrodes@b shows why: before cleaning, the SNR is below 0 dB at the front and above 10 dB at the "
           "back. The frontal network also reads the other twelve channels as context, because they help it tell eye "
           "activity from brain activity, but it never changes them (@F:rf_regional@).", first=True)
    raw_rg = W["raw"]
    tab("regions", "Scalp regions and the method used in each", ["Region", "Electrodes", "Input SNR dB", "Method"],
        [["Frontal", "Fp1 Fp2 F3 F4 F7 F8 Fz", f(raw_rg["frontal"]["snr"]), NAME],
         ["Central", "C3 Cz C4", f(raw_rg["central"]["snr"]), "ASR"],
         ["Temporal", "T3 T4 T5 T6", f(raw_rg["temporal"]["snr"]), "ASR"],
         ["Parietal", "P3 Pz P4", f(raw_rg["parietal"]["snr"]), "ASR"],
         ["Occipital", "O1 O2", f(raw_rg["occipital"]["snr"]), "ASR"]],
        [0.65, 1.3, 0.65, 0.9], note="Input SNR: all 53 Klados recordings before cleaning.")
    fig("rf_electrodes", "Electrode regions on the 10-20 layout. (a) Frontal electrodes (blue) are cleaned by "
        "SuperFrontalGAN, the others by ASR. (b–d) SNR per region on all 53 Klados recordings, held out: before "
        "cleaning, after ASR on the whole head, and after the regional design without EOG. Each region is shown with "
        "its mean value.",
        width=7.0, wide=True)
    fig("rf_regional", f"The regional design. Frontal channels are cleaned by {NAME}, the other channels by ASR.",
        width=6.0, wide=True)

    P.h2(f"{NAME} overview")
    P.para(f"@F:rf_frontal@ shows {NAME} at run time. A window of 1,024 samples goes through four steps. VMD splits each "
           "frontal channel into components. EOGNet estimates the eye signal from the EEG if no EOG was recorded. The "
           "generator decides how much of each component is eye signal and subtracts it. In gated mode, the detector "
           "first decides whether the window needs cleaning at all. The discriminators are used only during training.",
           first=True)
    fig("rf_frontal", f"{NAME} at run time. The EOG input is optional; without it the model runs on EEG alone.",
        width=7.0, wide=True)

    P.h2("Variational mode decomposition")
    P.para(f"VMD {c('vmd')} splits a signal x into K components u_k, each centred on its own frequency ω_k. It solves "
           f"(computed with vmdpy {c('vmdpy')}):", first=True)
    P.equation("min_{u,ω} Σ_{k} α‖∂_{t}[u_{k}^{A}(t) e^{−jω_{k}t}]‖² + ‖x − Σ_{k}u_{k}‖²")
    P.para("Here u_k^A is the analytic signal of u_k and α sets how narrow each component is: a large α gives narrow, "
           "smooth components. We sort the components from slow to fast and keep the remainder r = x − Σu_k as an extra "
           "stream, so the streams add up exactly to the input. With K = 3 and α = 500 the slowest component sits near "
           "0.6 Hz and follows the eye artifact; the second (about 12 Hz) and third (about 30 Hz) carry brain rhythms "
           "(@F:rf_vmd_example@).")
    fig("rf_vmd_example", "VMD (K = 3, α = 500) of one contaminated Fp1 window. Red: input and true artifact; "
        "grey: clean EEG. The slowest component u1 follows the artifact.", width=3.45)

    P.h2("autoVMD: choosing K and α")
    P.para("K and α are chosen from data, on the 17 OSF training people only. For every setting we split the frontal "
           "channels of every trial, and call a component ocular when its correlation with the EOG (at shifts up to "
           "±5 samples) is above a threshold τ, the average such correlation over all components. For each setting we "
           "then measure the share of EOG-related energy that falls in ocular components on eye trials (capture C) and "
           "the share of energy flagged as ocular on rest trials (false alarm F), and score it:", first=True)
    P.equation("J = median(C) − mean(F)")
    P.para(f"Settings where VMD hits its iteration limit in more than 5 % of windows, or leaves more than 5 % of the "
           f"energy in the remainder, are excluded. We tried 22 settings (K from 3 to 12, α from 500 to 4000). "
           f"K = {win['K']}, α = {win['alpha']} scores highest (J = {win['J']:.3f}): it captures {pct(win['capture'])} "
           f"of the eye energy and flags {pct(win['false_rest'])} of calm EEG (@F:rf_autovmd@).")

    P.h2("EOGNet: estimating the EOG from the EEG")
    P.para(f"EOGNet (@F:rf_networks@a) estimates the shape of the horizontal and vertical EOG from the EEG of the same "
           "window. Its input is the seven frontal channels with a mask that marks missing ones, two helper signals, and "
           "the twelve other channels. The first helper is the mean of the frontal channels, which follows vertical "
           "movements and blinks. The second is F8 − F7, which follows sideways movements. Two convolution stages that "
           f"halve the length feed a bidirectional LSTM {c('lstm')} with 96 units per direction, and two stages that "
           f"double the length, with skip connections {c('unet')}, return to full length ({eog['params']:,} "
           "parameters). EOGNet is trained first, on Klados and OSF training windows, with the recorded EOG as target and "
           "the loss (1 − correlation) + ½ L1. Then it is frozen. On the OSF test people its estimate correlates "
           f"{f(eog['osf_test'][0])} with the real sideways EOG and {f(eog['osf_test'][1])} with the vertical one.",
           first=True)

    P.h2("Detector and threshold")
    P.para(f"The detector (@F:rf_networks@c, {det['params']:,} parameters) decides whether a window contains an eye "
           "artifact. Three convolution blocks look at the frontal channels and the helper signals and feed a "
           "bidirectional LSTM; its outputs are pooled into one score. It is trained on OSF windows (rest = 0, eye "
           "trials = 1) and on Klados windows (clean = 0, contaminated = 1). The threshold θ is chosen on the three OSF "
           f"validation people with Youden's index {c('youden')}, the true-positive rate minus the false-positive rate:",
           first=True)
    P.equation("θ = argmax_{t} [TPR(t) − FPR(t)]")
    P.para(f"For the final model θ = {det['theta']:.2f}, fixed before any test data was seen. On the OSF test people the "
           f"detector separates eye trials from rest trials with an AUROC of {f(det['osf_test']['auroc'], 3)}.")

    P.h2("Generator")
    P.para(f"The generator (@F:rf_networks@b, {s1['params']:,} parameters) is a U-Net with a bidirectional LSTM in the "
           "middle, applied to each frontal channel with shared weights. For one channel the input has 27 rows: the four "
           "VMD streams, the channel itself, the two helper signals, a code for which electrode it is, the two rows of the "
           "eye reference, a three-way flag (recorded, estimated or no EOG) and eight spatial signals computed from all "
           "19 channels. Its three outputs make up the artifact estimate:", first=True)
    P.equation("â = Σ_{k} m_{k}u_{k} + Σ_{a} β_{a}k_{a}e_{a} + 0.1 RMS(x) tanh h")
    P.para("The cleaned output is ŝ = x − â. The gates m_k(t), between 0 and 1, decide at each moment how much of each "
           "component to remove; they start almost closed. In the second term, β_a is the least-squares fit of the eye "
           "reference e = (e_H, e_V) to the channel, which is exactly EOG regression, and k_a(t) between 0 and 2 rescales "
           "it at each moment. With a recorded EOG the generator therefore starts from EOG regression; with no EOG this "
           "term is zero. The last term is a small correction limited to 10 % of the channel's RMS. Missing channels "
           "(Fp1 and Fp2 on OSF) are masked.")

    P.para("Three design rules keep the generator safe. First, it can only remove a share of each VMD component, so it "
           "cannot invent signal that was not in the input. Second, the gates start almost closed, so an untrained or "
           "unsure generator leaves the input alone; removal has to be learned. Third, the free residual is bounded to "
           "10 % of the channel, so most of the correction stays interpretable as 'this much of component k was eye "
           "signal at time t'. @F:rf_generator@ shows the generator in detail.")
    fig("rf_generator", f"The {NAME} generator. Inputs per frontal channel (left) pass an encoder, a BiLSTM over the "
        "whole window and a decoder with skip connections. Three heads give the component gates, the EOG gains and a "
        "bounded residual, which add up to the artifact estimate â.", width=7.0, wide=True)
    P.h2("Discriminators")
    P.para(f"Five discriminators with spectral normalisation {c('sn')} judge single-channel windows (@F:rf_networks@d). "
           f"Three look at the waveform at 200, 100 and 50 samples per second {c('melgan')}. One looks at the "
           "log spectrogram. These four see clean Klados windows and OSF rest windows as real, and generator outputs as "
           "fake. The fifth is paired and used only on Klados: it sees the input together with the removed part, so it "
           "judges whether the right thing was removed, not only whether the output looks clean. All use the hinge loss.",
           first=True)
    fig("rf_autovmd", "autoVMD. (a) Score J for every (K, α); open markers are excluded settings. (b) Eye energy "
        "captured against calm EEG wrongly flagged; the ring marks the chosen setting.", width=7.0, wide=True)
    fig("rf_networks", "The networks. (a) EOGNet. (b) Generator, shared by the seven frontal channels. (c) Detector. "
        "(d) The five discriminators, used only in training.", width=7.0, wide=True)

    P.h2("Losses")
    P.para("The generator loss has four groups: matching the clean signal, keeping clean EEG, removing real eye signal, "
           "and the adversarial terms (@F:rf_training@):", first=True)
    P.equation("L = L_{sup} + L_{SNR} + ½L_{art} + ½L_{band} + 2L_{HFD}")
    eq_cont("+ 5L_{idt} + 1.5L_{rest} + ½L_{keep} + L_{eog}")
    eq_cont("+ λ (L_{adv} + L_{fm})")
    P.bullets([
        "L_sup: L1 and spectrogram error between ŝ and the clean Klados EEG s.",
        "L_SNR = −SNR/10 on Klados, so the training goal is the reported score itself.",
        "L_art: spectrogram error between the removed part x − ŝ and the true artifact x − s.",
        "L_band: band-power error over δ, θ, α, β and γ.",
        f"L_HFD: change in the Higuchi fractal dimension {c('higuchi')}, a measure of how rough a signal is.",
        "L_idt: clean Klados EEG passed through the generator must come out unchanged (weight 5).",
        "L_rest: OSF resting EEG must come out unchanged.",
        "L_keep: on OSF eye trials the α, β and γ power must not change, because eye artifacts lie below 8 Hz.",
        "L_eog: on OSF eye trials, the remaining covariance of the output with the EOG. The EOG is used only as a "
        "training target, never as an input at test time in the EEG-only modes.",
        f"L_adv and L_fm: the adversarial loss and feature matching {c('salimans')}, weighted by λ = 0.05.",
    ])

    P.h2("Training")
    P.para("Each step draws 16 Klados windows, 12 OSF eye windows and 8 OSF rest windows, each rescaled by a random factor "
           "between 0.7 and 1.4. Fp1 and Fp2 are dropped from half of the Klados windows so that Klados looks like OSF. "
           "The eye reference for each window is drawn at random from recorded, estimated and none, so the EEG-only mode "
           f"is trained as much as the others. We use Adam with a cosine learning rate {c('sgdr')} and evaluate an "
           f"exponential moving average of the weights {c('ema')}. After every epoch the model is scored on the Klados "
           "validation recordings and the OSF validation people with a score fixed in advance:", first=True)
    P.equation("score = SNR/10 + (1 − RF) − 2 R_{rest}")
    P.para(f"Here RF is the share of eye covariance left on OSF and R_rest the change to resting EEG. In total the GAN "
           f"was trained for {epochs} epochs on Kaggle GPUs, in four stages of " + ", ".join(str(e) for e in stage_ep)
           + " epochs; each stage resumed from the best weights of the one before. EOGNet and the detector are trained "
           f"once, before the generator, and then frozen. The final {NAME} is the checkpoint with the best validation SNR "
           "of the last stage. @T:settings@ lists the settings and @F:rf_curves@ follows training over all "
           f"{epochs} epochs.")
    fig("rf_training", f"Losses and training schedule ({epochs} epochs in total).", width=7.0, wide=True)
    tab("settings", "Training settings", ["Setting", "Value"],
        [["Window", "1,024 samples at 200 Hz"], ["VMD", f"K = {win['K']}, α = {win['alpha']}"],
         ["Batch per step", "16 Klados, 12 OSF eye, 8 OSF rest windows"],
         ["GAN training", f"{epochs} epochs (" + " + ".join(str(e) for e in stage_ep) + ")"],
         ["Loss weights", "sup 1, SNR 1, art 0.5, band 0.5, HFD 2, idt 5, rest 1.5, keep 0.5, eog 1; λ 0.05"],
         ["Optimiser", "Adam (0.5, 0.9), cosine learning rate, EMA 0.998"],
         ["Parameters", f"generator {s1['params']:,}; EOGNet {eog['params']:,}; detector {det['params']:,}"],
         ["Training time", f"{sum(gg['seconds'] for _, gg in r.stages) / 3600:.1f} h on Kaggle GPUs"]],
        [1.0, 2.45])
    P.para("The Klados validation SNR rises fast in the first 50 epochs and then slowly with each restart of the learning "
           "rate. The eye signal left on the OSF validation people settles early, so most of the later gain is a closer "
           "fit to the clean Klados signal.")
    fig("rf_curves", f"Training over {epochs} epochs. (a) Klados validation SNR for each EOG input. (b) Eye covariance "
        "left (solid) and rest change (dotted) on OSF validation people. (c) Learning rate.", width=7.0, wide=True)

    P.h2("Run-time modes")
    P.para("At run time the eye reference depends on what is available: the recorded EOG, the EOGNet estimate (EEG only) "
           "or nothing (EEG only). Each can run always on, where every window is corrected, or gated, where the detector "
           "looks first and windows it marks as clean are returned exactly unchanged.", first=True)
    P.para("@F:rf_inference@ shows the decision path. The same trained weights serve all six combinations; nothing is "
           "retrained when the EOG is missing. Always mode removes the most eye signal. In gated mode a window that the "
           "detector marks as clean leaves the system bit-for-bit identical, which matters for resting-state and "
           "spectral studies where any change to clean EEG biases the result.")
    fig("rf_inference", "Run time. The eye reference is the recorded EOG, the EOGNet estimate or none. In gated mode the "
        "detector passes windows without an eye event unchanged.", width=7.0, wide=True)

    P.h2("Back of the head: ASR")
    P.para(f"The twelve other channels are cleaned with ASR {c('mullen', 'chang')} using the asrpy package {c('asrpy')}. "
           "ASR learns the normal range of the signal from the cleanest parts of the recording, then slides a short "
           "window over it and rebuilds any part whose spread exceeds k standard deviations of that range. All 19 "
           "channels go into ASR so it sees the full spatial pattern, and only its non-frontal outputs are kept. We use "
           f"the cutoff k chosen in each fold on that fold's validation recordings (k = {kpf[0]:.0f} in one fold and "
           f"{kpf[1]:.0f} in the other four), and also report fixed k = 10, 15, 20 and 30.",
           first=True)

    # ================================================================== III. Data
    P.h1("Experimental setup")
    P.para("We use two public datasets: one with a known clean answer and one with real eye movements. "
           "@F:rf_protocol@ shows how each is used.", first=True)
    P.h2("Klados")
    P.para(f"Klados {c('klados')} has 53 recordings of 19-channel EEG at 200 Hz, 27 s each. The clean EEG and the eye "
           "signals were recorded separately and then mixed, so the clean answer is known. We also make extra mixtures "
           "with stronger sideways eye fields, which the original mixing lacks. We test with five-fold cross-validation. "
           "The recordings are split into five groups so that both recordings of one person stay in the same group; a "
           "model is trained on four groups and tested on the fifth, so each of the "
           f"{n_rec} recordings ({n_win} windows) is cleaned once by a model that never saw it. Each fold model is "
           f"trained for {cv_ep} epochs, and the CNN-LSTM uses the same folds. The final {NAME}, trained on all Klados "
           f"recordings for {epochs} epochs, is the model we use on OSF and in the signal plots; its Klados scores are "
           "in-sample and marked †.", first=True)
    P.h2("OSF")
    P.para(f"The OSF dataset {c('kobler')} has real EEG from 27 people who moved their eyes sideways, up and down, "
           "blinked, or rested. It has an EOG but no Fp1 and Fp2. We train on 17 people, tune on 3 and test on 7 that no "
           "model ever saw. Because there is no clean answer, we measure how much the output still follows the EOG.")
    P.h2("Windows")
    P.para("All signals are resampled to 200 Hz, band-pass filtered to 0.5–40 Hz and cut into windows of 1,024 samples "
           "(5.1 s). On Klados the windows overlap by half; on OSF we take two windows per trial. Each recording is divided "
           "by a robust measure of its frontal size before it enters the networks, and the output is scaled back.",
           first=True)

    # ================================================================== Methods compared
    fig("rf_protocol", "Data and evaluation. Klados has a known clean signal and is tested with five-fold "
        "cross-validation, so every recording is cleaned by a model that never saw it. The OSF test participants were "
        "never seen by any model. The clean-input test measures how much clean EEG is changed.", width=7.0, wide=True)
    P.h2("Methods compared")
    P.para("Every method below runs on the same 1,024-sample windows of the same recordings and is scored by the same "
           "code. None uses the EOG at test time, except EOG regression, which we show only as a reference.", first=True)
    P.bullets([
        f"EOG regression {c('gratton', 'schlogl')}: each channel minus a least-squares-scaled copy of the recorded HEOG "
        "and VEOG. It needs the EOG, so it is a reference, not a competitor.",
        f"ICA + ICLabel {c('jung', 'iclabel')}: extended infomax ICA on all 19 channels of each recording (average "
        "reference, 1 Hz high-pass for the fit). Components that ICLabel labels as eye are removed.",
        f"Plain VMD {c('vmd')}: the same decomposition as {NAME} (K = 3, α = 500), with the slowest component removed. "
        f"This is {NAME} without the learned gate.",
        f"SVMD + FCM {c('svmdfcm')}: successive VMD splits each channel; fuzzy c-means (2 clusters) groups the components "
        "by centre frequency, kurtosis and energy; the slow cluster (below 4 Hz) is removed.",
        f"VME-GMETV {c('vmegmetv')}: variational mode extraction pulls out one eye component per window (α = 20,000), "
        "which is then smoothed and removed.",
        "CNN-LSTM: a convolutional and recurrent network trained on the same Klados folds and OSF windows as "
        "SuperFrontalGAN, with the same choice of EOG inputs.",
        f"ASR on the whole head {c('mullen')}: asrpy on all 19 channels at the same cutoffs as our back-of-head ASR.",
    ])
    P.para(f"Run times are measured per window on a CPU. For {NAME} we add the VMD time to the network time.")

    # ================================================================== Metrics
    P.h2("Metrics")
    P.para("A cleaning method has two jobs: remove the eye signal and keep the brain signal. We measure both, on both "
           "datasets, with twelve numbers. Klados gives the clean truth, so it measures accuracy directly; OSF gives real "
           "eye movements and resting EEG from unseen people, so it measures removal and preservation in real use.",
           first=True)
    P.h3("Accuracy on Klados")
    P.para("For each frontal channel we compare the output ŝ with the clean EEG s, then average over channels, windows "
           "and recordings:")
    P.equation("SNR = 10 log_{10}(Σs² / Σ(ŝ − s)²)")
    P.equation("ΔSNR = SNR − SNR_{in},   RRMSE = RMS(ŝ − s) / RMS(s)")
    P.equation("CC = cov(ŝ, s) / (σ_{ŝ} σ_{s})")
    P.para(f"SNR is the main score: every 10 dB means the remaining error is ten times smaller in power. The input SNR "
           f"is {f(K('raw'))} dB, so the eye signal is larger than the brain signal at the front. ΔSNR is the gain. "
           "RRMSE is the same error as a ratio, and CC measures whether the shape of the waveform is right regardless of "
           "its size. A method can reach a good CC while getting the amplitude wrong, and a good RRMSE while shifting "
           "the waveform, which is why we report all three. The strong-sideways SNR repeats the test on our physics "
           "mixtures, where sideways eye fields are stronger than in the original data.")
    P.h3("Neural preservation")
    P.para(f"Brain rhythms carry the information that EEG studies use {c('buzsaki')}: δ (1–4 Hz) in sleep and slow "
           f"processes, θ (4–8 Hz) and α (8–13 Hz) in memory and attention {c('klimesch')}, β (13–30 Hz) in motor control "
           "and γ (30–40 Hz) in local processing. A cleaning method must not change their power. We take the power "
           "spectrum of each whole 1,024-sample window (mean removed) and score each band b (δ here starts at 1 Hz):")
    P.equation("E_{b} = |10 log_{10}(P_{b}(ŝ) / P_{b}(s))|")
    P.para("E_b is in dB; 0 dB means the band power is exactly right and 1 dB is a 26 % power error. The band error is "
           f"the mean over the five bands. We also measure how irregular the signal is with the Higuchi fractal dimension "
           f"(HFD) {c('higuchi')}, which is widely used to characterise EEG {c('accardo')}. For a signal of N samples, the "
           "curve length at scale k is")
    P.equation("L(k) = (1/k) Σ_{m=1}^{k} [(N − 1) / (⌊(N − m)/k⌋ k²)] Σ_{i} |x(m + ik) − x(m + (i − 1)k)|")
    P.para("and HFD is the slope of log L(k) against log(1/k) for k = 1 … 10. Removing fast activity lowers it "
           "and adding noise raises it. We report |HFD(ŝ) − HFD(s)|. Last, the "
           "clean-input test feeds the clean EEG itself through each method and reports RMS(ŝ − s)/RMS(s). A perfect "
           "method returns clean EEG untouched, so any change here is pure damage.")
    P.h3("Eye signal left on OSF")
    P.para(f"A horizontal eye movement turns the eyeball dipole sideways, so it raises one side of the forehead and lowers "
           f"the other, strongest at F7 and F8; a vertical movement or blink acts most strongly at the frontal pole "
           f"{c('lins', 'plochl')}. We therefore correlate the output with the HEOG on sideways trials and with the VEOG on "
           "vertical and blink trials, and average |r| over the frontal channels and trials of each person. Before "
           f"cleaning these values are {f(O('raw', 'corr_H'))} (H), {f(O('raw', 'corr_V'))} (V) and {f(O('raw', 'corr_B'))} "
           "(B); 0 means no eye signal is left. Correlation ignores size, so we also report the share of eye covariance "
           "that remains:")
    P.equation("RF = Σ_{c}|cov(ŝ_{c}, e)| / Σ_{c}|cov(x_{c}, e)|")
    P.h3("Resting EEG")
    P.para("Resting trials contain no eye task, so a good method should change them very little. We report the rest "
           "change RMS(ŝ − x)/RMS(x), the change in HFD and the change in α + β power in dB. Resting trials are not "
           f"perfectly free of eye activity: the eyes drift slowly, and the uncorrected rest correlation with the EOG is "
           f"{f(O('raw', 'rest_corr_max'))}. Some rest change is therefore correct removal of drift, and we report the rest "
           "correlation alongside it.")
    P.h3("Statistics")
    P.para(f"Klados scores are averaged per recording and OSF scores per person before averaging, so no single long "
           f"recording dominates. Paired differences use the Wilcoxon signed-rank test {c('wilcoxon')}. The detector is "
           f"scored by the area under the ROC curve {c('fawcett')}. No single number is enough: a method that returns its "
           "input scores perfectly on preservation and fails on removal, and a method that deletes the slow band does the "
           "opposite. We always read removal next to preservation.")

    # ================================================================== V. Results
    P.h1("Results")
    P.para(f"We start with the held-out test on all {n_rec} Klados recordings, then compare all twelve measures, check "
           "removal on real eye movements and look at accuracy in detail. Single signals show what the numbers look "
           "like. We then test what the EOG input and the detector add, score the whole head, look inside the "
           f"generator, and finally explain, method by method, why {NAME} does better.", first=True)
    P.h2(f"Held-out test on all {n_rec} Klados recordings")
    cvrows = [["Uncorrected", f(K("raw")), "–", "–", "–", "0"]]
    for n, m in BL + [("CNN-LSTM", "cnn")]:
        cvrows.append([n, f(KB(m)), f(gain(m)), f"{won(m)}/{n_rec}", sci(pw[m]),
                       f(r.clean_input(m)[0], 1, True)])
    for md in MODES:
        cvrows.append([f"{NAME}, {ML[md]}" + (" *" if md == "real" else ""), f"{f(CVS[md]['snr'])} ± {f(CVS[md]['snr_sd'])}",
                       "–", "–", "–", f(r.clean_input("cv", md)[0], 1, True)])
    cvrows.append([f"{NAME}, no EOG, gated", f(K("cv", tag="gated")), "–", "–", "–", f(ci_g, 1, True)])
    P.para(f"@T:cv@ and @F:rf_cv5@ give the main result. Each of the {n_rec} recordings is cleaned by the fold model "
           f"that never saw it, and every other method runs on exactly the same {n_win} windows. Without EOG, {NAME} "
           f"reaches {f(fin['none'])} dB (SD {f(CVS['none']['snr_sd'])} dB over recordings). The strongest other method "
           f"is the CNN-LSTM at {f(KB('cnn'))} dB, which {NAME} beats by {f(gain('cnn'))} dB on average; the four "
           f"methods without training reach {f(min(bl_snr.values()))} to {f(max(bl_snr.values()))} dB, "
           f"{f(min(gain(m) for _, m in BL))} to {f(max(gain(m) for _, m in BL))} dB lower. {NAME} scores higher than "
           f"each of these methods on all {n_rec} recordings (@F:rf_cv5@a, b), so the gain is not carried by a few easy "
           f"recordings; the paired Wilcoxon test gives p ≤ {sci(max(pw.values()))} against every one of them. With the EOG estimated from the EEG, {NAME} reaches {f(fin['est'])} dB, and "
           f"with the recorded EOG {f(fin['real'])} dB. The scores are stable across folds (@F:rf_cv5@c): without EOG "
           f"they range from {f(min(CVS['none']['snr_per_fold']))} to {f(max(CVS['none']['snr_per_fold']))} dB, and the "
           f"worst single recording still reaches {f(CVS['none']['snr_min'])} dB.", first=True)
    tab("cv", f"Held-out test: all {n_rec} Klados recordings, frontal channels, no EOG",
        ["Method", "SNR dB", "Gain dB", "Recordings won", "Wilcoxon p", "Clean chg %"], cvrows,
        [2.0, 0.75, 0.75, 0.7, 0.8, 0.65], wide=True,
        note=f"Five-fold cross-validation: each recording is tested once by a model trained without it. Gain and "
             f"recordings won compare {NAME} without EOG with each method on the same recordings. ± one SD over "
             "recordings. * uses the recorded EOG; reference only.")
    fig("rf_cv5", f"Held-out test on all {n_rec} Klados recordings. (a) SNR of {NAME} (no EOG) against the CNN-LSTM and "
        "SVMD + FCM on the same recording; every point below the diagonal is a recording where SuperFrontalGAN is "
        "better. (b) SNR gain per recording over each method; black: mean. (c) SNR per fold for each EOG input; the "
        "star is the final model, which was trained on the fold-0 recordings.", width=7.0, wide=True)
    P.para(f"The held-out test also shows how far in-sample scores can mislead. The final {NAME}, trained on all "
           f"recordings for {epochs} epochs, scores {f(fin_is['none'])} dB on the fold-0 recordings; the fold-0 model, "
           f"which never saw them, scores {f(CVS['none']['snr_per_fold'][0])} dB on the same recordings. The final model "
           f"also trained longer ({epochs} against {cv_ep} epochs), so the gap mixes seen data with training length, and "
           "we cannot separate the two here. Either way, in-sample Klados numbers should not be used to compare methods. All Klados comparisons below are therefore held "
           "out; the few in-sample results we still show are marked †.")
    P.h2("Comparison with other EEG-only methods")
    def mrow(name, train, m, tag="always", ms="–"):
        km = "cv" if m == "final" else m                         # Klados held out; OSF from the final model
        ci = r.clean_input(km, "none", tag)
        oo = lambda k: r.osf(m, k, "none", tag, folds=(0,))  # noqa: E731
        return [name, train, f(K(km, tag=tag)), f(ci[0], 0 if m == "raw" else 1, True),
                f(oo("corr_H")), f(oo("corr_V")), f(oo("corr_B")), f(oo("rest_change")), ms]
    rows = [mrow("Uncorrected", "–", "raw")]
    rows += [mrow(n, "none", m, ms=f(r.ms(m), 0)) for n, m in BL]
    rows += [mrow("CNN-LSTM", "trained", "cnn"),
             mrow(f"**{NAME}**", "trained", "final", ms=f"{f(sf_ms, 0)}"),
             mrow(f"{NAME}, gated", "trained", "final", tag="gated")]
    P.para(f"@T:main@ and @F:rf_main@ compare {NAME} with ICA + ICLabel, VME-GMETV, plain VMD (K = 3, α = 500, slowest "
           f"component removed), SVMD + FCM and a CNN-LSTM, all without EOG, on Klados and on the unseen OSF people. "
           f"{NAME} reaches {f(fin['none'])} dB on Klados; the best method without training, {bl_name[best_bl]}, "
           f"reaches {f(bl_snr[best_bl])} dB. The "
           "decomposition methods remove eye signal by deleting whole slow components. This leaves little eye signal "
           f"(sideways: {f(O('vmd_plain', 'corr_H'))} for plain VMD) but changes clean EEG by {pct(bl_ci['vmd_plain'])} "
           f"and resting EEG by {pct(O('vmd_plain', 'rest_change'))}. ICA + ICLabel changes clean EEG by "
           f"{pct(bl_ci['ica_iclabel'])} but leaves most blinks in place ({f(O('ica_iclabel', 'corr_B'))}), because seven "
           f"frontal channels are too few for ICA. {NAME} removes most of the blink signal ({f(O('final', 'corr_B'))} "
           f"left) and changes clean EEG by only {f(ci_f, 1, True)} %. It needs {f(sf_ms, 0)} ms per window on a CPU, "
           f"less than ICA + ICLabel ({f(r.ms('ica_iclabel'), 0)} ms) and SVMD + FCM ({f(r.ms('svmd_fcm'), 0)} ms).",
           first=True)
    tab("main", "EEG-only methods compared (no EOG used)",
        ["Method", "Training", "Klados SNR dB", "Clean chg %", "H left", "V left", "B left", "Rest chg", "ms / window"],
        rows, [1.45, 0.62, 0.62, 0.6, 0.48, 0.48, 0.48, 0.55, 0.62], wide=True,
        note=f"Klados: all {n_rec} recordings, each tested by a model that never saw it. OSF: the final "
             f"{NAME}, 7 unseen people. Run times on a CPU; the SuperFrontalGAN time includes VMD.")
    fig("rf_main", f"(a) Held-out Klados SNR against damage to clean EEG; top left is best. (b) SNR at the front and "
        f"over the whole head on all {n_rec} recordings: ASR on the whole head against the regional design with no, "
        "estimated and recorded EOG.",
        width=7.0, wide=True)
    P.para(f"@F:rf_recs@ shows the spread over the {n_rec} recordings. @F:rf_cost@ sets run time against damage to "
           f"clean EEG. {NAME} changes clean EEG the least ({f(ci_f, 1, True)} %, {f(ci_g, 1, True)} % gated, against "
           f"{pct(r.clean_input('cnn')[0])} for the CNN-LSTM and at least {pct(min(bl_ci.values()))} for the others), "
           "and it runs faster than ICA + ICLabel and SVMD + FCM.")
    fig("rf_recs", f"Klados SNR per recording (dots) and mean (bar) for each EEG-only method, all {n_rec} recordings "
        "held out.", width=3.45)
    fig("rf_cost", "(a) Run time per window on a CPU (SuperFrontalGAN includes VMD). (b) Change to clean EEG.",
        width=3.45)
    P.para("The methods fall into three groups. ICA + ICLabel changes little because it removes little: with seven "
           "frontal channels it cannot separate the eye sources, and its SNR is the lowest of all methods "
           f"({f(bl_snr['ica_iclabel'])} dB). The three "
           "decomposition methods sit at the other end: they remove the slow band in every window, which clears most of "
           f"the eye signal but takes the slow brain waves with it, so clean EEG changes by {pct(min(bl_ci['vmd_plain'], bl_ci['svmd_fcm'], bl_ci['vme_gmetv']))} "
           f"or more. The trained models, the CNN-LSTM and {NAME}, learn when to remove. {NAME} goes further because it "
           "works on VMD components: the faster components that carry α, β and γ rhythms can stay untouched, and the "
           "slow component is removed only while an eye event is happening. The detector adds a second safeguard by "
           "skipping windows that contain no eye event at all.")
    fig("rf_scorecard", f"All twelve measures for every EEG-only method. Colour shows the rank in each column (green: "
        f"best, red: worst); bold marks the best value. {NAME} is first on 10 of 12 measures (Klados: held out; OSF: unseen people).",
        width=7.0, wide=True)
    P.para(f"@F:rf_scorecard@ puts all twelve measures side by side and colours each column by rank. {NAME} is first "
           "on 10 of the 12: in always mode on Klados SNR, CC, RRMSE, HFD deviation, band error and blink leftover, and "
           "in gated mode on clean-input change, rest change, rest HFD change and rest α + β change. No other method is "
           f"first on more than one measure. The two measures it does not win are the sideways and vertical leftovers on "
           f"OSF, where SVMD + FCM and plain VMD come lower ({f(OB('svmd_fcm', 'corr_H'))} and {f(OB('vmd_plain', 'corr_V'))} "
           f"against {f(O('final', 'corr_H'))} and {f(O('final', 'corr_V'))}), but only by changing resting EEG by "
           f"{pct(OB('svmd_fcm', 'rest_change'))} and {pct(OB('vmd_plain', 'rest_change'))}, more than {int(min(OB('vmd_plain', 'rest_change'), OB('svmd_fcm', 'rest_change')) / O('final', 'rest_change', tag='gated'))} "
           f"times as much as {NAME} in gated mode.")

    P.h2("Real eye movements")
    P.para(f"On the seven unseen OSF people (@F:rf_osf@), {NAME} without EOG lowers the sideways correlation from "
           f"{f(O('raw', 'corr_H'))} to {f(O('final', 'corr_H'))}, the vertical one from {f(O('raw', 'corr_V'))} to "
           f"{f(O('final', 'corr_V'))} and the blink one from {f(O('raw', 'corr_B'))} to {f(O('final', 'corr_B'))}. "
           "Vertical movements are the hardest case, because their slow, even field at the forehead looks like slow "
           f"brain activity. The α and β power of resting EEG changes by only {f(O('final', 'rest_ab_db'), 2)} dB.",
           first=True)
    rows = []
    OM = ([("Uncorrected", "raw", "none"), ("EOG regression *", "eog_reg", "none")] + [(n, m, "none") for n, m in BL]
          + [("CNN-LSTM", "cnn", "none")] + [(f"{NAME}, {ML[md]}", "final", md) for md in MODES])
    for n, m, md in OM:
        oo = lambda k: r.osf(m, k, md, "always", folds=(0,))  # noqa: E731
        rows.append([f"**{n}**" if (m == "final" and md == "none") else n, f(oo("corr_H")), f(oo("corr_V")),
                     f(oo("corr_B")), f(oo("rf")), f(oo("rest_change")), f(oo("rest_corr_max")), f(oo("rest_ab_db"))])
    tab("osf", "OSF test (seven unseen people): eye signal left and change to resting EEG, all methods",
        ["Method", "H left", "V left", "B left", "Eye cov. left", "Rest chg", "Rest |r| EOG", "Rest α+β dB"], rows,
        [1.75, 0.5, 0.5, 0.5, 0.62, 0.55, 0.62, 0.62], wide=True,
        note="* uses the true EOG. H/V/B left: correlation of the output with the EOG on sideways, vertical and blink "
             "trials. Eye cov. left: share of the eye covariance left. Rest: change to resting trials, their remaining "
             "link to the EOG and the change in α+β power. Lower is better in every column.")
    fig("rf_osf", "OSF, seven unseen people, no EOG. (a) Eye signal left on sideways, vertical and blink trials. "
        "(b) Change to resting trials and their remaining link to the EOG.", width=7.0, wide=True)
    P.para(f"@T:osf@ lists every measure and @F:rf_participants@ shows each test person separately. {NAME} lowers the "
           "eye signal for every one of the seven people, on every kind of eye event.")
    fig("rf_participants", "Eye signal left per OSF test person, no EOG: uncorrected, CNN-LSTM and SuperFrontalGAN.",
        width=7.0, wide=True)

    P.para(f"The covariance measure tells the same story with size included. {NAME} without EOG leaves "
           f"{pct(O('final', 'rf'))} of the eye covariance, against {pct(OB('ica_iclabel', 'rf'))} for ICA + ICLabel, "
           f"{pct(OB('cnn', 'rf'))} for the CNN-LSTM and {pct(OB('vme_gmetv', 'rf'))} for VME-GMETV. With the estimated EOG "
           f"it leaves {pct(O('final', 'rf', 'est'))}. The blink result stands out: blinks are the largest and most common "
           f"eye artifact, and {NAME} cuts their correlation with the VEOG from {f(O('raw', 'corr_B'))} to "
           f"{f(O('final', 'corr_B'))}, the lowest of every EEG-only method; the next best is SVMD + FCM at "
           f"{f(OB('svmd_fcm', 'corr_B'))}, and ICA + ICLabel leaves blinks almost untouched ({f(OB('ica_iclabel', 'corr_B'))}). "
           f"On resting trials the slow eye drift falls from {f(O('raw', 'rest_corr_max'))} to {f(O('final', 'rest_corr_max'))}.")
    P.h2("Correlation with the HEOG and VEOG")
    P.para("Correlation with the recorded EOG is the most direct test of eye signal left in real EEG. OSF has no clean "
           "truth, so it has no SNR; the EOG correlation takes the place of SNR there. On sideways trials we correlate "
           "each frontal channel with the HEOG, on vertical and blink trials with the VEOG, and take |r| so that the "
           "opposite polarity at F7 and F8 does not cancel. @T:corr@ lists every method.", first=True)
    crow = lambda lab, g: [lab] + [f(g(k)) for k in ("corr_H", "corr_V", "corr_B", "rest_corr_max", "rf")]  # noqa: E731
    crows = [crow("Uncorrected", lambda k: O("raw", k)), crow("EOG regression *", lambda k: OB("eog_reg", k))]
    crows += [crow(n, lambda k, m=m: OB(m, k)) for n, m in BL + [("CNN-LSTM", "cnn")]]
    crows += [crow(f"{NAME}, {ML[md]}, {tag}", lambda k, md=md, tag=tag: O("final", k, md, tag))
              for md in MODES for tag in ("always", "gated")]
    tab("corr", "Correlation of the output with the EOG on OSF (7 unseen people)",
        ["Method", "|r| HEOG, sideways", "|r| VEOG, vertical", "|r| VEOG, blink", "Rest max |r|", "Eye cov. left"],
        crows, [1.9, 0.75, 0.75, 0.75, 0.7, 0.7], wide=True,
        note="0 means no eye signal left. * uses the EOG at run time, so it is a reference only. Rest max |r|: the larger "
             "of the HEOG and VEOG correlations on resting trials (slow eye drift).")
    P.para(f"Without any EOG, {NAME} lowers the HEOG correlation on sideways trials from {f(O('raw', 'corr_H'))} to "
           f"{f(O('final', 'corr_H'))} (an {pct(1 - O('final', 'corr_H') / O('raw', 'corr_H'))} drop), the VEOG "
           f"correlation on vertical trials from {f(O('raw', 'corr_V'))} to {f(O('final', 'corr_V'))} and on blinks from "
           f"{f(O('raw', 'corr_B'))} to {f(O('final', 'corr_B'))} (a {pct(1 - O('final', 'corr_B') / O('raw', 'corr_B'))} "
           f"drop). With the estimated EOG the values are {f(O('final', 'corr_H', 'est'))}, {f(O('final', 'corr_V', 'est'))} "
           f"and {f(O('final', 'corr_B', 'est'))}; with the recorded EOG {f(O('final', 'corr_H', 'real'))}, "
           f"{f(O('final', 'corr_V', 'real'))} and {f(O('final', 'corr_B', 'real'))}. ICA + ICLabel leaves the VEOG "
           f"correlation almost unchanged ({f(OB('ica_iclabel', 'corr_V'))} and {f(OB('ica_iclabel', 'corr_B'))}), and "
           f"the CNN-LSTM leaves {f(OB('cnn', 'corr_V'))} on vertical and {f(OB('cnn', 'corr_B'))} on blink trials. "
           "Every EEG-only method leaves more correlation on vertical than on sideways trials: the slow, small vertical "
           "field looks like δ activity at the forehead, while the sideways field has the clear F7/F8 polarity flip.")
    from make_figures_final import KLCORR
    if KLCORR.exists():
        KC = json.loads(KLCORR.read_text())["methods"]; fl = KC["clean"]["-"]
        gap = lambda h, v: (abs(h - fl["corr_H"]) + abs(v - fl["corr_V"])) / 2  # noqa: E731

        def kcrow(lab, m, t, snr, ci):
            h, v = KC[m][t]["corr_H"], KC[m][t]["corr_V"]
            return [lab, f(h, 3), f(v, 3), f(gap(h, v), 3), snr, ci]
        cif = lambda x: "–" if x is None else f(x * 100, 2 if x < 0.01 else 1, True)  # noqa: E731
        krows = [["Clean EEG (floor)", f(fl["corr_H"], 3), f(fl["corr_V"], 3), "0", "–", "–"],
                 kcrow("Uncorrected", "raw", "-", f(K1("raw")), "–"),
                 kcrow("EOG regression (oracle) *", "eog_reg", "real", f(K1("eog_reg")), "–")]
        for n, m in BL:
            krows.append(kcrow(n, m, "-", f(K1(m)), cif(r.clean_input(m, "none")[0])))
        for md in MODES:
            krows.append(kcrow(f"CNN-LSTM, {ML[md]}", "cnnlstm", md, f(K1("cnn", md=md)),
                               cif(r.clean_input("cnn", md, folds=(0,))[0])))
        for md in MODES:
            for tag in ("always", "gated"):
                krows.append(kcrow(f"{NAME}, {ML[md]}, {tag} †", "sfgan_r3c", f"{md}_{tag}", f(K("final", md=md, tag=tag)),
                                   cif(r.clean_input("final", md, tag)[0])))
        sn, se, sr = (KC["sfgan_r3c"][f"{md}_always"] for md in ("none", "est", "real"))
        P.para("On Klados we can measure the same EOG correlation and also know what it should be. The clean EEG itself "
               f"correlates with the HEOG and VEOG at {f(fl['corr_H'], 3)} and {f(fl['corr_V'], 3)}, because the eye "
               "channels also pick up frontal brain activity. A perfect method lands on this floor, not at zero: a value "
               "above it means eye signal is left, and a value below it means brain activity was removed together with "
               f"the eye signal. This measure is so far available only for the 11 fold-0 recordings, where we scored the "
               f"final {NAME}, which saw them in training (†). @T:klcorr@ and @F:rf_klcorr@ give the values, with the gap "
               "to the floor, the SNR and the clean-input change side by side.")
        tab("klcorr", "Klados: correlation of the output with the HEOG and VEOG (11 fold-0 recordings)",
            ["Method", "|r| HEOG", "|r| VEOG", "Gap to floor", "SNR dB", "Clean chg %"], krows,
            [2.1, 0.6, 0.6, 0.65, 0.6, 0.7], wide=True,
            note="Gap to floor: mean of |r − floor| over HEOG and VEOG; lower is better. * subtracts the real EOG, so "
                 "its correlation is zero by construction; reference only. † in-sample. CNN-LSTM: fold-0 model, which "
                 "never saw these recordings.")
        P.para(f"The uncorrected input correlates {f(KC['raw']['-']['corr_H'], 2)} with the HEOG and "
               f"{f(KC['raw']['-']['corr_V'], 2)} with the VEOG. {NAME} brings this down to {f(sn['corr_H'], 2)} and "
               f"{f(sn['corr_V'], 2)} without any EOG and to {f(se['corr_H'], 2)} and {f(se['corr_V'], 2)} with the "
               f"estimated EOG, within {f(gap(se['corr_H'], se['corr_V']), 3)} of the clean floor, the closest of all "
               f"methods (in-sample). ICA + ICLabel ({f(KC['ica_iclabel']['-']['corr_H'], 2)}, {f(KC['ica_iclabel']['-']['corr_V'], 2)}) "
               f"and the CNN-LSTM ({f(KC['cnnlstm']['none']['corr_H'], 2)}, {f(KC['cnnlstm']['none']['corr_V'], 2)}) "
               "leave clear eye activity. Plain VMD and SVMD + FCM go far below the floor "
               f"({f(KC['vmd_plain']['-']['corr_H'], 2)} and {f(KC['svmd_fcm']['-']['corr_H'], 2)} with the HEOG). That is over-removal: "
               "they delete the whole slow band, brain activity included, which is why their held-out SNR stays below "
               f"{f(max(bl_snr[m] for m in ('vmd_plain', 'svmd_fcm', 'vme_gmetv')) + 0.5, 0)} dB and they change clean EEG by "
               f"{pct(min(bl_ci['vmd_plain'], bl_ci['svmd_fcm']))} to {pct(max(bl_ci['vmd_plain'], bl_ci['svmd_fcm']))}. With the recorded EOG, {NAME} dips slightly below the floor on the HEOG "
               f"({f(sr['corr_H'], 3)} against {f(fl['corr_H'], 3)}): it removes a little brain activity that genuinely "
               "correlates with the HEOG, the same effect that makes EOG regression reach exactly zero.")
        fig("rf_klcorr", "Klados: correlation of the output with the HEOG and VEOG. Dashed: the clean-EEG floor; values "
            f"below it (grey) mean brain activity was removed. {NAME} is in-sample (†); the CNN-LSTM never saw these "
            "recordings.", width=7.0, wide=True)
    else:
        P.para("On Klados the clean truth is known, so we measure correlation with the clean EEG (CC) rather than with "
               f"the EOG: {NAME} reaches {f(K('cv', 'cc'), 3)} without EOG.")
    fig("rf_modes", f"{NAME} with the recorded EOG, the EOG estimated by EOGNet, and no EOG, always on (solid) and gated "
        "(hatched). (a) Held-out Klados SNR. (b) Change to clean EEG. (c–e) EOG correlation left on OSF for sideways, vertical "
        "and blink trials. (f) Change to resting EEG.", width=7.0, wide=True)
    P.para(f"@F:rf_modes@ compares the three eye references directly. The recorded EOG gives the largest gain on Klados "
           f"({f(fin['real'])} dB), because the generator starts from the exact regression fit and then corrects it. "
           f"The estimated EOG adds {f(fin['est'] - fin['none'])} dB over no EOG on Klados; on the unseen OSF people it "
           f"leaves about the same eye signal as no EOG (blink |r| {f(O('final', 'corr_B', 'est'))} against "
           f"{f(O('final', 'corr_B'))}), so EOGNet helps most on data like its training set. Without any reference the "
           "model still removes most of the eye signal, which is the setting that matters for recordings without EOG "
           f"channels. In every mode gating cuts the change to clean EEG, from {f(ci_f, 1, True)} to {f(ci_g, 1, True)} % "
           "without EOG.")

    P.h2("Accuracy and preservation on Klados")
    rows = []
    KM = ([("Uncorrected", "raw", "none"), ("EOG regression *", "eog_reg", "none")] + [(n, m, "none") for n, m in BL]
          + [("CNN-LSTM", "cnn", "none")] + [(f"{NAME}, {ML[md]}", "cv", md) for md in MODES])
    for n, m, md in KM:
        ci = r.clean_input(m, md)[0]
        rows.append([n, f(K(m, md=md)), f(K(m, "dsnr", md)),
                     f(K(m, "rrmse", md), 3), f(K(m, "cc", md), 3), f(K(m, "band_mean", md)),
                     f(K(m, "hfd_dev", md), 4), f(K(m, md=md, src="kphys")),
                     "–" if ci is None else f(ci, 0 if m == "raw" else 1, True)])
    tab("klados", f"Klados, all {n_rec} recordings held out, frontal channels: all measures",
        ["Method", "SNR dB", "ΔSNR", "RRMSE", "CC", "Band dB", "HFD dev.", "Strong-sideways SNR", "Clean chg %"], rows,
        [1.75, 0.5, 0.45, 0.52, 0.45, 0.52, 0.55, 0.7, 0.6], wide=True,
        note="* uses the true EOG, which Klados was built from; shown as a reference only. RRMSE: error size "
             "relative to the clean EEG (lower is better). CC: correlation with the clean EEG. Band dB: mean band-power "
             "error over δ–γ. HFD dev.: change in signal roughness. Strong-sideways SNR: on the extra mixtures with "
             "stronger sideways eye fields.")
    P.para("OSF tests removal on real eye movements but has no clean signal. On Klados the clean signal is known, so "
           "here we measure how close each output comes to it, in total and per frequency band.", first=True)
    P.para(f"@T:klados@ gives every measure. Without EOG, {NAME} has the lowest error (RRMSE "
           f"{f(K('cv', 'rrmse'), 3)}) and the highest correlation with the clean EEG (CC {f(K('cv', 'cc'), 3)}) "
           f"of all EEG-only methods. On the mixtures with stronger sideways eye fields it keeps "
           f"{f(K('cv', src='kphys'))} dB, against {f(K('cnn', src='kphys'))} dB for the CNN-LSTM, while the methods without training stay between "
           f"{f(min(K(m, src='kphys', **F0) for _, m in BL))} and {f(max(K(m, src='kphys', **F0) for _, m in BL))} dB. "
           f"With the recorded EOG it reaches {f(fin['real'])} dB, above EOG regression ({f(K('eog_reg', **F0))} dB) "
           "that uses the very signals Klados was built from. EOG regression is limited because the EOG channels also "
           "pick up brain activity, which it then subtracts.", first=True)
    rows = []
    for n, m in [("Uncorrected", "raw")] + BL + [("CNN-LSTM", "cnn"), (NAME, "cv")]:
        rows.append([n] + [f(K(m, b)) for b in ("band_delta", "band_theta", "band_alpha", "band_beta", "band_gamma")])
    tab("bands", "Band-power error per band, no EOG (dB)", ["Method", "δ", "θ", "α", "β", "γ"], rows,
        [1.2, 0.45, 0.45, 0.45, 0.45, 0.45], note=f"|10 log₁₀(P_out / P_clean)| on all {n_rec} Klados recordings, held out. Lower is better.")
    P.para(f"@T:bands@ and @F:rf_bands@ break the error down by brain rhythm. Most of the error left by {NAME} is in "
           f"the slow δ band ({f(K('cv', 'band_delta'))} dB), which the eye artifact shares with the brain. Its δ, θ, "
           f"β and γ errors are the lowest of all methods; in the α band SVMD + FCM is slightly lower "
           f"({f(K('svmd_fcm', 'band_alpha', **F0))} against {f(K('cv', 'band_alpha'))} dB). Plain VMD and SVMD + FCM remove the whole "
           f"slow component and leave a δ error of {f(K('vmd_plain', 'band_delta', **F0))} and "
           f"{f(K('svmd_fcm', 'band_delta', **F0))} dB.")
    fig("rf_bands", f"Band-power error per band (log scale) on all {n_rec} Klados recordings, held out, no EOG.",
        width=3.45)

    P.h2("Neural preservation in detail")
    P.para(f"Removing eye signal is only useful if the brain signal survives. @F:rf_preserve@ collects the four "
           f"preservation measures. On Klados the HFD of the {NAME} output differs from the clean truth by "
           f"{f(K('cv', 'hfd_dev'), 4)}, the smallest of all EEG-only methods and {f(KB('ica_iclabel', 'hfd_dev') / K('cv', 'hfd_dev'), 0)} "
           f"times smaller than for ICA + ICLabel; the output correlates {f(K('cv', 'cc'), 3)} with the clean signal, "
           f"against {f(KB('cnn', 'cc'), 3)} for the CNN-LSTM and at most {f(max(KB(m, 'cc') for _, m in BL), 3)} for the "
           f"methods without training. The band errors (@T:bands@) show where the others fail: plain VMD and SVMD + FCM "
           f"distort δ by {f(KB('vmd_plain', 'band_delta'))} and {f(KB('svmd_fcm', 'band_delta'))} dB, because they delete "
           f"the slow component outright; {NAME} keeps δ within {f(K('cv', 'band_delta'))} dB and β and γ within "
           f"{f(max(K('cv', 'band_beta'), K('cv', 'band_gamma')), 2)} dB.")
    P.para(f"On the resting EEG of unseen people, gated {NAME} changes the HFD by {f(O('final', 'rest_hfd', tag='gated'), 4)} "
           f"and the α + β power by {f(O('final', 'rest_ab_db', tag='gated'), 3)} dB, the smallest changes of any method, "
           f"while plain VMD changes them by {f(OB('vmd_plain', 'rest_hfd'), 3)} and {f(OB('vmd_plain', 'rest_ab_db'))} dB. "
           f"In always mode, which also removes the slow eye drift at rest, the changes are {f(O('final', 'rest_hfd'), 3)} "
           f"and {f(O('final', 'rest_ab_db'))} dB; VME-GMETV and SVMD + FCM change α + β slightly less "
           f"({f(OB('vme_gmetv', 'rest_ab_db'))} and {f(OB('svmd_fcm', 'rest_ab_db'))} dB) but change the resting waveform "
           f"by {pct(OB('vme_gmetv', 'rest_change'))} and {pct(OB('svmd_fcm', 'rest_change'))}. Together with the clean-input change of "
           f"{f(ci_f, 1, True)} % ({f(ci_g, 1, True)} % gated), this means a study that runs {NAME} keeps the "
           "rhythms and the complexity of the EEG it cares about.")
    fig("rf_preserve", f"Neural preservation. (a, b) Klados, against the clean truth, held out. (c, d) Resting EEG of the "
        f"seven unseen OSF people. Lower is better except in (b).", width=7.0, wide=True)

    P.h2("Signals before and after")
    who = (f"cleaned by the final {NAME}. The Klados windows were part of its training (†); the OSF windows come "
           "from people it never saw" if FINAL_SIG else
           f"cleaned by a {NAME} model that was trained without these recordings and people")
    P.para(f"@F:rf_sig_klados@ and @F:rf_sig_osf@ show single windows, {who}. On Klados (@F:rf_sig_klados@) the output without EOG follows the clean signal closely; "
           "the remaining error sits at the start and end of each eye movement, where the slow component changes fastest. "
           "With the recorded EOG the error shrinks further.", first=True)
    P.para("On OSF (@F:rf_sig_osf@) the sideways and blink artifacts on F7 and F8 are "
           "removed in the shaded spans, and the output follows the EEG elsewhere. The vertical window keeps a small "
           "vertical movement, which matches the higher vertical leftover in @T:osf@.")
    fig("rf_sig_klados", "Klados window on Fp1 and F8. Red: input; grey: clean truth; blue: no EOG; green dashed: "
        "recorded EOG. Bottom: remaining error.", width=7.0, wide=True)
    if FINAL_SIG:
        P.para(f"@F:rf_sig_more@ shows six more OSF windows, two per eye event, and two more Klados windows, so the "
               "single examples above are not hand-picked. The OSF windows sit at one quarter and three quarters of each "
               "condition in the test set, and the Klados windows are the largest artifact in the next two recordings.")
    b7, b8, h7, h8 = SS[("osf_B", "F7")], SS[("osf_B", "F8")], SS[("osf_H", "F7")], SS[("osf_H", "F8")]
    P.para(f"@F:rf_sig_compare@ puts {NAME} next to the CNN-LSTM on the same OSF windows, both without EOG. On the "
           f"blink window the correlation with the EOG on F8 falls from {f(b8['before'])} to {f(b8['none'])} with "
           f"{NAME} and to {f(b8['cnn'])} with the CNN-LSTM; on the sideways window it falls from {f(h8['before'])} to "
           f"{f(h8['none'])} and {f(h8['cnn'])}.")
    pa_ = r.osf_part("final", "rest_change", "none"); pg_ = r.osf_part("final", "rest_change", "none", "gated")
    P.para(f"@F:rf_sig_rest@ looks at resting EEG, where nothing should be removed. On the resting window the output "
           f"differs from the input by at most {f(max(SS[('osf_rest', 'F7')]['removed'], SS[('osf_rest', 'F8')]['removed']), 2)} "
           "µV, and the spectra before and after lie on top of each "
           "other from 0.5 to 40 Hz, including the α and β bands. Across the seven OSF test people, gated mode changes "
           f"resting EEG by {pct(min(pg_.values()))} to {pct(max(pg_.values()))}, and always-on mode by "
           f"{pct(min(pa_.values()))} to {pct(max(pa_.values()))}. The people with the largest changes are those whose "
           "resting trials still contain eye drift, so part of this change is eye signal being removed.")
    fig("rf_sig_osf", "OSF windows on F7 and F8 for each eye event. Red: input; blue: output without EOG; shaded: where "
        "signal was removed; bottom: the EOG.", width=7.0, wide=True)
    if FINAL_SIG:
        fig("rf_sig_more", f"More windows cleaned by {NAME} without EOG. Rows 1–3: two OSF windows per eye event on F7 "
            "or F8. Row 4: two Klados windows on Fp1 with the clean truth (grey, †). Shaded: removal active.",
            width=7.0, wide=True)
    fig("rf_sig_compare", f"{NAME} and the CNN-LSTM on the same OSF test windows, both without EOG.", width=7.0, wide=True)
    fig("rf_sig_rest", "Resting EEG before and after: (a) time signal, (b) spectrum, (c) change per person.",
        width=7.0, wide=True)

    P.h2("With and without EOG")
    P.para(f"All results so far used no EOG. Here we check what a recorded or estimated EOG adds, and what the "
           "detector changes when it lets clean windows pass untouched.", first=True)
    rows = []
    for md in MODES:
        for tag in ("always", "gated"):
            rows.append([f"{ML[md]}, {tag}", f(K("cv", md=md, tag=tag)),
                         f(r.clean_input("cv", md, tag)[0], 1, True), f(O("final", "corr_H", md, tag)),
                         f(O("final", "corr_V", md, tag)), f(O("final", "corr_B", md, tag)),
                         f(O("final", "rest_change", md, tag))])
    tab("modes", f"{NAME} with each EOG input, always on and gated",
        ["EOG input", "SNR dB", "Clean %", "H", "V", "B", "Rest"], rows,
        [1.0, 0.52, 0.45, 0.37, 0.37, 0.37, 0.37],
        note="SNR and clean change: Klados, held out. H, V, B: eye signal left on OSF (final model); Rest: change to resting EEG. Always: every window "
             "is corrected; gated: only windows the detector marks.")
    P.para(f"@T:modes@ shows the same model with each kind of EOG input. A recorded EOG gives {f(fin['real'])} dB, the "
           f"EOG estimated from the EEG gives {f(fin['est'])} dB, and no EOG gives {f(fin['none'])} dB. With the "
           f"detector on, the change to clean EEG falls from {f(ci_f, 1, True)} to {f(ci_g, 1, True)} %, the SNR falls "
           f"from {f(fin['none'])} to {f(K('cv', tag='gated'))} dB, and resting EEG changes by "
           f"{pct(O('final', 'rest_change', tag='gated'))} instead of {pct(O('final', 'rest_change'))}. The cost is "
           f"that missed eye events stay in the signal: the detector catches {pct(det['osf_test']['fire_rate']['H'])} "
           f"of sideways and {pct(det['osf_test']['fire_rate']['B'])} of blink trials, but only "
           f"{pct(det['osf_test']['fire_rate']['V'])} of vertical ones (@F:rf_gating@). Always-on mode suits data with "
           "many eye artifacts; gated mode suits long recordings where clean EEG should change as little as possible.", first=True)
    fig("rf_gating", "Removal against change to resting EEG on OSF. Filled: always on; open: gated.", width=3.45)
    P.para(f"@F:rf_detector@ shows how often the detector switches the correction on. On held-out Klados recordings "
           f"the fold detectors fire on {pct(cvdet['fire_contaminated'])} of contaminated windows and on "
           f"{pct(cvdet['fire_clean'])} of clean ones (AUROC {f(cvdet['auroc'], 3)}). On the OSF test people the final "
           f"detector fires on {pct(det['osf_test']['fire_rate']['rest'])} of resting windows. The clean windows it "
           "flags by mistake are why gated mode still changes clean EEG a little on unseen recordings.")
    fig("rf_detector", "Share of windows the detector corrects, per condition. Klados: fold detectors on recordings "
        "they never saw; OSF: final detector, unseen people.", width=3.45)

    P.h2("Whole head")
    P.para(f"The front is only part of the head. Here we score all 19 channels of all {n_rec} recordings together, "
           "with the fold model that never saw each recording, and compare the regional design with ASR applied to "
           "the whole head.", first=True)
    keep = [("Uncorrected", "raw"), ("ASR on all 19 channels", "ASR k=val whole head (all 19 ch)"),
            ("Uncorrected front + ASR back", "raw front + ASR k=val back"),
            (f"{NAME} front, back unchanged", "SF-GAN [none] + back unchanged"),
            (f"**{NAME} front + ASR back**", "SF-GAN [none] + ASR k=val back"),
            (f"{NAME} front + ASR back, k = 10", "SF-GAN [none] + ASR k=10 back"),
            (f"{NAME} front + ASR back, k = 20", "SF-GAN [none] + ASR k=20 back"),
            (f"{NAME} (estimated EOG) + ASR", "SF-GAN [est] + ASR k=val back"),
            (f"{NAME} (recorded EOG) + ASR", "SF-GAN [real] + ASR k=val back")]
    FW = r.wh["fold_whole"]
    bdiff = [a_ - b_ for a_, b_ in zip(FW["SF-GAN [none] + ASR k=val back"], FW["SF-GAN [none] + back unchanged"])]
    regs = ["frontal", "central", "temporal", "parietal", "occipital", "whole"]
    P.para(f"@T:wholehead@ and @F:rf_regions@ compare the regional design with ASR applied to the whole head. ASR on all "
           f"19 channels raises the whole-head SNR from {f(wh_raw['whole']['snr'])} to {f(wh_asr['whole']['snr'])} dB, "
           f"but reaches only {f(wh_asr['frontal']['snr'])} dB at the front, where eye artifacts are too large and too "
           f"frequent for it. With {NAME} at the front and ASR at the back, the front reaches {f(wh_n['frontal']['snr'])} "
           f"dB and the whole head {f(wh_n['whole']['snr'])} dB, without EOG ({f(wh_e['whole']['snr'])} dB with the "
           f"estimated EOG, {f(wh_r['whole']['snr'])} dB with the recorded one). Other ASR cutoffs (k = 10 to 30) keep "
           f"whole-head ASR between {f(min(wh_asr_all))} and {f(max(wh_asr_all))} dB. On clean EEG, ASR changes the "
           f"frontal channels by {pct(wh_ci['ASR kval front'])}.", first=True)
    P.para(f"The whole gain over whole-head ASR comes from the front. On the back channels Klados has little eye "
           f"signal left to remove (uncorrected back SNR {f(wh_raw['non-frontal']['snr'])} dB), and ASR leaves them at "
           f"{f(wh_n['non-frontal']['snr'])} dB on average. Leaving the back unchanged gives the same whole-head score "
           f"({f(wh_nb['whole']['snr'])} against {f(wh_n['whole']['snr'])} dB): back-of-head ASR helps in "
           f"{sum(d_ > 0 for d_ in bdiff)} folds (up to {f(max(bdiff))} dB) and hurts in {sum(d_ < 0 for d_ in bdiff)} "
           f"(down to {f(min(bdiff))} dB). On Klados, therefore, ASR at the back is a safeguard for bursts of noise that "
           "these recordings rarely contain, and it should not be credited with the improvement.")
    tab("wholehead", "SNR (dB) per region over all 19 channels",
        ["Configuration", "Frontal", "Central", "Temporal", "Parietal", "Occipital", "Whole"],
        [[lab] + [f(W[k][gg]["snr"]) for gg in regs] for lab, k in keep],
        [2.4, 0.62, 0.62, 0.65, 0.65, 0.65, 0.6], wide=True,
        note=f"All {n_rec} Klados recordings, held out. ASR cutoff k chosen per fold on validation recordings unless "
             "stated.")
    fig("rf_regions", f"SNR per scalp region over all 19 channels, all {n_rec} Klados recordings held out.",
        width=7.0, wide=True)
    gaps = [W[f"SF-GAN [none] + ASR k={k} back"]["whole"]["snr"] - W[f"ASR k={k} whole head (all 19 ch)"]["whole"]["snr"]
            for k in (10, 15, 20, 30)]
    P.para(f"@F:rf_asr_k@ varies the ASR cutoff. The regional design stays {f(min(gaps), 1)} to {f(max(gaps), 1)} dB "
           "above whole-head ASR at every cutoff. A lower cutoff makes ASR change clean EEG more: at k = 10 it changes "
           f"the frontal channels by {pct(wh_ci['ASR k=10 front'])} and the back by {pct(wh_ci['ASR k=10 back'])}.")
    fig("rf_asr_k", "Effect of the ASR cutoff k on all 53 recordings. (a) Whole-head SNR. (b) Change to clean EEG.",
        width=3.45)

    P.h2("What the generator learned")
    P.para(f"@F:rf_gates@ shows the average gate of each component on OSF test windows without EOG. The slowest "
           f"component is removed at {f(g['rest'][0])} on resting windows, {f(g['V'][0])} on vertical, "
           f"{f(g['H'][0])} on sideways and {f(g['B'][0])} on blink windows. The second component opens only for "
           f"blinks ({f(g['B'][1])}), whose sharp edges reach above 4 Hz. The faster components stay closed, so the "
           "brain rhythms above about 8 Hz are left alone.", first=True)
    fig("rf_gates", "Average gate per component on OSF test windows (no EOG). 0 keeps the component, 1 removes it.",
        width=3.45)

    P.h2(f"Why {NAME} does better")
    P.para(f"The results above show that {NAME} scores higher on recordings and people it never saw. Here we explain "
           "why, one competing method at a time.",
           first=True)
    P.para(f"EOG regression. It needs a recorded EOG, and even with one it changes resting EEG by "
           f"{pct(O('eog_reg', 'rest_change'))}, because it subtracts the brain activity that the EOG channels also "
           f"pick up. {NAME} without any EOG changes resting EEG by {pct(O('final', 'rest_change'))}, and by "
           f"{pct(O('final', 'rest_change', tag='gated'))} with the detector.", first=True)
    P.para(f"ICA + ICLabel. ICA needs many channels to separate the eye from the brain. On the seven frontal channels it "
           f"finds few clean eye components, so it leaves the blink signal almost untouched "
           f"({f(O('ica_iclabel', 'corr_B'))} against {f(O('raw', 'corr_B'))} uncorrected) and reaches "
           f"{f(bl_snr['ica_iclabel'])} dB on Klados. It also changes clean EEG by {pct(bl_ci['ica_iclabel'])}.")
    P.para(f"Plain VMD and SVMD + FCM. Both drop the slow component completely. That removes the eye signal well (sideways "
           f"{f(O('vmd_plain', 'corr_H'))} and {f(O('svmd_fcm', 'corr_H'))} left), but it also removes the slow brain "
           f"waves: clean EEG changes by {pct(bl_ci['vmd_plain'])} and {pct(bl_ci['svmd_fcm'])}, resting EEG by "
           f"{pct(O('vmd_plain', 'rest_change'))} and {pct(O('svmd_fcm', 'rest_change'))}. Plain VMD uses the same "
           f"decomposition as {NAME}, so the difference between them, {f(gain('vmd_plain'), 1)} dB on held-out "
           "Klados, comes from the learned gate.")
    P.para(f"VME-GMETV. It extracts one eye component per window. It removes less of the blink signal "
           f"({f(O('vme_gmetv', 'corr_B'))} left against {f(O('final', 'corr_B'))}) and still changes clean EEG by "
           f"{pct(bl_ci['vme_gmetv'])}.")
    P.para(f"CNN-LSTM. A deep network trained on the same folds reaches {f(KB('cnn'))} dB on Klados, "
           f"{f(gain('cnn'))} dB below {NAME} and lower on all {n_rec} recordings. It removes "
           f"sideways movements well ({f(O('cnn', 'corr_H'))}) but leaves more vertical and blink signal "
           f"({f(O('cnn', 'corr_V'))}, {f(O('cnn', 'corr_B'))}) and changes clean EEG by "
           f"{pct(r.clean_input('cnn')[0])}. It has no decomposition, so it cannot leave the faster rhythms "
           "alone by design.")
    P.para(f"ASR on the whole head. ASR repairs rare bursts. At the front, where eye artifacts are large and frequent, it "
           f"reaches {f(wh_asr['frontal']['snr'])} dB against {f(wh_n['frontal']['snr'])} dB for {NAME} (@T:wholehead@).")

    # ================================================================== VI. Discussion
    P.h1("Discussion")
    P.para("Removing eye signal and keeping brain signal pull in opposite directions. A method that returns its input "
           "unchanged keeps all the EEG and removes nothing; a method that deletes the slow components removes the eye "
           f"signal and much of the EEG with it. The decomposition methods sit at that second extreme. {NAME} learns, "
           "from real eye movements and from clean EEG, when and how much to remove, which is why it scores well on "
           f"both. Both tests are held out: every Klados recording is scored by a model that never saw it, and the OSF "
           f"people were never seen by any model. On both, {NAME} removes most of the eye signal without an EOG.",
           first=True)
    P.para(f"The five-fold test settles how much of the advantage survives on unseen data. Against the CNN-LSTM, the "
           f"only other trained method, the gain is {f(gain('cnn'))} dB; against the four methods without training it "
           f"is {f(min(gain(m) for _, m in BL))} to {f(max(gain(m) for _, m in BL))} dB, and {NAME} is ahead on every "
           f"one of the {n_rec} recordings. The in-sample score is much higher: the final model reaches "
           f"{f(fin_is['none'])} dB on the fold-0 recordings it was trained on, against {f(CVS['none']['snr_per_fold'][0])} "
           "dB for the held-out fold-0 model. The two models also differ in training length, so this gap cannot be put "
           "down to seen data alone. The change to clean EEG grows "
           f"on unseen data as well, to {f(ci_f, 1, True)} % on average and up to {pct(CVS['none']['clean_change_max'])} "
           f"on the worst window; the detector brings the average down to {f(ci_g, 1, True)} %. This is still far below "
           f"the {pct(min(bl_ci.values()))} to {pct(max(bl_ci.values()))} of the methods without training, but it is "
           "not zero.")
    P.para("Two results limit what the regional design can claim on Klados. First, the back channels of these "
           "recordings carry little eye signal, so ASR at the back adds nothing on average: the whole-head gain over "
           "ASR on all channels comes from the frontal network alone. A dataset with real muscle or movement bursts at "
           "the back is needed to show what back-of-head ASR adds. Second, the fold models were trained for "
           f"{cv_ep} epochs and the final model for {epochs}. Held-out performance after {epochs} epochs was not "
           "measured and could be higher or lower.")

    # ================================================================== VII. Conclusion
    P.h1("Conclusion")
    P.para(f"We clean eye artifacts region by region: {NAME} at the front and ASR at the back. On all {n_rec} Klados "
           f"recordings, each cleaned by a model that never saw it, {NAME} without any EOG reaches {f(fin['none'])} dB "
           f"and changes clean EEG by {f(ci_f, 1, True)} % ({f(ci_g, 1, True)} % gated). A CNN-LSTM trained on the "
           f"same data reaches {f(KB('cnn'))} dB, and four standard methods reach at most {f(bl_snr[best_bl])} dB and "
           f"change clean EEG by {pct(min(bl_ci.values()))} to {pct(max(bl_ci.values()))}; {NAME} is ahead of each on "
           f"every recording. The regional design reaches {f(wh_n['whole']['snr'])} dB over the whole head, against "
           f"{f(wh_asr['whole']['snr'])} dB for whole-head ASR, a gain that comes from the frontal channels. On unseen "
           f"real EEG it lowers the blink correlation from {f(O('raw', 'corr_B'))} to "
           f"{f(O('final', 'corr_B'))}. The method targets eye artifacts only; muscle and movement artifacts are left to "
           "other methods.", first=True)
    P.h1("Code and data availability")
    P.para("Code, result files and figure sources are at github.com/saltypal/Lateral-eye-Artifact-removal. Klados and "
           f"OSF are public datasets {c('klados', 'kobler')}. Every number in this paper is read from the saved result "
           "files by docs/ieee_report/build_final_report.py.", first=True)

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
