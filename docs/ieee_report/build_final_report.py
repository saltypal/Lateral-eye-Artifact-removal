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
import omml
from omml import frac, hat, p, sub, subsup, sup, t, total, under, wrap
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
ROM = ieee_access.ROMAN  # table numerals, shared with the layout code


def F(name):
    return f"Fig. {FIG_ORDER.index(name) + 1}"


def T(key):
    return f"Table {ROM[TAB_ORDER.index(key)]}"


def resolve(text):
    """@F:name@ -> Fig. n, @T:key@ -> Table N (numbers follow FIG_ORDER / TAB_ORDER, checked at insertion)."""
    text = re.sub(r"@F:(\w+)@", lambda m: F(m.group(1)), text)
    return re.sub(r"@T:(\w+)@", lambda m: T(m.group(1)), text)


_rich0 = ieee_access.Paper._rich
ieee_access.Paper._rich = lambda self, p, text, size=None: _rich0(self, p, omml.typeset(resolve(text)), size)
_rich1 = Classic._rich
Classic._rich = lambda self, p, text, size=None: _rich1(self, p, omml.typeset(resolve(text)), size)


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
    "jung": "T.-P. Jung *et al.*, “Removing electroencephalographic artifacts by blind source separation,” *Psychophysiology*, vol. 37, no. 2, pp. 163–178, 2000.",
    "eeglab": "A. Delorme and S. Makeig, “EEGLAB: an open source toolbox for analysis of single-trial EEG dynamics including independent component analysis,” *J. Neurosci. Methods*, vol. 134, no. 1, pp. 9–21, 2004.",
    "mullen": "T. R. Mullen *et al.*, “Real-time neuroimaging and cognitive monitoring using wearable dry EEG,” *IEEE Trans. Biomed. Eng.*, vol. 62, no. 11, pp. 2553–2567, 2015.",
    "chang": "C.-Y. Chang, S.-H. Hsu, L. Pion-Tonachini, and T.-P. Jung, “Evaluation of artifact subspace reconstruction for automatic artifact components removal in multi-channel EEG recordings,” *IEEE Trans. Biomed. Eng.*, vol. 67, no. 4, pp. 1114–1121, 2020.",
    "blum": "S. Blum, N. S. J. Jacobsen, M. G. Bleichner, and S. Debener, “A Riemannian modification of artifact subspace reconstruction for EEG artifact handling,” *Front. Hum. Neurosci.*, vol. 13, art. 141, 2019.",
    "armbr": "L. Alkhoury, G. Scanavini, S. Louviot, A. Radanovic, S. A. Shah, and N. J. Hill, “Artifact-reference multivariate backward regression (ARMBR): a novel method for EEG blink artifact removal with minimal data requirements,” *J. Neural Eng.*, vol. 22, no. 3, art. 036048, 2025.",
    "kmssa": "A. K. Maddirala and K. C. Veluvolu, “Eye-blink artifact removal from single channel EEG with k-means and SSA,” *Sci. Rep.*, vol. 11, no. 1, art. 11043, 2021.",
    "eegoar": "D. Marcos-Martínez, S. Pérez-Velasco, V. Martínez-Cagigal, E. Santamaría-Vázquez, and R. Hornero, “Calibration-free ocular artifact reduction in EEG signals using a montage-independent deep learning model,” *Biomed. Signal Process. Control*, vol. 110, art. 108147, 2025.",
    "icunet": "C.-H. Chuang, K.-Y. Chang, C.-S. Huang, and T.-P. Jung, “IC-U-Net: a U-Net-based denoising autoencoder using mixtures of independent components for automatic EEG artifact removal,” *NeuroImage*, vol. 263, art. 119586, 2022.",
    "holm": "S. Holm, “A simple sequentially rejective multiple test procedure,” *Scand. J. Stat.*, vol. 6, no. 2, pp. 65–70, 1979.",
    "tsai": "B.-Y. Tsai, S. V. S. Diddi, L.-W. Ko, S.-J. Wang, C.-Y. Chang, and T.-P. Jung, “Development of an adaptive artifact subspace reconstruction based on Hebbian/anti-Hebbian learning networks for enhancing BCI performance,” *IEEE Trans. Neural Netw. Learn. Syst.*, vol. 35, no. 1, pp. 348–361, 2024.",
    "juggler": "H. Kim, C.-Y. Chang, C. Kothe, J. R. Iversen, and M. Miyakoshi, “Juggler's ASR: unpacking the principles of artifact subspace reconstruction for revision toward extreme MoBI,” *J. Neurosci. Methods*, vol. 420, art. 110465, 2025.",
    "easr": "D. Hazarika, K. N. Vishnu, R. Ransing, and C. N. Gupta, “Dynamical embedding of single-channel electroencephalogram for artifact subspace reconstruction,” *Sensors*, vol. 24, no. 20, art. 6734, 2024.",
    "asrpy": "D. Gütlin, “asrpy: artifact subspace reconstruction in Python,” software, version 0.0.8, 2026, doi: 10.5281/zenodo.21914532.",
    "mnedenoise": "S. Esmaeili and H. Abdelhedi, “mne-denoise,” software, version 0.0.3, 2026, https://github.com/mne-tools/mne-denoise.",
    "castellanos": "N. P. Castellanos and V. A. Makarov, “Recovering EEG brain signals: artifact suppression with wavelet enhanced independent component analysis,” *J. Neurosci. Methods*, vol. 158, no. 2, pp. 300–312, 2006.",
    "mammone": "N. Mammone, F. La Foresta, and F. C. Morabito, “Automatic artifact rejection from multichannel scalp EEG by wavelet ICA,” *IEEE Sensors J.*, vol. 12, no. 3, pp. 533–542, 2012.",
    "huang": "N. E. Huang *et al.*, “The empirical mode decomposition and the Hilbert spectrum for nonlinear and non-stationary time series analysis,” *Proc. R. Soc. Lond. A*, vol. 454, no. 1971, pp. 903–995, 1998.",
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
    "pix2pix": "P. Isola, J.-Y. Zhu, T. Zhou, and A. A. Efros, “Image-to-image translation with conditional adversarial networks,” in *Proc. CVPR*, 2017, pp. 5967–5976.",
    "mognon": "A. Mognon, J. Jovicich, L. Bruzzone, and M. Buiatti, “ADJUST: an automatic EEG artifact detector based on the joint use of spatial and temporal features,” *Psychophysiology*, vol. 48, no. 2, pp. 229–240, 2011.",
    "lins": "O. G. Lins, T. W. Picton, P. Berg, and M. Scherg, “Ocular artifacts in EEG and event-related potentials I: scalp topography,” *Brain Topogr.*, vol. 6, no. 1, pp. 51–63, 1993.",
    "faster": "H. Nolan, R. Whelan, and R. B. Reilly, “FASTER: fully automated statistical thresholding for EEG artifact rejection,” *J. Neurosci. Methods*, vol. 192, no. 1, pp. 152–162, 2010.",
    "schirrmeister": "R. T. Schirrmeister *et al.*, “Deep learning with convolutional neural networks for EEG decoding and visualization,” *Hum. Brain Mapp.*, vol. 38, no. 11, pp. 5391–5420, 2017.",
    "eegnet": "V. J. Lawhern, A. J. Solon, N. R. Waytowich, S. M. Gordon, C. P. Hung, and B. J. Lance, “EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces,” *J. Neural Eng.*, vol. 15, no. 5, art. 056013, 2018.",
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
            ours = sum(NAME in str(row[0]) for row in a[2])    # bold marks a few rows, never a whole table
            a[2] = [[(f"**{str(c).strip('*')}**" if str(c).strip() not in ("", "–") else c) for c in row]
                    if NAME in str(row[0]) and ours <= len(a[2]) / 2 else row for row in a[2]]
        P.table(*a, **kw)
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        for row in P.doc.tables[-1].rows:                      # long text cells read better left-aligned
            for cell in row.cells:
                if len(cell.text) > 28:
                    for cp in cell.paragraphs:
                        cp.alignment = WD_ALIGN_PARAGRAPH.LEFT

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
    BL_TF = [("ICA + ICLabel", "ica_iclabel"), ("VME-GMETV", "vme_gmetv"), ("Plain VMD", "vmd_plain"),
             ("SVMD + FCM", "svmd_fcm"), ("ARMBR", "armbr"), ("k-means + SSA", "kmeans_ssa")]
    BL_NET = [("EEGOAR-Net (pretrained)", "eegoarnet"), ("IC-U-Net (pretrained)", "icunet")]
    BL = BL_TF + BL_NET                       # every published EEG-only method we compare with
    cv_rec = {m: r.kl_rec(m) for m in ["cv", "cnn"] + [m_ for _, m_ in BL]}
    n_rec = len(cv_rec["cv"]); n_win = sum(r.wh["windows_per_fold"])
    won = lambda b: sum(cv_rec["cv"][k] > cv_rec[b][k] for k in cv_rec["cv"])  # noqa: E731
    gain = lambda b: float(np.mean([cv_rec["cv"][k] - cv_rec[b][k] for k in cv_rec["cv"]]))  # noqa: E731
    pw = {b: wilcoxon_p(cv_rec["cv"], cv_rec[b]) for b in cv_rec if b != "cv"}
    won_min = min(won(b) for b in pw)                                     # recordings won, worst case
    won_part = sorted((b for b in pw if won(b) < n_rec), key=won)         # methods not beaten on every recording
    p_exp = int(np.floor(np.log10(max(pw.values())))) + 1                 # every p < 10^p_exp
    usup = lambda e: "".join("⁻" if ch == "-" else "⁰¹²³⁴⁵⁶⁷⁸⁹"[int(ch)] for ch in str(e))  # noqa: E731
    p_all = f"p < 10{usup(p_exp)}"
    nb, ntf = len(BL), len(BL_TF)
    NUM = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
    cv_ep = len(next(iter(r.cvg.values()))["history"])
    dw = r.wh["windows_per_fold"]
    cvdet = {k: float(np.dot(dw, [r.cvdet[f_]["klados_test"][k] for f_ in sorted(r.cvdet)]) / sum(dw))
             for k in ("fire_clean", "fire_contaminated", "auroc")}
    bl_snr = {m: K(m, **F0) for _, m in BL}
    bl_ci = {m: r.clean_input(m)[0] for _, m in BL}
    best_bl = max(bl_snr, key=bl_snr.get); bl_name = {m: n for n, m in BL}
    tf_snr = [bl_snr[m] for _, m in BL_TF]
    won_txt = (" and ".join(f"{won(b)} ({bl_name.get(b, 'the CNN-LSTM')})" for b in won_part))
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
    VJ = REPO / "results" / "asr_variants" / "asr_variants.json"
    VAR = json.loads(VJ.read_text()) if VJ.exists() else None

    def V(*keys, d=2, p=False):
        """A value from the ASR-variant result file, or [SLOT] while that file does not exist yet."""
        v = VAR
        for k_ in keys:
            if not isinstance(v, dict) or k_ not in v:
                return "[SLOT]"
            v = v[k_]
        return f(v, d, p) if isinstance(v, (int, float)) else str(v)
    VARIANTS = [("asrpy, automatic calibration", "asrpy"), ("ASR, clean_rawdata port", "asr_cr"),
                ("rASR, Riemannian", "rasr"), ("rASR, windowed", "rasr_win"), ("Adaptive ASR", "adaptive"),
                ("Juggler ASR", "juggler"), ("E-ASR", "easr")]
    bdiff = [a_ - b_ for a_, b_ in zip(r.wh["fold_whole"]["SF-GAN [none] + ASR k=val back"],
                                       r.wh["fold_whole"]["SF-GAN [none] + back unchanged"])]
    def holm(ps):
        """Holm step-down adjusted p values {name: p}."""
        out, run = {}, 0.0
        for i_, k_ in enumerate(sorted(ps, key=ps.get)):
            run = max(run, min(1.0, (len(ps) - i_) * ps[k_])); out[k_] = run
        return out
    vs = ({k_: VAR["variants"][k_]["vs_back_unchanged"] for _, k_ in VARIANTS if k_ in VAR.get("variants", {})}
          if VAR else {})
    var_gain = {k_: v_["gain_db"] for k_, v_ in vs.items()}       # whole-head SNR change, mean over recordings
    var_holm = holm({k_: v_["p"] for k_, v_ in vs.items()}) if vs else {}
    var_best = max(var_gain, key=var_gain.get) if var_gain else None
    # a variant "helps" only if it beats the unchanged back after Holm correction over the seven variants
    var_helps = any(var_holm[k_] < 0.05 and var_gain[k_] > 0 for k_ in var_gain)
    var_worse = [k_ for k_ in var_gain if var_holm[k_] < 0.05 and var_gain[k_] < 0]
    HSF = EXP / "kaggle_heldout" / "heldout_summary.json"
    HS = json.loads(HSF.read_text()) if HSF.exists() else None
    HSN = {"asrpy": "ASR", "asr_cr": "ASR (clean_rawdata)", "rasr": "rASR", "rasr_win": "rASR-windowed",
           "adaptive": "Adaptive ASR", "juggler": "Juggler ASR", "easr": "E-ASR"}
    RG = HS["raw"]["regional"]["none"] if HS else {}
    gvs = {k_: RG[f"gated {n_}"]["vs_back_unchanged"] for k_, n_ in HSN.items() if f"gated {n_}" in RG}
    g_gain = {k_: v_["gain_db"] for k_, v_ in gvs.items()}
    g_holm = holm({k_: v_["p"] for k_, v_ in gvs.items()}) if gvs else {}
    g_best = max(g_gain, key=g_gain.get) if g_gain else None
    vwh = lambda k_, reg: (r.wh["rows"]["ASR k=val whole head (all 19 ch)"][reg]["snr"] if k_ == "asrpy"  # noqa: E731
                           else VAR["variants"][k_]["wholehead"][reg])
    var_lab = {k_: n_ for n_, k_ in VARIANTS}
    if not var_gain:
        back_abs = ("The gain comes from the frontal channels; ASR at the back adds nothing on average, and [SLOT] of "
                    "seven ASR variants improves the back.")
    elif var_helps:
        back_abs = (f"Most of the gain comes from the frontal channels; at the back, {var_lab[var_best]} adds "
                    f"{f(var_gain[var_best])} dB over leaving the back unchanged (Holm-corrected p = "
                    f"{f(var_holm[var_best], 3)}).")
    else:
        back_abs = ("The gain comes from the frontal channels: none of seven ASR variants improves the back of the head "
                    "once the test is corrected for multiple comparisons.")

    # ================================================================== title block
    abstract = (
        "Eye movements and blinks add large unwanted signals, called artifacts, to EEG recordings. Most methods that "
        "remove them need a separate eye channel (EOG), which many headsets do not have, or they also change the brain "
        "signal. We clean the head in two regions and use only the EEG at run time. The seven frontal electrodes, where "
        f"the eye signal is as large as the brain signal, are cleaned by {NAME}, a network that splits each channel into "
        f"{win['K']} frequency components and learns how much of each component is eye signal; the EOG is used only to "
        "train it. The other twelve electrodes, where the eye signal is about 17 dB weaker, are cleaned by artifact "
        f"subspace reconstruction (ASR). We test on all {n_rec} Klados recordings with five-fold cross-validation, so "
        f"each recording is cleaned by a model that never saw it. {NAME} reaches {f(fin['none'])} dB SNR, against "
        f"{f(KB('cnn'))} dB for a CNN-LSTM trained on the same data and {f(min(bl_snr.values()))} to "
        f"{f(max(bl_snr.values()))} dB for {NUM[nb]} published methods, and it scores higher than each of them on at "
        f"least {won_min} of the {n_rec} recordings (Wilcoxon {p_all}). Those {NUM[nb]} methods change clean EEG by "
        f"{pct(min(bl_ci.values()))} to {pct(max(bl_ci.values()))}; {NAME} changes it by {f(ci_f, 1, True)} %. Over all "
        f"19 channels the regional design reaches {f(wh_n['whole']['snr'])} dB, against {f(wh_asr['whole']['snr'])} dB "
        f"for ASR on the whole head. {back_abs} On real EEG from seven people the model never saw, it lowers the "
        f"correlation of the frontal channels with sideways eye movements from {f(O('raw', 'corr_H'))} to "
        f"{f(O('final', 'corr_H'))} and with blinks from {f(O('raw', 'corr_B'))} to {f(O('final', 'corr_B'))}.")
    P.front("Regional Approach for EOG Artifact Removal",
            "SATYA SRINIVAS PALADUGU^{1}, K. V. JAHNVI SHASHI^{2}, SUNITA R^{3}, AND MANJU KHANNA^{4}",
            ["^{1}Amrita School of Artificial Intelligence, Bengaluru, Amrita Vishwa Vidyapeetham, Bengaluru, India "
             "(e-mail: bl.ai.u4aid24063@bl.students.amrita.edu)",
             "^{2}Amrita School of Engineering, Bengaluru, Amrita Vishwa Vidyapeetham, Bengaluru, India "
             "(e-mail: bl.en.u4ece034@bl.students.amrita.edu)",
             "^{3}Amrita School of Engineering, Bengaluru, Amrita Vishwa Vidyapeetham, Bengaluru, India "
             "(e-mail: r_sunita@blr.amrita.edu)",
             "^{4}Amrita School of Computing, Bengaluru, Amrita Vishwa Vidyapeetham, Bengaluru, India "
             "(e-mail: k_manju@blr.amrita.edu)"],
            abstract,
            "EEG, eye artifact removal, EEG-only correction, variational mode decomposition, generative adversarial "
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
           "their slow shape resembles slow brain waves. Many recordings also have no EOG channel, so methods that "
           f"subtract a recorded EOG {c('gratton', 'schlogl')} cannot be used.")
    P.para(f"We therefore clean the head in two regions. At the front, {NAME} splits each channel into components with "
           f"VMD {c('vmd')} and uses a GAN {c('gan')} to decide how much of each component to remove. At the back, "
           f"standard ASR {c('mullen', 'chang')} does the cleaning. Our contributions are:")
    P.bullets([
        f"An EEG-only method. {NAME} uses the EOG only during training; at run time it needs nothing but the EEG.",
        f"Little damage to clean EEG. On recordings it never saw, {NAME} changes clean EEG by {f(ci_f, 1, True)} %; "
        f"{NUM[nb]} published methods change it by {pct(min(bl_ci.values()))} to {pct(max(bl_ci.values()))}.",
        f"Higher accuracy on unseen data: {f(fin['none'])} dB over all {n_rec} Klados recordings, "
        f"{f(gain('cnn'))} dB above a CNN-LSTM and {f(min(gain(m) for _, m in BL))} to {f(max(gain(m) for _, m in BL))} dB "
        f"above {NUM[nb]} published methods, higher on at least {won_min} of the {n_rec} recordings against each.",
        f"A regional design scored over all 19 channels: {f(wh_n['whole']['snr'])} dB against "
        f"{f(wh_asr['whole']['snr'])} dB for ASR on the whole head, and {f(wh_n['frontal']['snr'])} dB against "
        f"{f(wh_asr['frontal']['snr'])} dB at the front. We also test seven ASR variants at the back of the head and "
        "report what each adds.",
        "A fair comparison: every method runs on the same windows and is scored the same way, paired recording by "
        "recording, for both removal of eye signal and protection of the EEG.",
    ])
    P.para("Section II reviews existing methods and Section III explains the design choices that follow from their "
           f"weaknesses. Section IV describes the regional design and {NAME} step by step. Section V gives the data, the "
           "methods we compare against and the metrics. Section VI reports the results, from the overall comparison down "
           "to single signals and the back of the head. Section VII collects the ablation studies, including what an "
           "estimated or recorded EOG would add, and Section VIII discusses what the results mean.")

    # ================================================================== II. Related work
    P.h1("Related Work")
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
    P.h1("Design Rationale")
    P.para("Each choice below answers a weakness of the methods in Section II. @T:design@ then sets the resulting "
           "properties side by side for all methods.", first=True)
    P.h2("Region-Specific Processing")
    P.para("The eye signal depends on where the electrode is. On the Klados frontal channels the input SNR is between −4 "
           "and +1 dB, so the eye artifact is as large as the EEG. On the other twelve channels the eye signal is about "
           "17 dB weaker, so at the back the main risk is damaging clean EEG. A single rule for the whole "
           f"head fails one of the two: ASR on all 19 channels reaches only {f(wh_asr['frontal']['snr'])} dB at the front "
           f"and still changes clean frontal EEG by {pct(wh_ci['ASR kval front'])}. We put the learned model where the "
           "artifact is and a standard method where it is not. The learned part needs only the seven frontal channels, "
           "which suits headsets with few electrodes.", first=True)
    P.h2("VMD Versus ICA")
    P.para("ICA needs many channels and a new fit for every session, and it removes whole components. It cannot run on "
           "one channel or on one 5-s window. VMD works on one channel and one window and needs no fit. With K = 3 and "
           "α = 500 the slowest component (about 0.5–1 Hz) carries the eye movements and blinks, and the others carry "
           "the faster brain rhythms (@F:rf_vmd_example@). The components add up exactly to the input, so a gate of zero "
           f"returns the input unchanged. In our tests ICA + ICLabel on the seven frontal channels reaches "
           f"{f(bl_snr['ica_iclabel'])} dB and leaves most blinks in place.", first=True)
    P.h2("Limitations of ASR on Frontal Channels")
    P.para("ASR is built for rare bursts of strong noise. Eye movements are frequent, slow and always have the same "
           "pattern across channels. At cutoffs that spare the EEG (k of 20 or more), ASR leaves most eye movements in "
           "place; at cutoffs that remove them, it distorts clean EEG. ASR also needs many channels and a calibration "
           "period.", first=True)
    P.h2("Choice of Decomposition")
    P.para("Wavelets use fixed building blocks that do not follow the eye band of a given window. EMD and EEMD adapt, but "
           "their components mix and their width cannot be controlled. SVMD and VME pull out one or a few components and "
           "leave the rest as a residue. VMD has two settings with a clear meaning, K and α, which our autoVMD method "
           "picks from data. It gives a fixed number of components that a network can open or close one by one.",
           first=True)
    P.h2("Learned Gating and Adversarial Training")
    P.para("Fixed-rule methods remove a whole component for the whole window. An eye movement, though, starts and stops "
           "inside a window and overlaps the slow delta waves of the brain. Our generator sets a gate for each component "
           "at each moment, so it can remove the slow component during a glance and keep it between glances. Klados has "
           "exact targets but only one kind of mixing; OSF has real heads but no targets. The discriminators need only "
           "examples of clean EEG, so the real OSF recordings can train the generator as well.", first=True)
    P.h2("Training-Only Use of the EOG")
    P.para("A recorded EOG is the best record of what the eyes did, so we use it while training: it shows the networks "
           "how eye activity appears in real recordings. At run time many headsets have no EOG, and the frontal EEG "
           "still holds most of the same information. The generator therefore works from the EEG alone. It keeps an "
           "EOG input path, which starts as ordinary least-squares regression; in the EEG-only mode used for every "
           "main result that path receives no input and the gated components do the work. Section VII tests what an "
           "estimated or a recorded EOG would add. @T:design@ sums up how the design differs from earlier methods.",
           first=True)
    tab("design", "Design properties of eye-artifact methods", ["Method", "Channels", "EOG", "Fitting", "Partial removal",
                                                               "Clean EEG kept"],
        [["EOG regression", "any", "needed", "per session", "no", "no"],
         ["ICA + ICLabel", "many", "no", "per session", "no", "no"],
         ["ASR", "many", "no", "calibration", "no", "mostly"],
         ["Wavelet / EMD hybrids", "1", "no", "none", "no", "no"],
         ["Plain VMD, SVMD + FCM, VME-GMETV", "1", "no", "none", "no", "no"],
         ["CNN-LSTM and other deep models", "1 or many", "no", "trained", "yes", "not tested"],
         [f"**{NAME} (front)**", "**7 (+12 context)**", "**training only**", "**trained**", "**yes**", "**yes, tested**"]],
        [2.3, 0.95, 0.85, 0.95, 0.9, 0.95], wide=True,
        note="Partial removal: part of a component can be removed, for only part of a window. Clean EEG kept: clean input "
             "comes out unchanged.")

    # ================================================================== IV. Method
    P.h1("Method")
    P.para("This section follows one window through the system: the split into regions, the four networks of "
           f"{NAME} and how they are trained, the run-time modes, and ASR for the back of the head.", first=True)
    P.h2("Regional Architecture")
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
        [0.6, 1.22, 0.55, 0.95], note="Input SNR: all 53 Klados recordings before cleaning.")
    fig("rf_electrodes", "Electrode regions on the 10-20 layout. (a) Frontal electrodes (blue) are cleaned by "
        "SuperFrontalGAN, the others by ASR. (b–d) SNR per region on all 53 Klados recordings, held out: before "
        "cleaning, after ASR on the whole head, and after the regional design without EOG. Each region is shown with "
        "its mean value.",
        width=5.5, wide=True)
    fig("rf_regional", f"The regional design. Frontal channels are cleaned by {NAME}, the other channels by ASR.",
        width=6.5, wide=True)

    P.h2(f"{NAME} Overview")
    P.para(f"@F:rf_frontal@ shows {NAME} at run time. A window of 1,024 samples goes through four steps. VMD splits each "
           "frontal channel into components. EOGNet estimates the eye signal from the EEG if no EOG was recorded. The "
           "generator decides how much of each component is eye signal and subtracts it. In gated mode, the detector "
           "first decides whether the window needs cleaning at all. The discriminators are used only during training.",
           first=True)
    fig("rf_frontal", f"{NAME} at run time. The EOG input is optional; without it the model runs on EEG alone.",
        width=7.0, wide=True)

    P.h2("Variational Mode Decomposition")
    P.para(f"VMD {c('vmd')} splits a signal x into K components u_k, each centred on its own frequency ω_k. It solves "
           f"(computed with vmdpy {c('vmdpy')}):", first=True)
    P.equation([
        under("min", "u, ω") + p(" ") + total(t("α") + sup(wrap(sub("∂", "t") + wrap(
            subsup("u", "k", "A") + t("(t) ") + sup("e", t("−j") + sub("ω", "k") + t("t")), "[", "]"), "‖", "‖"), p("2")), "k"),
        t("+ ") + sup(wrap(t("x − ") + total(sub("u", "k"), "k"), "‖", "‖"), p("2"))])
    P.para("Here u_k^A is the analytic signal of u_k and α sets how narrow each component is: a large α gives narrow, "
           "smooth components. We sort the components from slow to fast and keep the remainder r = x − Σu_k as an extra "
           "stream, so the streams add up exactly to the input. With K = 3 and α = 500 the slowest component sits near "
           "0.6 Hz and follows the eye artifact; the second (about 12 Hz) and third (about 30 Hz) carry brain rhythms "
           "(@F:rf_vmd_example@).")
    fig("rf_vmd_example", "VMD (K = 3, α = 500) of one contaminated Fp1 window. Red: input and true artifact; "
        "grey: clean EEG. The slowest component u1 follows the artifact.", width=3.45)

    P.h2("Selection of K and α with autoVMD")
    P.para("K and α are chosen from data, on the 17 OSF training people only. For every setting we split the frontal "
           "channels of every trial, and call a component ocular when its correlation with the EOG (at shifts up to "
           "±5 samples) is above a threshold τ, the average such correlation over all components. For each setting we "
           "then measure the share of EOG-related energy that falls in ocular components on eye trials (capture C) and "
           "the share of energy flagged as ocular on rest trials (false alarm F), and score it:", first=True)
    P.equation(t("J = ") + p("median") + t("(C) − ") + p("mean") + t("(F)"))
    P.para(f"Settings where VMD hits its iteration limit in more than 5 % of windows, or leaves more than 5 % of the "
           f"energy in the remainder, are excluded. We tried 22 settings (K from 3 to 12, α from 500 to 4000). "
           f"K = {win['K']}, α = {win['alpha']} scores highest (J = {win['J']:.3f}): it captures {pct(win['capture'])} "
           f"of the eye energy and flags {pct(win['false_rest'])} of calm EEG (@F:rf_autovmd@).")

    P.h2("EOGNet: EOG Estimation from EEG")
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

    P.h2("Artifact Detector and Threshold")
    P.para(f"The detector (@F:rf_networks@c, {det['params']:,} parameters) decides whether a window contains an eye "
           "artifact. Three convolution blocks process the frontal channels and the helper signals and feed a "
           "bidirectional LSTM; its outputs are pooled into one score. It is trained on OSF windows (rest = 0, eye "
           "trials = 1) and on Klados windows (clean = 0, contaminated = 1). The threshold θ is chosen on the three OSF "
           f"validation people with Youden's index {c('youden')}, the true-positive rate minus the false-positive rate:",
           first=True)
    P.equation(t("θ = ") + under("arg max", "t") + wrap(p(" TPR") + t("(t) − ") + p("FPR") + t("(t)"), "[", "]"))
    P.para(f"For the final model θ = {det['theta']:.2f}, fixed before any test data was seen. On the OSF test people the "
           f"detector separates eye trials from rest trials with an AUROC of {f(det['osf_test']['auroc'], 3)}.")

    P.h2("Generator")
    P.para(f"The generator (@F:rf_networks@b, {s1['params']:,} parameters) is a U-Net with a bidirectional LSTM in the "
           "middle, applied to each frontal channel with shared weights. For one channel the input has 27 rows: the four "
           "VMD streams, the channel itself, the two helper signals, a code for which electrode it is, the two rows of the "
           "eye reference, a three-way flag (recorded, estimated or no EOG) and eight spatial signals computed from all "
           "19 channels. Its three outputs make up the artifact estimate:", first=True)
    P.equation([hat("a") + t(" = ") + total(sub("m", "k") + sub("u", "k"), "k") + t(" + ")
               + total(sub("β", "a") + sub("k", "a") + sub("e", "a"), "a"),
               t("+ ") + p("0.1 RMS") + t("(x) ") + p("tanh ") + t("h")])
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
        "bounded residual, which add up to the artifact estimate â.", width=7.2, wide=True)
    P.h2("Discriminators")
    P.para(f"Five discriminators with spectral normalisation {c('sn')} judge single-channel windows (@F:rf_networks@d). "
           f"Three examine the waveform at 200, 100 and 50 samples per second {c('melgan')}. One looks at the "
           "log spectrogram. These four see clean Klados windows and OSF rest windows as real, and generator outputs as "
           "fake. The fifth is paired and used only on Klados: it sees the input together with the removed part, so it "
           "judges whether the right thing was removed, not only whether the output looks clean. All use the hinge loss.",
           first=True)
    fig("rf_autovmd", "autoVMD. (a) Score J for every (K, α); open markers are excluded settings. (b) Eye energy "
        "captured against calm EEG wrongly flagged; the ring marks the chosen setting.", width=7.0, wide=True)
    fig("rf_networks", "The networks. (a) EOGNet. (b) Generator, shared by the seven frontal channels. (c) Detector. "
        "(d) The five discriminators, used only in training.", width=7.0, wide=True)

    P.h2("Loss Functions")
    P.para("The generator loss has four groups: matching the clean signal, keeping clean EEG, removing real eye signal, "
           "and the adversarial terms (@F:rf_training@):", first=True)
    Ls = lambda n: sub("L", p(n))  # noqa: E731
    P.equation([
        t("L = ") + Ls("sup") + t(" + ") + Ls("SNR") + t(" + ") + p("½") + Ls("art") + t(" + ") + p("½") + Ls("band"),
        t("+ ") + p("2") + Ls("HFD") + t(" + ") + p("5") + Ls("idt") + t(" + ") + p("1.5") + Ls("rest"),
        t("+ ") + p("½") + Ls("keep") + t(" + ") + Ls("eog") + t(" + λ") + wrap(Ls("adv") + t(" + ") + Ls("fm"))])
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

    P.h2("Training Procedure")
    P.para("Each step draws 16 Klados windows, 12 OSF eye windows and 8 OSF rest windows, each rescaled by a random factor "
           "between 0.7 and 1.4. Fp1 and Fp2 are dropped from half of the Klados windows so that Klados matches the OSF montage. "
           "The eye reference for each window is drawn at random from recorded, estimated and none, so the EEG-only mode "
           f"is trained as much as the others. We use Adam {c('adam')} with a cosine learning rate {c('sgdr')} and evaluate an "
           f"exponential moving average of the weights {c('ema')}. After every epoch the model is scored on the Klados "
           "validation recordings and the OSF validation people with a score fixed in advance:", first=True)
    P.equation(p("score") + t(" = ") + frac(p("SNR"), p("10")) + t(" + ") + wrap(p("1 − RF")) + t(" − ") + p("2 ") + sub("R", p("rest")))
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

    P.h2("Inference Modes")
    P.para("At run time the method uses only the EEG. No EOG is given and every window is corrected. All main results "
           "in Section VI use this mode.", first=True)
    P.para("@F:rf_inference@ shows the full decision path. The same trained weights can also take an eye reference, "
           "either the EOG that EOGNet estimates from the EEG or a recorded EOG, and the detector can return windows "
           "without an eye event unchanged (gated mode). Nothing is retrained for any of these options. We test them only "
           "in the ablation studies (Section VII): a recorded EOG is not available in the setting we target, and gating "
           "trades eye removal for less change to clean EEG.")
    fig("rf_inference", "Run time. The main mode uses the EEG only and corrects every window. The other eye references "
        "and the detector (gated mode) are tested in the ablation studies.", width=7.0, wide=True)

    P.h2("Posterior-Channel Cleaning with ASR")
    P.para("The twelve central, temporal, parietal and occipital channels pose a different problem. On Klados their "
           f"input SNR is {f(raw_rg['non-frontal']['snr'])} dB, against {f(raw_rg['frontal']['snr'])} dB at the front, "
           "and the eye signal there is about 17 dB weaker, so the main risk is "
           "damaging good EEG. A method for the back should leave the signal alone unless something clearly abnormal "
           "appears.", first=True)
    P.para(f"We use ASR {c('mullen', 'chang')} here because its properties fit this job. It needs no EOG and no "
           "training data: it calibrates on the recording itself, taking its cleanest stretches as the reference for "
           "normal activity. It uses all channels together, so it judges a burst by its spatial pattern as well as its "
           "size. It runs in real time on short windows. Below its threshold it leaves the signal unchanged, which "
           "matches the main risk at the back. ASR slides a short window over the recording and rebuilds any part "
           "whose spread exceeds k standard deviations of the calibration range. All 19 channels go into ASR, and "
           f"only its twelve non-frontal outputs are kept. We do not use {NAME} at the back, because it was trained "
           "and tested on frontal channels only; nothing in its training shows it what a clean occipital channel "
           f"looks like. ASR is also the standard method for this purpose in EEG pipelines {c('chang', 'blum')}, and it "
           "needs no eye-signal estimate, so the back stage does not depend on EOGNet. These are reasons to choose "
           "ASR, not evidence that it scores best there, and Section VI measures what it adds.")
    P.para("ASR variants differ mainly in how they choose calibration data and how they handle covariance. Clean "
           "calibration data is the weak point when eye movements run through a whole recording, because stretches "
           "without eye activity may be short. We therefore compare seven variants:")
    P.bullets([
        f"asrpy {c('asrpy')}: a Python ASR that picks its calibration windows automatically from the recording.",
        f"ASR, clean_rawdata port: a port of the reference ASR in the clean_rawdata plug-in of EEGLAB {c('eeglab', 'chang')}.",
        f"rASR {c('blum')}: computes the covariances and their average on the Riemannian manifold instead of with "
        "Euclidean estimates.",
        "rASR, windowed: standard ASR with only the calibration covariances averaged in the Riemannian way. It stays "
        "close to standard ASR and is not a separate algorithm.",
        f"Adaptive ASR {c('tsai')}: moves the calibration reference along the recording, updating it with "
        "Hebbian and anti-Hebbian learning.",
        f"Juggler ASR {c('juggler')}: picks calibration samples one by one by clustering their amplitudes.",
        f"E-ASR {c('easr')}: a single-channel form that builds a delay-embedded matrix from one channel and runs ASR "
        "on it.",
    ])
    P.para(f"The clean_rawdata port, rASR, rASR windowed, Adaptive ASR and Juggler ASR use the implementations in "
           f"mne-denoise {c('mnedenoise')}; E-ASR is our delay embedding around its standard ASR. For every variant "
           f"except E-ASR the cutoff k is chosen in each fold on that fold's validation recordings (for asrpy, k = {kpf[0]:.0f} in one fold and {kpf[1]:.0f} in the other "
           "four); E-ASR uses k = 17, the value in its paper.")

    # ================================================================== III. Data
    P.h1("Experimental Setup")
    P.para("We use two public datasets: one with a known clean answer and one with real eye movements. "
           "@F:rf_protocol@ shows how each is used.", first=True)
    P.h2("Klados Dataset")
    P.para(f"Klados {c('klados')} has 53 recordings of 19-channel EEG at 200 Hz, 27 s each. The clean EEG and the eye "
           "signals were recorded separately and then mixed, so the clean answer is known. We also make extra mixtures "
           "with stronger sideways eye fields, which the original mixing lacks. We test with five-fold cross-validation. "
           "The recordings are split into five groups so that both recordings of one person stay in the same group; a "
           "model is trained on four groups and tested on the fifth, so each of the "
           f"{n_rec} recordings ({n_win} windows) is cleaned once by a model that never saw it. Each fold model is "
           f"trained for {cv_ep} epochs, and the CNN-LSTM uses the same folds. The final {NAME}, trained on all Klados "
           f"recordings for {epochs} epochs, is the model we use on OSF and in the signal plots; its Klados scores are "
           "in-sample and marked †.", first=True)
    P.h2("OSF Dataset")
    P.para(f"The OSF dataset {c('kobler')} has real EEG from 27 people who moved their eyes sideways, up and down, "
           "blinked, or rested. It has an EOG but no Fp1 and Fp2. We train on 17 people, tune on 3 and test on 7 that no "
           "model ever saw. Because there is no clean answer, we measure how much the output still follows the EOG.")
    P.h2("Windowing")
    P.para("All signals are resampled to 200 Hz, band-pass filtered to 0.5–40 Hz and cut into windows of 1,024 samples "
           "(5.1 s). On Klados the windows overlap by half; on OSF we take two windows per trial. Each recording is divided "
           "by a robust measure of its frontal size before it enters the networks, and the output is scaled back.",
           first=True)

    # ================================================================== Methods compared
    fig("rf_protocol", "Data and evaluation. Klados has a known clean signal and is tested with five-fold "
        "cross-validation, so every recording is cleaned by a model that never saw it. The OSF test participants were "
        "never seen by any model. The clean-input test measures how much clean EEG is changed.", width=7.0, wide=True)
    P.h2("Comparison Methods")
    P.para("Every method below runs on the same 1,024-sample windows of the same recordings, on the same held-out "
           "folds, and is scored by the same code. None uses the EOG at test time. EOG regression with the recorded "
           "EOG appears only in the ablation (Section VII), as a reference.", first=True)
    P.bullets([
        f"EOG regression {c('gratton', 'schlogl')}: each channel minus a least-squares-scaled copy of the recorded HEOG "
        "and VEOG. It needs the EOG, so it is a reference, not a competitor.",
        f"ICA + ICLabel {c('jung', 'iclabel')}: extended infomax ICA on all 19 channels of each recording (average "
        "reference and a 1 Hz high-pass for the fit only). Components that ICLabel labels as eye blink with "
        "probability above 0.5 are removed: their time courses are projected back onto every channel by least squares "
        "and subtracted, which keeps the input reference.",
        f"Plain VMD {c('vmd')}: the same decomposition as {NAME} (K = 3, α = 500), with the slowest component removed. "
        f"This is {NAME} without the learned gate.",
        f"SVMD + FCM {c('svmdfcm')}: successive VMD {c('svmd')} splits each channel; fuzzy c-means {c('fcm')} (2 clusters) groups the components "
        "by centre frequency, kurtosis and energy; the slow cluster (below 4 Hz) is removed.",
        f"VME-GMETV {c('vmegmetv')}: variational mode extraction pulls out one eye component per window (α = 20,000), "
        "which is then smoothed and removed.",
        f"ARMBR {c('armbr')}: finds blinks with an automatic threshold and regresses a blink reference built from Fp1 "
        "and Fp2 out of every channel (F7, F8 and Fz on OSF, which has no Fp1 or Fp2). We use the authors' package "
        "(armbr 2.0.12).",
        f"k-means + SSA {c('kmssa')}: a single-channel method. k-means on window features finds the eye segments, and "
        "singular spectrum analysis removes the eye component from them. We implemented the published steps; the "
        "paper band-passes at 1–30 Hz, we keep our 0.5–40 Hz data.",
        f"EEGOAR-Net {c('eegoar')}: a U-Net trained by its authors to reduce eye artifacts in any montage. We use the "
        "published weights at 128 Hz. Fp1 and Fp2 are not among its inputs and pass through unchanged.",
        f"IC-U-Net {c('icunet')}: a U-Net trained by its authors on mixtures of ICA components. We use the published "
        "weights at 256 Hz; 11 of its 30 inputs are interpolated from our 19 channels.",
        "CNN-LSTM: a convolutional and recurrent network trained on the same Klados folds and OSF windows as "
        "SuperFrontalGAN, with the same choice of EOG inputs.",
        f"ASR on the whole head {c('mullen')}: asrpy on all 19 channels at the same cutoffs as our back-of-head ASR.",
    ])
    P.para(f"Neither EEGOAR-Net nor IC-U-Net was trained on Klados, and both had to be adapted to our montage, so "
           "their scores show how well the published models transfer to these recordings, not what the same "
           f"architectures would reach if retrained. Run times are measured per window on a CPU. For {NAME} we add the "
           "VMD time to the network time.")

    # ================================================================== Metrics
    P.h2("Evaluation Metrics")
    P.para("A cleaning method has two jobs: remove the eye signal and keep the brain signal. We measure both, on both "
           "datasets, with twelve numbers. Klados gives the clean truth, so it measures accuracy directly; OSF gives real "
           "eye movements and resting EEG from unseen people, so it measures removal and preservation in real use.",
           first=True)
    P.h3("Accuracy on Klados")
    P.para("For each frontal channel we compare the output ŝ with the clean EEG s, then average over channels, windows "
           "and recordings:")
    P.equation(p("SNR") + t(" = ") + p("10 ") + sub(p("log"), p("10")) + wrap(frac(
        total(sup("s", p("2"))), total(sup(wrap(hat("s") + t(" − s")), p("2"))))))
    P.equation([p("ΔSNR = SNR − ") + sub(p("SNR"), p("in")) + p(","), p("RRMSE = ")
               + frac(p("RMS") + wrap(hat("s") + t(" − s")), p("RMS") + wrap("s"))])
    P.equation(p("CC = ") + frac(p("cov") + wrap(hat("s") + t(", s")), sub("σ", hat("s")) + sub("σ", "s")))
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
    P.equation(sub("E", "b") + t(" = ") + wrap(p("10 ") + sub(p("log"), p("10")) + wrap(frac(
        sub("P", "b") + wrap(hat("s")), sub("P", "b") + wrap("s"))), "|", "|"))
    P.para("E_b is in dB; 0 dB means the band power is exactly right and 1 dB is a 26 % power error. The band error is "
           f"the mean over the five bands. We also measure how irregular the signal is with the Higuchi fractal dimension "
           f"(HFD) {c('higuchi')}, which is widely used to characterise EEG {c('accardo')}. For a signal of N samples, the "
           "curve length at scale k is")
    P.equation([
        t("L(k) = ") + frac(p("1"), "k") + total(frac(t("N − 1"), wrap(frac(t("N − m"), "k"), "⌊", "⌋") + sup("k", p("2"))),
                                                  t("m = 1"), "k"),
        t("× ") + total(p("|") + t("x(m + ik)"), "i"),
        t("− x(m + (i − 1)k)") + p("|")])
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
    P.equation(p("RF = ") + frac(
        total(wrap(p("cov") + wrap(sub(hat("s"), "c") + t(", e")), "|", "|"), "c"),
        total(wrap(p("cov") + wrap(sub("x", "c") + t(", e")), "|", "|"), "c")))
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
    P.para(f"Every result in this section uses {NAME} with the EEG only: no EOG is given and every window is corrected. "
           f"We start with the held-out test on all {n_rec} Klados recordings, then compare all twelve measures, check "
           "removal on real eye movements and examine accuracy in detail. Single signals show what the numbers look "
           "like. We then score the whole head and the back of the head, look inside the generator, and explain, "
           f"method by method, why {NAME} does better.", first=True)
    P.h2("Held-Out Evaluation on Klados")
    cvrows = [["Uncorrected", f(K("raw")), "–", "–", "–", "0"]]
    for n, m in BL + [("CNN-LSTM", "cnn")]:
        cvrows.append([n, f(KB(m)), f(gain(m)), f"{won(m)}/{n_rec}", sci(pw[m]),
                       f(r.clean_input(m)[0], 1, True)])
    cvrows.append([NAME, f"{f(CVS['none']['snr'])} ± {f(CVS['none']['snr_sd'])}", "–", "–", "–",
                   f(r.clean_input("cv", "none")[0], 1, True)])
    P.para(f"@T:cv@ and @F:rf_cv5@ give the main result. Each of the {n_rec} recordings is cleaned by the fold model "
           f"that never saw it, and every other method runs on exactly the same {n_win} windows. {NAME} "
           f"reaches {f(fin['none'])} dB (SD {f(CVS['none']['snr_sd'])} dB over recordings). The strongest other method "
           f"is the CNN-LSTM at {f(KB('cnn'))} dB, which {NAME} beats by {f(gain('cnn'))} dB on average. The "
           f"{NUM[ntf]} methods without training reach {f(min(tf_snr))} to {f(max(tf_snr))} dB, and the two pretrained "
           f"networks {f(bl_snr['eegoarnet'])} and {f(bl_snr['icunet'])} dB; {NAME} is "
           f"{f(min(gain(m) for _, m in BL))} to {f(max(gain(m) for _, m in BL))} dB higher. It scores higher on every "
           f"recording against {NUM.get(len(pw) - len(won_part), len(pw) - len(won_part))} of the {NUM[len(pw)]} "
           f"methods, and on {won_txt} of the {n_rec} recordings against the other two (@F:rf_cv5@a, b), so the gain is not carried by a few "
           f"easy recordings; the paired Wilcoxon test gives p ≤ {sci(max(pw.values()))} against every method. The "
           f"worst single recording still reaches {f(CVS['none']['snr_min'])} dB, and Section VII gives the score of "
           "each fold.", first=True)
    tab("cv", f"Held-out test: all {n_rec} Klados recordings, frontal channels, EEG only",
        ["Method", "SNR dB", "Gain dB", "Recordings won", "Wilcoxon p", "Clean chg %"], cvrows,
        [2.0, 0.75, 0.75, 0.7, 0.8, 0.65], wide=True,
        note=f"Five-fold cross-validation: each recording is tested once by a model trained without it. Gain and "
             f"recordings won compare {NAME} with each method on the same recordings. ± one SD over recordings.")
    fig("rf_cv5", f"Held-out test on all {n_rec} Klados recordings, EEG only. (a) SNR of {NAME} against the CNN-LSTM "
        "and ICA + ICLabel on the same recording; every point below the diagonal is a recording where SuperFrontalGAN "
        "is better. (b) SNR gain per recording over each method; black: mean.", width=5.7, wide=True)
    P.para(f"The held-out test also shows how far in-sample scores can mislead. The final {NAME}, trained on all "
           f"recordings for {epochs} epochs, scores {f(fin_is['none'])} dB on the fold-0 recordings; the fold-0 model, "
           f"which never saw them, scores {f(CVS['none']['snr_per_fold'][0])} dB on the same recordings. The final model "
           f"also trained longer ({epochs} against {cv_ep} epochs), so the gap mixes seen data with training length, and "
           "we cannot separate the two here. Either way, in-sample Klados numbers should not be used to compare methods. "
           "All Klados comparisons below are therefore held out; the few in-sample results we still show are marked †.")
    P.h2("Comparison with EEG-Only Methods")
    def mrow(name, train, m, tag="always", ms="–"):
        km = "cv" if m == "final" else m                         # Klados held out; OSF from the final model
        ci = r.clean_input(km, "none", tag)
        oo = lambda k: r.osf(m, k, "none", tag, folds=(0,))  # noqa: E731
        return [name, train, f(K(km, tag=tag)), f(ci[0], 0 if m == "raw" else 1, True),
                f(oo("corr_H")), f(oo("corr_V")), f(oo("corr_B")), f(oo("rest_change")), ms]
    rows = [mrow("Uncorrected", "–", "raw")]
    rows += [mrow(n, "pretrained" if (n, m) in BL_NET else "none", m, ms=f(r.ms(m), 0)) for n, m in BL]
    rows += [mrow("CNN-LSTM", "trained", "cnn"),
             mrow(f"**{NAME}**", "trained", "final", ms=f"{f(sf_ms, 0)}")]
    P.para(f"@T:main@ and @F:rf_main@ compare {NAME} with the {NUM[nb]} published methods and the CNN-LSTM, all "
           f"without EOG, on Klados and on the unseen OSF people. {NAME} reaches {f(fin['none'])} dB on Klados; the "
           f"best published method, {bl_name[best_bl]}, reaches {f(bl_snr[best_bl])} dB. The "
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
             f"{NAME}, 7 unseen people. Pretrained: published weights, not trained on Klados. Run times on a CPU; the "
             "SuperFrontalGAN time includes VMD.")
    fig("rf_main", f"(a) Held-out Klados SNR against damage to clean EEG; top left is best. (b) SNR at the front and "
        f"over the whole head on all {n_rec} recordings: ASR on the whole head, {NAME} at the front with the back "
        f"unchanged, and {NAME} at the front with ASR at the back.", width=7.0, wide=True)
    P.para(f"@F:rf_recs@ shows the spread over the {n_rec} recordings. @F:rf_cost@ sets run time against damage to "
           f"clean EEG. {NAME} changes clean EEG the least ({f(ci_f, 1, True)} %, against "
           f"{pct(r.clean_input('cnn')[0])} for the CNN-LSTM and at least {pct(min(bl_ci.values()))} for the others), "
           "and it runs faster than ICA + ICLabel and SVMD + FCM.")
    fig("rf_recs", f"Klados SNR per recording (dots) and mean (bar) for each EEG-only method, all {n_rec} recordings "
        "held out.", width=7.0, wide=True)
    fig("rf_cost", "(a) Run time per window on a CPU (SuperFrontalGAN includes VMD). (b) Change to clean EEG.",
        width=3.45)
    P.para("The methods fall into four groups. ICA + ICLabel changes clean EEG little because it removes little of "
           "the frontal eye signal: blinks and vertical movements keep almost all of their EOG correlation "
           f"({f(O('ica_iclabel', 'corr_B'))} and {f(O('ica_iclabel', 'corr_V'))}). The two pretrained networks transfer "
           f"poorly to Klados: EEGOAR-Net reaches {f(bl_snr['eegoarnet'])} dB and leaves Fp1 and Fp2 as they are, and "
           f"IC-U-Net, with 11 of its 30 inputs interpolated, ends at {f(bl_snr['icunet'])} dB, below the uncorrected "
           f"input ({f(K('raw'))} dB). ARMBR and k-means + SSA target blinks and remove them well "
           f"({f(O('armbr', 'corr_B'))} and {f(O('kmeans_ssa', 'corr_B'))} left), but they change clean EEG by "
           f"{pct(bl_ci['armbr'])} and {pct(bl_ci['kmeans_ssa'])}. The three "
           "decomposition methods sit at the other end: they remove the slow band in every window, which clears most of "
           f"the eye signal but takes the slow brain waves with it, so clean EEG changes by {pct(min(bl_ci['vmd_plain'], bl_ci['svmd_fcm'], bl_ci['vme_gmetv']))} "
           f"or more. The trained models, the CNN-LSTM and {NAME}, learn when to remove. {NAME} goes further because it "
           "works on VMD components: the faster components that carry α, β and γ rhythms can be left as they are, and "
           "the slow component is removed mainly while an eye event is happening.")
    from make_figures_final import scorecard
    sc_n, sc_m, sc_V, sc_R = scorecard(r)
    sc_first = [sc_m[j] for j in range(len(sc_m)) if sc_R[-1, j] == 1]
    sc_win = {sc_m[j]: sc_n[int(np.argmin(sc_R[:, j]))] for j in range(len(sc_m))}
    sc_rank = {sc_m[j]: int(sc_R[-1, j]) for j in range(len(sc_m))}
    WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
            10: "ten", 11: "eleven", 12: "twelve"}
    kl_all = all(m_ in sc_first for m_ in sc_m[:6])
    fig("rf_scorecard", f"All twelve measures for every EEG-only method. Colour shows the rank in each column (green: "
        f"best, red: worst); bold marks the best value. {NAME} is first on {len(sc_first)} of 12 measures (Klados: "
        "held out; OSF: unseen people).", width=7.0, wide=True)
    P.para(f"@F:rf_scorecard@ puts all twelve measures side by side and colours each column by rank. {NAME} is first "
           f"on {WORD[len(sc_first)]} of the 12" +
           (": all six Klados measures (SNR, CC, RRMSE, HFD deviation, band error and clean-input change)"
            if kl_all and len(sc_first) == 6 else ": " + ", ".join(sc_first)) +
           f", and it ranks {sc_rank['B left']} on the OSF blink leftover, {sc_rank['H left']} on sideways and "
           f"{sc_rank['V left']} on vertical. Each OSF column is won by a method that pays for it elsewhere. "
           f"{sc_win['B left'].replace('+', ' + ')} leaves the least blink signal ({f(OB('kmeans_ssa', 'corr_B'), 3)} "
           f"against {f(O('final', 'corr_B'), 3)}) but changes resting EEG by {pct(OB('kmeans_ssa', 'rest_change'))} "
           f"and clean EEG by {pct(bl_ci['kmeans_ssa'])}. "
           "The CNN-LSTM is first on the three resting-EEG measures: it changes resting "
           f"trials by {pct(OB('cnn', 'rest_change'))} against {pct(O('final', 'rest_change'))}, but it also leaves "
           f"more of the slow eye drift they contain (rest |r| with the EOG {f(OB('cnn', 'rest_corr_max'))} against "
           f"{f(O('final', 'rest_corr_max'))}), so part of the extra change by {NAME} is drift being removed. SVMD + FCM "
           f"and plain VMD come lower on the sideways and vertical leftovers ({f(OB('svmd_fcm', 'corr_H'))} and "
           f"{f(OB('vmd_plain', 'corr_V'))} against {f(O('final', 'corr_H'))} and {f(O('final', 'corr_V'))}), but only by "
           f"changing resting EEG by {pct(OB('svmd_fcm', 'rest_change'))} and {pct(OB('vmd_plain', 'rest_change'))}.")

    P.h2("Evaluation on Real Eye Movements")
    P.para(f"On the seven unseen OSF people (@F:rf_osf@), {NAME} lowers the sideways correlation from "
           f"{f(O('raw', 'corr_H'))} to {f(O('final', 'corr_H'))}, the vertical one from {f(O('raw', 'corr_V'))} to "
           f"{f(O('final', 'corr_V'))} and the blink one from {f(O('raw', 'corr_B'))} to {f(O('final', 'corr_B'))}. "
           "Vertical movements are the hardest case, because their slow, even field at the forehead resembles slow "
           f"brain activity. The α and β power of resting EEG changes by only {f(O('final', 'rest_ab_db'), 2)} dB.",
           first=True)
    rows = []
    OM = [("Uncorrected", "raw")] + BL + [("CNN-LSTM", "cnn"), (NAME, "final")]
    for n, m in OM:
        oo = lambda k: r.osf(m, k, "none", "always", folds=(0,))  # noqa: E731
        rows.append([n, f(oo("corr_H")), f(oo("corr_V")), f(oo("corr_B")), f(oo("rf")), f(oo("rest_change")),
                     f(oo("rest_corr_max")), f(oo("rest_ab_db"))])
    tab("osf", "OSF test (seven unseen people): eye signal left and change to resting EEG, all methods",
        ["Method", "H left", "V left", "B left", "Eye cov. left", "Rest chg", "Rest |r| EOG", "Rest α+β dB"], rows,
        [1.75, 0.5, 0.5, 0.5, 0.62, 0.55, 0.62, 0.62], wide=True,
        note="H/V/B left: correlation of the output with the EOG on sideways, vertical and blink "
             "trials. Eye cov. left: share of the eye covariance left. Rest: change to resting trials, their remaining "
             "link to the EOG and the change in α+β power. Lower is better in every column.")
    fig("rf_osf", "OSF, seven unseen people, no EOG. (a) Eye signal left on sideways, vertical and blink trials. "
        "(b) Change to resting trials and their remaining link to the EOG.", width=7.0, wide=True)
    P.para(f"@T:osf@ lists every measure and @F:rf_participants@ shows each test person separately. {NAME} lowers the "
           "eye signal for every one of the seven people, on every kind of eye event.")
    fig("rf_participants", "Eye signal left per OSF test person, no EOG: uncorrected, CNN-LSTM and SuperFrontalGAN.",
        width=7.0, wide=True)

    P.para(f"The covariance measure tells the same story with size included. {NAME} leaves "
           f"{pct(O('final', 'rf'))} of the eye covariance, against {pct(OB('ica_iclabel', 'rf'))} for ICA + ICLabel, "
           f"{pct(OB('cnn', 'rf'))} for the CNN-LSTM and {pct(OB('vme_gmetv', 'rf'))} for VME-GMETV. The blink result "
           f"stands out: blinks are the largest and most common eye artifact, and {NAME} cuts their correlation with the "
           f"VEOG from {f(O('raw', 'corr_B'))} to {f(O('final', 'corr_B'))}. Only k-means + SSA leaves less "
           f"({f(OB('kmeans_ssa', 'corr_B'), 3)} against {f(O('final', 'corr_B'), 3)}), and it changes resting EEG by "
           f"{pct(OB('kmeans_ssa', 'rest_change'))} against {pct(O('final', 'rest_change'))} for {NAME}. SVMD + FCM "
           f"leaves {f(OB('svmd_fcm', 'corr_B'))}, and ICA + ICLabel leaves blinks almost untouched "
           f"({f(OB('ica_iclabel', 'corr_B'))}). On resting trials the slow eye drift falls from "
           f"{f(O('raw', 'rest_corr_max'))} to {f(O('final', 'rest_corr_max'))}.")
    P.h2("Residual Correlation with HEOG and VEOG")
    P.para("Correlation with the recorded EOG is the most direct test of eye signal left in real EEG. OSF has no clean "
           "truth, so it has no SNR; the EOG correlation takes the place of SNR there. On sideways trials we correlate "
           "each frontal channel with the HEOG, on vertical and blink trials with the VEOG, and take |r| so that the "
           "opposite polarity at F7 and F8 does not cancel. The EOG is used only for scoring here. @T:corr@ lists every "
           "method.", first=True)
    crow = lambda lab, g: [lab] + [f(g(k)) for k in ("corr_H", "corr_V", "corr_B", "rest_corr_max", "rf")]  # noqa: E731
    crows = [crow("Uncorrected", lambda k: O("raw", k))]
    crows += [crow(n, lambda k, m=m: OB(m, k)) for n, m in BL + [("CNN-LSTM", "cnn")]]
    crows += [crow(NAME, lambda k: O("final", k))]
    tab("corr", "Correlation of the output with the EOG on OSF (7 unseen people)",
        ["Method", "|r| HEOG, sideways", "|r| VEOG, vertical", "|r| VEOG, blink", "Rest max |r|", "Eye cov. left"],
        crows, [1.9, 0.75, 0.75, 0.75, 0.7, 0.7], wide=True,
        note="0 means no eye signal left. Rest max |r|: the larger of the HEOG and VEOG correlations on resting trials "
             "(slow eye drift).")
    P.para(f"{NAME} lowers the HEOG correlation on sideways trials from {f(O('raw', 'corr_H'))} to "
           f"{f(O('final', 'corr_H'))} (an {pct(1 - O('final', 'corr_H') / O('raw', 'corr_H'))} drop), the VEOG "
           f"correlation on vertical trials from {f(O('raw', 'corr_V'))} to {f(O('final', 'corr_V'))} and on blinks from "
           f"{f(O('raw', 'corr_B'))} to {f(O('final', 'corr_B'))} (a {pct(1 - O('final', 'corr_B') / O('raw', 'corr_B'))} "
           f"drop). ICA + ICLabel leaves the VEOG "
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
        cif = lambda x: "–" if x is None else f(x, 2 if x < 0.01 else 1, True)  # noqa: E731
        krows = [["Clean EEG (floor)", f(fl["corr_H"], 3), f(fl["corr_V"], 3), "0", "–", "–"],
                 kcrow("Uncorrected", "raw", "-", f(K1("raw")), "–")]
        for n, m in [b_ for b_ in BL if b_[1] in ("vme_gmetv", "vmd_plain", "svmd_fcm")]:
            krows.append(kcrow(n, m, "-", f(K1(m)), cif(r.clean_input(m, "none")[0])))
        krows.append(kcrow("CNN-LSTM", "cnnlstm", "none", f(K1("cnn")), cif(r.clean_input("cnn", "none", folds=(0,))[0])))
        krows.append(kcrow(f"{NAME} †", "sfgan_r3c", "none_always", f(K("final")), cif(r.clean_input("final", "none")[0])))
        sn = KC["sfgan_r3c"]["none_always"]
        kgap = {m: gap(KC[m][t]["corr_H"], KC[m][t]["corr_V"]) for m, t in
                (("vme_gmetv", "-"), ("vmd_plain", "-"), ("svmd_fcm", "-"), ("cnnlstm", "none"))}
        P.para("On Klados we can measure the same EOG correlation and also know what it should be. The clean EEG itself "
               f"correlates with the HEOG and VEOG at {f(fl['corr_H'], 3)} and {f(fl['corr_V'], 3)}, because the eye "
               "channels also pick up frontal brain activity. A perfect method lands on this floor, not at zero: a value "
               "above it means eye signal is left, and a value below it means brain activity was removed together with "
               f"the eye signal. This measure is so far available only for the 11 fold-0 recordings, where we scored the "
               f"final {NAME}, which saw them in training (†), and for the three decomposition methods and the "
               "CNN-LSTM. @T:klcorr@ and @F:rf_klcorr@ give the values, with the gap to the floor, the SNR and the "
               "clean-input change side by side.")
        tab("klcorr", "Klados: correlation of the output with the HEOG and VEOG (11 fold-0 recordings)",
            ["Method", "|r| HEOG", "|r| VEOG", "Gap to floor", "SNR dB", "Clean chg %"], krows,
            [2.1, 0.6, 0.6, 0.65, 0.6, 0.7], wide=True,
            note="Gap to floor: mean of |r − floor| over HEOG and VEOG; lower is better. † in-sample. CNN-LSTM: fold-0 "
                 "model, which never saw these recordings.")
        P.para(f"The uncorrected input correlates {f(KC['raw']['-']['corr_H'], 2)} with the HEOG and "
               f"{f(KC['raw']['-']['corr_V'], 2)} with the VEOG. {NAME} brings this down to {f(sn['corr_H'], 2)} and "
               f"{f(sn['corr_V'], 2)}, within {f(gap(sn['corr_H'], sn['corr_V']), 3)} of the clean floor, the closest of "
               f"the methods in the table (in-sample); the next closest is VME-GMETV at {f(kgap['vme_gmetv'], 3)}. "
               f"The CNN-LSTM ({f(KC['cnnlstm']['none']['corr_H'], 2)}, {f(KC['cnnlstm']['none']['corr_V'], 2)}) "
               "leaves clear eye activity. Plain VMD and SVMD + FCM go far below the floor "
               f"({f(KC['vmd_plain']['-']['corr_H'], 2)} and {f(KC['svmd_fcm']['-']['corr_H'], 2)} with the HEOG). That is over-removal: "
               "they delete the whole slow band, brain activity included, which is why their held-out SNR stays below "
               f"{f(max(bl_snr[m] for m in ('vmd_plain', 'svmd_fcm', 'vme_gmetv')) + 0.5, 0)} dB and they change clean EEG by "
               f"{pct(min(bl_ci['vmd_plain'], bl_ci['svmd_fcm']))} to {pct(max(bl_ci['vmd_plain'], bl_ci['svmd_fcm']))}.")
        fig("rf_klcorr", "Klados: correlation of the output with the HEOG and VEOG. Dashed: the clean-EEG floor; values "
            f"below it (grey) mean brain activity was removed. {NAME} is in-sample (†); the CNN-LSTM never saw these "
            "recordings.", width=6.3, wide=True)
    else:
        P.para("On Klados the clean truth is known, so we measure correlation with the clean EEG (CC) rather than with "
               f"the EOG: {NAME} reaches {f(K('cv', 'cc'), 3)}.")

    P.h2("Reconstruction Accuracy and Signal Preservation")
    rows = []
    KM = [("Uncorrected", "raw")] + BL + [("CNN-LSTM", "cnn"), (NAME, "cv")]
    for n, m in KM:
        ci = r.clean_input(m, "none")[0]
        rows.append([n, f(K(m)), f(K(m, "dsnr")), f(K(m, "rrmse"), 3), f(K(m, "cc"), 3), f(K(m, "band_mean")),
                     f(K(m, "hfd_dev"), 4), f(K(m, src="kphys")),
                     "–" if ci is None else f(ci, 0 if m == "raw" else 1, True)])
    P.para("OSF tests removal on real eye movements but has no clean signal. On Klados the clean signal is known, so "
           "here we measure how close each output comes to it, in total and per frequency band.", first=True)
    P.para(f"@T:klados@ gives every measure. {NAME} has the lowest error (RRMSE "
           f"{f(K('cv', 'rrmse'), 3)}) and the highest correlation with the clean EEG (CC {f(K('cv', 'cc'), 3)}) "
           f"of all EEG-only methods. On the mixtures with stronger sideways eye fields it keeps "
           f"{f(K('cv', src='kphys'))} dB, against {f(K('cnn', src='kphys'))} dB for the CNN-LSTM, while the published methods stay between "
           f"{f(min(K(m, src='kphys', **F0) for _, m in BL))} and {f(max(K(m, src='kphys', **F0) for _, m in BL))} dB.",
           first=True)
    tab("klados", f"Klados, all {n_rec} recordings held out, frontal channels: all measures",
        ["Method", "SNR dB", "ΔSNR", "RRMSE", "CC", "Band dB", "HFD dev.", "Strong-sideways SNR", "Clean chg %"], rows,
        [1.8, 0.55, 0.55, 0.65, 0.55, 0.55, 0.6, 0.85, 0.7], wide=True,
        note="RRMSE: error size relative to the clean EEG (lower is better). CC: correlation with the clean EEG. "
             "Band dB: mean band-power error over δ–γ. HFD dev.: change in signal roughness. Strong-sideways SNR: on "
             "the extra mixtures with stronger sideways eye fields.")
    rows = []
    for n, m in [("Uncorrected", "raw")] + BL + [("CNN-LSTM", "cnn"), (NAME, "cv")]:
        rows.append([n] + [f(K(m, b)) for b in ("band_delta", "band_theta", "band_alpha", "band_beta", "band_gamma")])
    tab("bands", "Band-power error per band, EEG only (dB)", ["Method", "δ", "θ", "α", "β", "γ"], rows,
        [1.32, 0.4, 0.4, 0.4, 0.4, 0.4], note=f"|10 log₁₀(P_out / P_clean)| on all {n_rec} Klados recordings, held out. Lower is better.")
    band_keys = ("band_delta", "band_theta", "band_alpha", "band_beta", "band_gamma")
    band_beat = [b_ for b_ in band_keys if any(K(m, b_, **F0) < K('cv', b_) for _, m in BL + [("", "cnn")])]
    P.para(f"@T:bands@ and @F:rf_bands@ break the error down by brain rhythm. Most of the error left by {NAME} is in "
           f"the slow δ band ({f(K('cv', 'band_delta'))} dB), which the eye artifact shares with the brain. " +
           ("Its errors in all five bands are the lowest of all methods. " if not band_beat else
            f"Its errors are the lowest of all methods except in {', '.join(band_beat)}. ") +
           f"Plain VMD and SVMD + FCM remove the whole "
           f"slow component and leave a δ error of {f(K('vmd_plain', 'band_delta', **F0))} and "
           f"{f(K('svmd_fcm', 'band_delta', **F0))} dB.")
    fig("rf_bands", f"Band-power error per band (log scale) on all {n_rec} Klados recordings, held out, EEG only.",
        width=7.0, wide=True)

    P.h2("Spectral and Complexity Preservation")
    P.para(f"Removing eye signal is only useful if the brain signal survives. @F:rf_preserve@ collects the four "
           f"preservation measures. On Klados the HFD of the {NAME} output differs from the clean truth by "
           f"{f(K('cv', 'hfd_dev'), 4)}, the smallest of all EEG-only methods and {f(KB('ica_iclabel', 'hfd_dev') / K('cv', 'hfd_dev'), 0)} "
           f"times smaller than for ICA + ICLabel; the output correlates {f(K('cv', 'cc'), 3)} with the clean signal, "
           f"against {f(KB('cnn', 'cc'), 3)} for the CNN-LSTM and at most {f(max(KB(m, 'cc') for _, m in BL), 3)} for the "
           f"published methods. The band errors (@T:bands@) show where the others fail: plain VMD and SVMD + FCM "
           f"distort δ by {f(KB('vmd_plain', 'band_delta'))} and {f(KB('svmd_fcm', 'band_delta'))} dB, because they delete "
           f"the slow component outright; {NAME} keeps δ within {f(K('cv', 'band_delta'))} dB and β and γ within "
           f"{f(max(K('cv', 'band_beta'), K('cv', 'band_gamma')), 2)} dB.")
    P.para(f"On the resting EEG of unseen people, {NAME} changes the HFD by {f(O('final', 'rest_hfd'), 3)} and the "
           f"α + β power by {f(O('final', 'rest_ab_db'))} dB. The CNN-LSTM changes them less "
           f"({f(OB('cnn', 'rest_hfd'), 3)} and {f(OB('cnn', 'rest_ab_db'))} dB) and, as noted above, also removes less "
           f"of the slow eye drift at rest. Plain VMD changes them by {f(OB('vmd_plain', 'rest_hfd'), 3)} and "
           f"{f(OB('vmd_plain', 'rest_ab_db'))} dB. VME-GMETV and SVMD + FCM change α + β slightly less than {NAME} "
           f"({f(OB('vme_gmetv', 'rest_ab_db'))} and {f(OB('svmd_fcm', 'rest_ab_db'))} dB) but change the resting waveform "
           f"by {pct(OB('vme_gmetv', 'rest_change'))} and {pct(OB('svmd_fcm', 'rest_change'))}. Together with the "
           f"clean-input change of {f(ci_f, 1, True)} %, this means a study that runs {NAME} keeps most of the rhythms "
           "and the complexity of the EEG it cares about.")
    fig("rf_preserve", f"Neural preservation, EEG only. (a, b) Klados, against the clean truth, held out. (c, d) Resting "
        f"EEG of the seven unseen OSF people. Lower is better except in (b).", width=7.0, wide=True)

    P.h2("Time-Domain Examples")
    who = (f"cleaned by the final {NAME} with the EEG only. The Klados windows were part of its training (†); the OSF "
           "windows come from people it never saw" if FINAL_SIG else
           f"cleaned by a {NAME} model that was trained without these recordings and people")
    P.para(f"@F:rf_sig_klados@ and @F:rf_sig_osf@ show single windows, {who}. On Klados (@F:rf_sig_klados@) the output "
           "follows the clean signal closely; the remaining error sits at the start and end of each eye movement, where "
           "the slow component changes fastest.", first=True)
    fig("rf_sig_klados", "Klados window on Fp1 and F8. Red: input; grey: clean truth; blue: SuperFrontalGAN, EEG only. "
        "Bottom: remaining error.", width=7.0, wide=True)
    P.para("On OSF (@F:rf_sig_osf@) the sideways and blink artifacts on F7 and F8 are "
           "removed in the shaded spans, and the output follows the EEG elsewhere. The vertical window keeps a small "
           "vertical movement, which matches the higher vertical leftover in @T:osf@.")
    fig("rf_sig_osf", "OSF windows on F7 and F8 for each eye event. Red: input; blue: output, EEG only; shaded: where "
        "signal was removed; bottom: the EOG, shown for reference only.", width=7.0, wide=True)
    if FINAL_SIG:
        P.para(f"@F:rf_sig_more@ shows six more OSF windows, two per eye event, and two more Klados windows, so the "
               "single examples above are not hand-picked. The OSF windows sit at one quarter and three quarters of each "
               "condition in the test set, and the Klados windows are the largest artifact in the next two recordings.")
        fig("rf_sig_more", f"More windows cleaned by {NAME} with the EEG only. Rows 1–3: two OSF windows per eye event "
            "on F7 or F8. Row 4: two Klados windows on Fp1 with the clean truth (grey, †). Shaded: removal active.",
            width=7.0, wide=True)
    b7, b8, h7, h8 = SS[("osf_B", "F7")], SS[("osf_B", "F8")], SS[("osf_H", "F7")], SS[("osf_H", "F8")]
    P.para(f"@F:rf_sig_compare@ puts {NAME} next to the CNN-LSTM on the same OSF windows, both without EOG. On the "
           f"blink window the correlation with the EOG on F8 falls from {f(b8['before'])} to {f(b8['none'])} with "
           f"{NAME} and to {f(b8['cnn'])} with the CNN-LSTM; on the sideways window it falls from {f(h8['before'])} to "
           f"{f(h8['none'])} and {f(h8['cnn'])}.")
    fig("rf_sig_compare", f"{NAME} and the CNN-LSTM on the same OSF test windows, both without EOG.", width=7.0, wide=True)
    pa_ = r.osf_part("final", "rest_change", "none")
    P.para(f"@F:rf_sig_rest@ looks at resting EEG, where nothing should be removed. On the resting window the output "
           f"differs from the input by at most {f(max(SS[('osf_rest', 'F7')]['removed'], SS[('osf_rest', 'F8')]['removed']), 2)} "
           "µV, and the spectra before and after lie on top of each "
           "other from 0.5 to 40 Hz, including the α and β bands. Across the seven OSF test people, resting EEG changes "
           f"by {pct(min(pa_.values()))} to {pct(max(pa_.values()))}. The people with the largest changes are those whose "
           "resting trials still contain eye drift, so part of this change is eye signal being removed.")
    fig("rf_sig_rest", "Resting EEG before and after: (a) time signal, (b) spectrum, (c) change per person.",
        width=7.0, wide=True)

    P.h2("Whole-Head Evaluation")
    P.para(f"The front is only part of the head. Here we score all 19 channels of all {n_rec} recordings together, "
           "with the fold model that never saw each recording, and compare the regional design with ASR applied to "
           "the whole head.", first=True)
    keep = [("Uncorrected", "raw"), ("ASR on all 19 channels", "ASR k=val whole head (all 19 ch)"),
            ("Uncorrected front + ASR back", "raw front + ASR k=val back"),
            (f"{NAME} front, back unchanged", "SF-GAN [none] + back unchanged"),
            (f"**{NAME} front + ASR back**", "SF-GAN [none] + ASR k=val back")]
    regs = ["frontal", "central", "temporal", "parietal", "occipital", "whole"]
    P.para(f"@T:wholehead@ and @F:rf_regions@ compare the regional design with ASR applied to the whole head. ASR on all "
           f"19 channels raises the whole-head SNR from {f(wh_raw['whole']['snr'])} to {f(wh_asr['whole']['snr'])} dB, "
           f"but reaches only {f(wh_asr['frontal']['snr'])} dB at the front, where eye artifacts are too large and too "
           f"frequent for it. With {NAME} at the front and ASR at the back, the front reaches {f(wh_n['frontal']['snr'])} "
           f"dB and the whole head {f(wh_n['whole']['snr'])} dB. On clean EEG, ASR changes the frontal channels by "
           f"{pct(wh_ci['ASR kval front'])}.", first=True)
    P.para(f"The whole gain over whole-head ASR comes from the front. The back channels of Klados start at "
           f"{f(wh_raw['non-frontal']['snr'])} dB before cleaning, and ASR leaves them at "
           f"{f(wh_n['non-frontal']['snr'])} dB on average. Leaving the back unchanged gives the same whole-head score "
           f"({f(wh_nb['whole']['snr'])} against {f(wh_n['whole']['snr'])} dB): back-of-head ASR helps in "
           f"{sum(d_ > 0 for d_ in bdiff)} folds (up to {f(max(bdiff))} dB) and hurts in {sum(d_ < 0 for d_ in bdiff)} "
           f"(down to {f(min(bdiff))} dB). On Klados, therefore, plain ASR at the back should not be credited with the "
           "improvement. The next subsection tests whether a different ASR variant does better there. Here, as in "
           f"the rest of the paper, whole-head asrpy uses the cutoff k chosen per fold on the whole-head validation "
           "score.")
    tab("wholehead", "SNR (dB) per region over all 19 channels, EEG only",
        ["Configuration", "Frontal", "Central", "Temporal", "Parietal", "Occipital", "Whole"],
        [[lab] + [f(W[k][gg]["snr"]) for gg in regs] for lab, k in keep],
        [2.4, 0.62, 0.62, 0.65, 0.65, 0.65, 0.6], wide=True,
        note=f"All {n_rec} Klados recordings, held out. ASR (asrpy) cutoff k chosen per fold on validation recordings.")
    fig("rf_regions", f"SNR per scalp region over all 19 channels, all {n_rec} Klados recordings held out.",
        width=5.4, wide=True)

    P.h2("ASR Variants on Posterior Channels")
    vrows = [[f"{NAME} front, back unchanged", V("back_unchanged", "non-frontal"), V("back_unchanged", "whole"),
              "–", "–", "–", "–", "0"]]
    for lab, k_ in VARIANTS:
        vv = VAR["variants"][k_]["vs_back_unchanged"]
        vrows.append([f"{NAME} front + {lab} back", V("variants", k_, "regional", "non-frontal"),
                      V("variants", k_, "regional", "whole"), f"{var_gain[k_]:+.2f}", f"{vv['won']}/{vv['n']}",
                      sci(var_holm[k_]) if var_holm[k_] < 0.01 else f(var_holm[k_]),
                      f(vwh(k_, "whole")), V("variants", k_, "clean_back", d=1, p=True)])
    P.para(f"@T:variants@ puts each ASR variant at the back, behind {NAME} at the front, next to the same variant "
           f"applied to the whole head and to {NAME} with the back left unchanged. Every run uses the held-out folds "
           f"and all {n_rec} recordings, with k chosen on each fold's validation recordings (E-ASR: k = 17, the value in "
           "its paper).", first=True)
    tab("variants", "ASR variants at the back of the head (SNR dB, EEG only)",
        ["Configuration", "Back", "Whole (regional)", "Gain dB", "Rec. won", "Holm p", "Whole (variant on all 19)",
         "Back clean chg %"], vrows, [2.6, 0.42, 0.65, 0.42, 0.55, 0.65, 1.0, 0.65], wide=True,
        note=f"All {n_rec} Klados recordings, held out. Back: the twelve non-frontal channels. Regional: {NAME} at the "
             "front and the variant at the back. Gain: whole-head SNR change against the back left unchanged, mean "
             "over recordings; Rec. won: recordings where the variant is higher; Holm p: paired Wilcoxon test, Holm "
             "corrected over the seven variants. Variant on all 19: the variant alone on the whole head (for asrpy the "
             "value of @T:wholehead@). Back clean chg: change to clean back EEG. E-ASR gives slightly different output "
             "from run to run (up to 0.63 dB on one recording, 0.15 dB on average). k is chosen per fold on validation "
             "recordings for every variant except E-ASR, which uses k = 17 from its paper.")
    if not var_gain:
        P.para("Results of the seven variants are not available.")
    elif var_helps:
        P.para(f"{var_lab[var_best]} gives the largest gain at the back, {f(var_gain[var_best])} dB over leaving the back "
               f"unchanged. The other variants change the back by {f(min(var_gain.values()))} to "
               f"{f(sorted(var_gain.values())[-2])} dB. At the front every variant stays far below {NAME}, as plain ASR "
               "does.")
    else:
        vb = VAR["variants"][var_best]["vs_back_unchanged"]
        ew = [k_ for k_ in var_worse]
        P.para(f"No variant reliably improves the back. Against leaving it unchanged ({V('back_unchanged', 'whole')} dB "
               f"over the whole head), the variants give {f(min(VAR['variants'][k_]['regional']['whole'] for k_ in var_gain))} "
               f"to {f(max(VAR['variants'][k_]['regional']['whole'] for k_ in var_gain))} dB. The best, "
               f"{var_lab[var_best]}, adds {f(var_gain[var_best])} dB and is higher on {vb['won']} of {vb['n']} "
               f"recordings, but the test gives p = {f(vb['p'], 2)}, or {f(var_holm[var_best], 2)} after Holm correction "
               f"{c('holm')} over the seven variants. " +
               ("".join(f"{var_lab[k_]} is reliably worse ({f(var_gain[k_])} dB, Holm p = {sci(var_holm[k_])}). "
                        for k_ in ew)) +
               f"Gated versions, which correct only the windows the detector marks, do not pass the correction either: "
               f"the best, gated {var_lab[g_best]}, adds {f(g_gain[g_best])} dB (Holm p = {f(g_holm[g_best], 2)}).",
               first=True)
        P.para(f"The regional design still beats each variant applied to the whole head. With {NAME} at the front, the whole "
               f"head reaches {f(min(VAR['variants'][k_]['regional']['whole'] for k_ in var_gain))} to "
               f"{f(max(VAR['variants'][k_]['regional']['whole'] for k_ in var_gain))} dB whichever variant runs at the "
               f"back; the same variants on all 19 channels reach {f(min(vwh(k_, 'whole') for k_ in var_gain))} to "
               f"{f(max(vwh(k_, 'whole') for k_ in var_gain))} dB.")

    # OSF: front (SuperFrontalGAN, no EOG) beside back (each ASR variant)
    TBF = {"asrpy": "asr_calibfree", "asr_cr": "asr", "rasr": "rasr", "rasr_win": "rasr_windowed",
           "adaptive": "adaptive_asr", "juggler": "juggler_asr", "easr": "easr"}
    ob_ = {k_: r.tb[TBF[k_]]["osf_back"] for k_ in TBF if TBF[k_] in getattr(r, "tb", {})
           and r.tb[TBF[k_]].get("osf_back")}
    if ob_:
        ob0 = next(iter(ob_.values()))
        orow = [["Front: uncorrected", f(O("raw", "corr_H")), f(O("raw", "corr_V")), f(O("raw", "corr_B")), "0"],
                [f"**Front: {NAME}**", f(O("final", "corr_H")), f(O("final", "corr_V")), f(O("final", "corr_B")),
                 f(O("final", "rest_change"))],
                ["Back: uncorrected (high-passed)", f(ob0["raw_H"]), f(ob0["raw_V"]), f(ob0["raw_B"]), "0"]]
        orow += [[f"Back: {var_lab[k_]}", f(v_["corr_H"]), f(v_["corr_V"]), f(v_["corr_B"]), f(v_["rest_change"])]
                 for k_, v_ in ob_.items()]
        P.para(f"@T:osfback@ shows the same split on the seven unseen OSF people: {NAME} at the front and each ASR "
               "variant at the back. The back channels pick up much less eye signal than the front (uncorrected blink "
               f"|r| {f(ob0['raw_B'])} against {f(O('raw', 'corr_B'))}). On the back, asrpy, the clean_rawdata port and "
               f"Adaptive ASR lower the blink |r| to {f(min(v_['corr_B'] for v_ in ob_.values()), 2)}–"
               f"{f(sorted(v_['corr_B'] for v_ in ob_.values())[2], 2)} and change resting back EEG by about "
               f"{pct(ob_['asr_cr']['rest_change'])}; rASR and E-ASR leave most blinks ({f(ob_['rasr']['corr_B'])} and "
               f"{f(ob_['easr']['corr_B'])}). Sideways and vertical leftovers at the back barely move for any variant.")
        tab("osfback", "OSF (7 unseen people): front and back of the head, eye signal left",
            ["Region and method", "H left", "V left", "B left", "Rest chg"], orow,
            [2.4, 0.6, 0.6, 0.6, 0.6], wide=True,
            note=f"H/V/B left: |r| of the output with the EOG on sideways, vertical and blink trials. Front: the seven "
                 f"frontal channels, final {NAME}, no EOG. Back: the twelve other channels. The ASR runs were "
                 f"high-passed at 0.5 Hz first, and their uncorrected row is the high-passed signal; {NAME} was not.")

    # ASR study under the standard protocol (0.5 Hz high-pass first): seven variants, cutoff sweep
    AS = [("asrpy", "asr_calibfree"), ("ASR, clean_rawdata port", "asr"), ("rASR", "rasr"),
          ("rASR, windowed", "rasr_windowed"), ("Adaptive ASR", "adaptive_asr"), ("Juggler ASR", "juggler_asr"),
          ("E-ASR", "easr")]
    TBS = getattr(r, "tb", {})
    if all(m in TBS for _, m in AS):
        def rec_mean(d, key):  # mean over all recordings, as everywhere else in the paper
            return float(np.mean([x for fo in d[key].values() for x in fo["per_recording"]["snr"]]))
        SW = {m: TBS[m]["k_sweep"] for _, m in AS}
        KS = {m: [k for k in SW[m] if float(k) == float(TBS[m]["k"])][0] for _, m in AS}
        ST = {m: {"k": float(TBS[m]["k"]), "front": rec_mean(TBS[m], "klados"), "back": rec_mean(TBS[m], "back"),
                  "ccf": SW[m][KS[m]]["clean_change_front"], "ccb": SW[m][KS[m]]["clean_change_back"],
                  "bf": TBS[m]["osf"]["corr_B"], "bb": TBS[m]["osf_back"]["corr_B"],
                  "rf": TBS[m]["osf"]["rest_change"], "rb": TBS[m]["osf_back"]["rest_change"],
                  "ms": TBS[m]["runtime_ms_per_window"]} for _, m in AS}
        REF = TBS["asr_calibfree"]["reference_rows"]["identity_hp"]
        ref_bb = TBS["asr_calibfree"]["osf_back"]["raw_B"]
        lab_ = dict((m, n) for n, m in AS)
        fb = max(ST, key=lambda m: ST[m]["front"]); fw = min(ST, key=lambda m: ST[m]["front"])
        six = [m for _, m in AS if m != "easr"]
        over = [(m, k) for m in six for k in SW[m] if SW[m][k]["back_snr"] > REF["back_snr"]]
        dwin = max(abs(SW["rasr_windowed"][k][q] - SW["asr"][k][q]) for k in SW["asr"] for q in ("frontal_snr", "back_snr"))
        a5, a30 = SW["asr_calibfree"]["5"], SW["asr_calibfree"]["30"]

        P.h2("ASR Study Under the Standard Protocol")
        P.para(f"The comparison above gives every method the same input as {NAME}. ASR is usually run after a 0.5 Hz "
               "high-pass filter, so the seven variants were also tested under that standard protocol: a "
               "0.5 Hz zero-phase high-pass (fourth-order Butterworth) on every signal and on the clean reference, the "
               "whole recording with all channels as input, 0.5 s windows, and cutoffs k = 5, 10, 15, 20 and 30. E-ASR "
               "was run only at k = 17, the value in its paper, because it is slow. One cutoff per variant is chosen on "
               "the validation data, as the mean of the frontal Klados SNR and one minus the frontal blink correlation "
               "left on the OSF validation people. Klados is scored over the five folds, so every recording is tested "
               "once, and OSF on the seven unseen people. The filter alone gives "
               f"{f(REF['frontal_snr'])} dB at the front and {f(REF['back_snr'])} dB at the back, and leaves the OSF "
               f"blink correlation at {f(REF['osf_B'], 3)}. @T:asrstudy@ gives each variant at its chosen cutoff and "
               "@F:rf_asr_study@ the whole sweep.", first=True)
        tab("asrstudy", "ASR variants under the standard protocol (0.5 Hz high-pass first), EEG only",
            ["Variant", "k", "Front SNR", "Back SNR", "Clean chg front %", "Clean chg back %", "OSF blink |r| front",
             "OSF blink |r| back", "OSF rest chg front %", "ms / window"],
            [["Input after high-pass", "–", f(REF["frontal_snr"]), f(REF["back_snr"]), "0", "0", f(REF["osf_B"], 3),
              f(ref_bb, 3), "0", "–"]] +
            [[n, f"{ST[m]['k']:.0f}", f(ST[m]["front"]), f(ST[m]["back"]), f(ST[m]["ccf"], 1, True),
              f(ST[m]["ccb"], 1, True), f(ST[m]["bf"], 3), f(ST[m]["bb"], 3), f(ST[m]["rf"], 1, True),
              f"{ST[m]['ms']:,.0f}"] for n, m in AS],
            [1.5, 0.3, 0.5, 0.5, 0.62, 0.62, 0.65, 0.65, 0.72, 0.6], wide=True,
            note=f"All {n_rec} Klados recordings over five folds; OSF: the seven unseen people. Every signal and the "
                 "clean reference are high-passed at 0.5 Hz before scoring. k: cutoff chosen on validation data "
                 "(E-ASR: fixed at 17, its paper's value). Clean chg: change to clean EEG. OSF rest chg: change to "
                 "resting EEG at the front. ms / window: run time per 5.1 s window on a CPU.")
        P.para(f"At the front the best variant is {lab_[fb]}, at {f(ST[fb]['front'])} dB, and the weakest is "
               f"{lab_[fw]}, at {f(ST[fw]['front'])} dB, against {f(REF['frontal_snr'])} dB for the filtered input. "
               f"Under the same filter {NAME} reaches {V('hp_order', 'before', 'frontal')} dB when the filter comes "
               f"first and {V('hp_order', 'after', 'frontal')} dB when it comes last (Section VII). Every ASR variant "
               "faces the same trade-off, set by the cutoff. A low cutoff removes more of the blinks but changes more "
               f"clean EEG: asrpy at k = 5 leaves an OSF blink correlation of {f(a5['osf_B'], 3)} and changes clean "
               f"frontal EEG by {pct(a5['clean_change_front'])}, while at k = 30 it leaves {f(a30['osf_B'], 3)} and "
               f"changes clean EEG by {pct(a30['clean_change_front'])}. No cutoff gives both low leftover and low "
               "change, because eye movements are frequent and large at the front, and ASR is built for rare bursts.")
        P.para("At the back the result matches the held-out comparison. At its chosen cutoff every variant lowers the "
               f"back SNR below the filtered input, to between {f(min(ST[m]['back'] for m in ST))} and "
               f"{f(max(ST[m]['back'] for m in ST))} dB against {f(REF['back_snr'])} dB. " +
               (("Only " + " and ".join(f"{lab_[m]} at k = {float(k):.0f} ({f(SW[m][k]['back_snr'])} dB)" for m, k in over) +
                 " rise above the filtered input, at cutoffs where they correct little at the front (OSF blink "
                 "correlation " + " and ".join(f(SW[m][k]['osf_B'], 3) for m, k in over) + "). ") if over else
                "No cutoff of any variant rises above the filtered input. ") +
               f"rASR leaves most blinks in place at its chosen cutoff ({f(ST['rasr']['bf'], 3)}). The windowed rASR "
               f"stays within {f(dwin)} dB of the clean_rawdata port at every cutoff, which shows that averaging only "
               "the calibration covariances in the Riemannian way changes little.")
        P.para(f"Six of the variants need {f(min(ST[m]['ms'] for m in six), 0)} to {f(max(ST[m]['ms'] for m in six), 0)} "
               "ms for a 5.1 s window, well under the window length, so they can run in real time. E-ASR needs "
               f"{f(ST['easr']['ms'] / 1000, 1)} s, because it builds a delay-embedded matrix for every channel; it "
               f"changes resting EEG least ({f(ST['easr']['rf'], 1, True)} %) but leaves an OSF blink correlation of "
               f"{f(ST['easr']['bf'], 3)}.")
        fig("rf_asr_study", "Cutoff sweep of the seven ASR variants under the standard protocol (0.5 Hz high-pass "
            "first). Each point is the mean over the five Klados folds; rings mark the cutoff chosen on validation "
            "data; the dotted line is the filtered input. (a) Frontal SNR. (b) Back SNR. (c) Blink correlation left at "
            "the front on the unseen OSF people. (d) Change to clean frontal EEG.", width=7.0, wide=True)

    P.h2("Analysis of the Learned Gates")
    P.para(f"@F:rf_gates@ shows the average gate of each component on OSF test windows without EOG. The slowest "
           f"component is removed at {f(g['rest'][0])} on resting windows, {f(g['V'][0])} on vertical, "
           f"{f(g['H'][0])} on sideways and {f(g['B'][0])} on blink windows. The second component opens only for "
           f"blinks ({f(g['B'][1])}), whose sharp edges reach above 4 Hz. The faster components stay closed, so the "
           "brain rhythms above about 8 Hz are left alone.", first=True)
    fig("rf_gates", "Average gate per component on OSF test windows (no EOG). 0 keeps the component, 1 removes it.",
        width=2.9)

    P.h2("Sources of Performance Differences")
    P.para(f"The results above show that {NAME} scores higher on recordings and people it never saw. This section "
           "explains the differences, one competing method at a time.",
           first=True)
    P.para(f"ICA + ICLabel. ICA runs on all 19 channels, and the eye components it rejects are projected back by "
           f"least squares and subtracted. On Klados it reaches {f(bl_snr['ica_iclabel'])} dB and changes clean EEG by "
           f"{pct(bl_ci['ica_iclabel'])}; {NAME} is {f(gain('ica_iclabel'))} dB higher and wins on "
           f"{won('ica_iclabel')} of {n_rec} recordings (p = {sci(pw['ica_iclabel'])}). On OSF ICLabel marks few "
           f"components as eye, so ICA leaves the blink signal almost untouched ({f(O('ica_iclabel', 'corr_B'))} "
           f"against {f(O('raw', 'corr_B'))} uncorrected).")
    P.para(f"ARMBR and k-means + SSA. Both find blink segments and remove a blink waveform. They clear blinks well on "
           f"OSF ({f(O('armbr', 'corr_B'))} and {f(O('kmeans_ssa', 'corr_B'))} left), but on Klados they change clean "
           f"EEG by {pct(bl_ci['armbr'])} and {pct(bl_ci['kmeans_ssa'])}, and their band error is "
           f"{f(KB('armbr', 'band_mean'))} and {f(KB('kmeans_ssa', 'band_mean'))} dB against "
           f"{f(K('cv', 'band_mean'))} dB for {NAME}. {NAME} is {f(gain('armbr'))} and {f(gain('kmeans_ssa'))} dB "
           f"higher, on {won('armbr')} and {won('kmeans_ssa')} of the {n_rec} recordings.")
    P.para(f"EEGOAR-Net and IC-U-Net. We ran both with their published weights. Neither saw Klados in training and "
           f"both had to be fitted to our montage, so they reach {f(bl_snr['eegoarnet'])} and {f(bl_snr['icunet'])} dB, "
           f"{f(gain('eegoarnet'))} and {f(gain('icunet'))} dB below {NAME}. EEGOAR-Net has no Fp1 or Fp2 input, and "
           "IC-U-Net needs 11 interpolated inputs. Retrained on the same folds, either could score higher; we did not "
           "test that.")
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

    # ================================================================== VII. Ablation
    P.h1("Ablation Studies")
    P.para(f"The main results use one setting: {NAME} with the EEG only, every window corrected, and ASR at the back "
           "with the cutoff chosen on validation. Here we change one part at a time.", first=True)
    P.h2("Per-Fold Results")
    FW = r.wh["fold_whole"]
    frows = [[str(i), str(dw[i]), f(kpf[i], 0), f(CVS["none"]["snr_per_fold"][i]),
              f(FW["SF-GAN [none] + ASR k=val back"][i]), f(bdiff[i])] for i in range(len(dw))]
    tab("folds", "Held-out score of each fold, EEG only",
        ["Fold", "Test windows", "ASR k", "Front SNR dB", "Whole SNR dB", "Back ASR effect dB"], frows,
        [0.45, 0.6, 0.45, 0.65, 0.65, 0.75],
        note="Back ASR effect: whole-head SNR with ASR at the back minus with the back unchanged.")
    P.para(f"@T:folds@ gives each fold separately. At the front the scores range from "
           f"{f(min(CVS['none']['snr_per_fold']))} to {f(max(CVS['none']['snr_per_fold']))} dB, so no single fold "
           f"carries the average. The final model trained on all recordings scores {f(fin_is['none'])} dB on the fold-0 "
           f"recordings (†), against {f(CVS['none']['snr_per_fold'][0])} dB for the fold-0 model that never saw them. "
           f"ASR at the back helps in some folds and hurts in others, from {f(min(bdiff))} to +{f(max(bdiff))} dB.",
           first=True)

    P.h2("Effect of Detector Gating")
    P.para(f"In gated mode the detector looks at each window first and returns windows it marks as clean unchanged. "
           f"Without EOG, gating lowers the change to clean EEG from {f(ci_f, 1, True)} to {f(ci_g, 1, True)} % and "
           f"resting-EEG change from {pct(O('final', 'rest_change'))} to {pct(O('final', 'rest_change', tag='gated'))}, "
           f"but the SNR falls from {f(fin['none'])} to {f(K('cv', tag='gated'))} dB. The cost is that missed eye events "
           f"stay in the signal: the detector catches {pct(det['osf_test']['fire_rate']['H'])} of sideways and "
           f"{pct(det['osf_test']['fire_rate']['B'])} of blink trials, but only {pct(det['osf_test']['fire_rate']['V'])} "
           "of vertical ones (@F:rf_gating@).", first=True)
    fig("rf_gating", "Removal against change to resting EEG on OSF. Filled: always on; open: gated.", width=3.45)
    P.para(f"@F:rf_detector@ shows how often the detector switches the correction on. On held-out Klados recordings "
           f"the fold detectors fire on {pct(cvdet['fire_contaminated'])} of contaminated windows and on "
           f"{pct(cvdet['fire_clean'])} of clean ones (AUROC {f(cvdet['auroc'], 3)}). On the OSF test people the final "
           f"detector fires on {pct(det['osf_test']['fire_rate']['rest'])} of resting windows. The clean windows it "
           "flags by mistake are why gated mode still changes clean EEG a little on unseen recordings. Gating suits long "
           "recordings where clean EEG should change as little as possible; always-on mode removes more eye signal.")
    fig("rf_detector", "Share of windows the detector corrects, per condition. Klados: fold detectors on recordings "
        "they never saw; OSF: final detector, unseen people.", width=3.45)

    P.h2("EOG Input Modes")
    P.para("The generator can also take an eye reference. EOGNet estimates the EOG from the frontal EEG, so this "
           "option still needs only the EEG. A recorded EOG gives an upper bound: it shows how far the method could go "
           "with a perfect eye reference, but it is not available at run time in the setting we target, and Klados was "
           "built from these very EOG signals.", first=True)
    rows = []
    for md in MODES:
        for tag in ("always", "gated"):
            rows.append([f"{ML[md]}, {tag}", f(K("cv", md=md, tag=tag)),
                         f(r.clean_input("cv", md, tag)[0], 1, True), f(O("final", "corr_H", md, tag)),
                         f(O("final", "corr_V", md, tag)), f(O("final", "corr_B", md, tag)),
                         f(O("final", "rest_change", md, tag))])
    tab("modes", f"{NAME} with each EOG input, always on and gated",
        ["EOG input", "SNR dB", "Clean %", "H", "V", "B", "Rest"], rows,
        [1.25, 0.5, 0.45, 0.28, 0.28, 0.28, 0.28],
        note="SNR and clean change: Klados, held out. H, V, B: eye signal left on OSF (final model); Rest: change to "
             "resting EEG. Always: every window is corrected; gated: only windows the detector marks. The recorded EOG "
             "is an upper bound, not available at run time.")
    P.para(f"@T:modes@ and @F:rf_modes@ compare the three inputs. The estimated EOG adds "
           f"{f(fin['est'] - fin['none'])} dB on Klados ({f(fin['est'])} against {f(fin['none'])} dB). On the unseen OSF "
           f"people it leaves about the same eye signal as no EOG (blink |r| {f(O('final', 'corr_B', 'est'))} against "
           f"{f(O('final', 'corr_B'))}), so EOGNet helps most on data like its training set. The recorded EOG reaches "
           f"{f(fin['real'])} dB, because the EOG path starts from the exact regression fit and the generator then "
           f"corrects it; EOG regression on its own reaches {f(K('eog_reg', **F0))} dB and changes resting EEG by "
           f"{pct(O('eog_reg', 'rest_change'))}, because it also subtracts the brain activity that the EOG channels pick "
           f"up. Over the whole head the regional design reaches {f(wh_e['whole']['snr'])} dB with the estimated EOG and "
           f"{f(wh_r['whole']['snr'])} dB with the recorded one, against {f(wh_n['whole']['snr'])} dB with the EEG only.")
    fig("rf_modes", f"EOG input modes of {NAME}: recorded EOG (upper bound), EOG estimated by EOGNet, and no EOG. "
        "Solid bars: always on; hatched bars: gated by the detector. (a) Held-out Klados SNR (dB). (b) Change to clean "
        "EEG (%). (c)–(e) Residual correlation |r| on OSF with the HEOG, the VEOG and the blink signal. (f) Change to "
        "resting EEG on OSF (%).", width=7.0, wide=True)

    P.h2("Sensitivity to the ASR Cutoff")
    gaps = [W[f"SF-GAN [none] + ASR k={k} back"]["whole"]["snr"] - W[f"ASR k={k} whole head (all 19 ch)"]["whole"]["snr"]
            for k in (10, 15, 20, 30)]
    P.para(f"@F:rf_asr_k@ varies the asrpy cutoff from k = 10 to 30. Whole-head ASR stays between "
           f"{f(min(wh_asr_all))} and {f(max(wh_asr_all))} dB, and the regional design stays {f(min(gaps), 1)} to "
           f"{f(max(gaps), 1)} dB above it at every cutoff. A lower cutoff makes ASR change clean EEG more: at k = 10 it "
           f"changes the frontal channels by {pct(wh_ci['ASR k=10 front'])} and the back by {pct(wh_ci['ASR k=10 back'])}.",
           first=True)
    fig("rf_asr_k", "Effect of the ASR cutoff k on all 53 recordings. (a) Whole-head SNR. (b) Change to clean EEG.",
        width=3.45)

    P.h2("High-Pass Filter Order")
    HP = HS["frontal_pairs"]["juggler_asr"]
    hpa, hpb = HP["SF-GAN [none], then high-pass"], HP["high-pass, then SF-GAN [none]"]
    P.para(f"The ASR variants were run on data high-passed at 0.5 Hz, while {NAME} was trained and tested on unfiltered "
           f"data. We therefore apply the same filter before or after {NAME} and score against clean EEG filtered the "
           "same way. The back channels are filtered and otherwise left unchanged in both orders. The filter alone "
           f"gives {V('hp_order', 'filter_only', 'frontal')} dB at the front. Filtering first and then running {NAME} "
           f"gives {V('hp_order', 'before', 'frontal')} dB; running {NAME} first and then filtering gives "
           f"{V('hp_order', 'after', 'frontal')} dB. Over the whole head the three give "
           f"{V('hp_order', 'filter_only', 'whole')}, {V('hp_order', 'before', 'whole')} and "
           f"{V('hp_order', 'after', 'whole')} dB.", first=True)
    P.para(f"The best ASR variant on the same filtered data, Juggler ASR, reaches "
           f"{f(HS['frontal_high_passed']['juggler_asr'])} dB at the front. {NAME} followed by the filter beats it by "
           f"{f(hpa['gain_db'])} dB ({hpa['won']} of {hpa['n']} recordings, p = {sci(hpa['p'])}); filtering first beats "
           f"it by {f(hpb['gain_db'])} dB ({hpb['won']} of {hpb['n']}, p = {sci(hpb['p'])}). {NAME} was not retrained "
           "on filtered data, which is likely why filtering first costs it some accuracy.")

    # ================================================================== VIII. Discussion
    P.h1("Discussion")
    P.para("Removing eye signal and keeping brain signal pull in opposite directions. A method that returns its input "
           "unchanged keeps all the EEG and removes nothing; a method that deletes the slow components removes the eye "
           f"signal and much of the EEG with it. The decomposition methods sit at that second extreme. {NAME} learns, "
           "from real eye movements and from clean EEG, when and how much to remove, which is why it scores well on "
           f"both. It uses the EOG only while training; at run time it sees nothing but the EEG. Both tests are held "
           f"out: every Klados recording is scored by a model that never saw it, and the OSF people were never seen by "
           f"any model.", first=True)
    P.para(f"The five-fold test settles how much of the advantage survives on unseen data. Against the CNN-LSTM, the "
           f"only other method trained on the same folds, the gain is {f(gain('cnn'))} dB; against the {NUM[nb]} "
           f"published methods it is {f(min(gain(m) for _, m in BL))} to {f(max(gain(m) for _, m in BL))} dB, and "
           f"{NAME} is ahead on at least {won_min} of the {n_rec} recordings against each ({p_all}). The in-sample score is much higher: the final model reaches "
           f"{f(fin_is['none'])} dB on the fold-0 recordings it was trained on, against {f(CVS['none']['snr_per_fold'][0])} "
           "dB for the held-out fold-0 model. The two models also differ in training length, so this gap cannot be put "
           "down to seen data alone. The change to clean EEG grows "
           f"on unseen data as well, to {f(ci_f, 1, True)} % on average and up to {pct(CVS['none']['clean_change_max'])} "
           f"on the worst window. This is still far below the {pct(min(bl_ci.values()))} to {pct(max(bl_ci.values()))} "
           "of the published methods, but it is not zero. The detector can bring the average down further at "
           "some cost in eye removal (Section VII).")
    P.para("Several results limit what the regional design can claim. First, the back stage is the weak part of "
           "the design. Plain ASR at the back adds nothing on average, " +
           ("and none of the seven ASR variants improves it once the test is corrected for multiple comparisons "
            f"(best: {var_lab[var_best]}, +{f(var_gain[var_best])} dB, Holm p = {f(var_holm[var_best], 2)}), so the "
            "whole-head gain over ASR on all channels comes from the frontal network. "
            if not var_helps else
            f"and the best variant, {var_lab[var_best]}, adds {f(var_gain[var_best])} dB. ") +
           "We keep ASR there because it needs no training and no eye-signal estimate, calibrates on the recording "
           "itself and is the standard method. A better back stage, possibly built on methods other than ASR, is left to future work. "
           "A dataset with real muscle or movement bursts at the back is also needed to show what back-of-head ASR "
           f"adds. Second, the fold models were trained for {cv_ep} epochs and the final model for {epochs}. Held-out "
           f"performance after {epochs} epochs was not measured and could be higher or lower. Third, the method "
           "targets eye artifacts only; muscle and movement artifacts at the front are left to other methods.")

    # ================================================================== IX. Conclusion
    P.h1("Conclusion")
    P.para(f"We clean eye artifacts region by region and with the EEG only at run time: {NAME} at the front and ASR at "
           f"the back. On all {n_rec} Klados recordings, each cleaned by a model that never saw it, {NAME} reaches "
           f"{f(fin['none'])} dB and changes clean EEG by {f(ci_f, 1, True)} %. A CNN-LSTM trained on the same data "
           f"reaches {f(KB('cnn'))} dB, and {NUM[nb]} published methods reach at most {f(bl_snr[best_bl])} dB and "
           f"change clean EEG by {pct(min(bl_ci.values()))} to {pct(max(bl_ci.values()))}; {NAME} is ahead of each on "
           f"at least {won_min} of the {n_rec} recordings. On unseen real EEG it lowers the blink correlation from {f(O('raw', 'corr_B'))} to "
           f"{f(O('final', 'corr_B'))}. Over the whole head the regional design reaches {f(wh_n['whole']['snr'])} dB, "
           f"against {f(wh_asr['whole']['snr'])} dB for whole-head ASR, " +
           ("a gain that comes from the frontal channels; on these recordings none of the seven ASR variants we "
            "tested reliably adds to it at the back, and a better back stage is left to future work." if not var_helps else
            f"and {var_lab[var_best]} at the back adds {f(var_gain[var_best])} dB."), first=True)
    P.h1("Code and Data Availability")
    P.para("Code, result files and figure sources are at github.com/saltypal/Lateral-eye-Artifact-removal. Klados and "
           f"OSF are public datasets {c('klados', 'kobler')}. Every number in this paper is read from the saved result "
           "files by docs/ieee_report/build_final_report.py.", first=True)

    P.references([REFS[k] for k in ORDER])
    cp = P.doc.core_properties                      # document properties shown by Word (File > Info)
    cp.title = "Regional Approach for EOG Artifact Removal"
    cp.author = "Satya Srinivas Paladugu; K. V. Jahnvi Shashi; Sunita R; Manju Khanna"
    cp.last_modified_by = "Satya Srinivas Paladugu"
    cp.subject = "EEG eye artifact removal: SuperFrontalGAN on frontal channels and ASR on the rest of the head"
    cp.keywords = ("EEG; eye artifact removal; EEG-only correction; variational mode decomposition; "
                   "generative adversarial network; artifact subspace reconstruction")
    cp.comments = ""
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
                  ("Stage 2 +50", REPO / "results/kaggle_v3final_r1/runs/final/gan3.json"),
                  ("Stage 3 +50", REPO / "results/kaggle_v3final_r2/runs/final/gan3.json")] + \
                 [tuple(s.split("=", 1)) for s in a.stage]
    wh = a.wholehead or (str(REPO / "results/wholehead/wholehead.json")
                         if (REPO / "results/wholehead/wholehead.json").exists() else None)
    r = Results(a.final, wholehead=wh, stages=stages)
    build(r, a.out, any("r3b" in n for n, _ in r.stages), a.style)


if __name__ == "__main__":
    main()
