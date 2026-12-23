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
from ieee_latex import Latex, raw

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
    "dimigen": "O. Dimigen, “Optimizing the ICA-based removal of ocular EEG artifacts from free viewing experiments,” *NeuroImage*, vol. 207, art. 116117, 2020.",
    "bisht": "A. Bisht, P. Singh, P. Kaur, and G. Dalal, “Identification of ocular artifact in EEG signals using VMD and Hurst exponent,” *J. Basic Clin. Physiol. Pharmacol.*, vol. 35, no. 6, pp. 353–359, 2024.",
    "xiong": "X. Xiong *et al.*, “Research on ocular artifacts removal from single-channel electroencephalogram signals in obstructive sleep apnea patients based on support vector machine, improved variational mode decomposition, and second-order blind identification,” *Sensors*, vol. 24, no. 5, art. 1642, 2024.",
    "gvica": "H. He, Q. Liu, C. Xu, Y. Lu, Y. Huai, and Y. Li, “GVICA: a multi-channel EEG hierarchical noise reduction framework based on GWO dynamically optimized VMD-ICA fusion,” *IEEE Trans. Biomed. Eng.*, early access, Mar. 26, 2026, doi: 10.1109/TBME.2026.3677897.",
    "shaikh": "U. Q. Shaikh, A. M. Kalra, A. Lowe, and I. K. Niazi, “Single-channel EEG denoising with variational mode decomposition and a noise-aware gate,” *Med. Biol. Eng. Comput.*, early access, Nov. 30, 2026, doi: 10.1007/s11517-026-03717-7.",
    "oracle": "U. Q. Shaikh, A. M. Kalra, A. Lowe, and I. K. Niazi, “Oracle upper bounds on clean-EEG recoverability from single-channel decompositions under EOG/EMG contamination,” *Sensors*, vol. 26, no. 9, art. 2581, 2026.",
    "arwgan": "Y. Dong *et al.*, “An approach for EEG denoising based on Wasserstein generative adversarial network,” *IEEE Trans. Neural Syst. Rehabil. Eng.*, vol. 31, pp. 3524–3534, 2023.",
    "aneeg": "B. Kalita, N. Deb, and D. Das, “AnEEG: leveraging deep learning for effective artifact removal in EEG data,” *Sci. Rep.*, vol. 14, no. 1, art. 24234, 2024.",
    "dhct": "Y. Cai, Z. Meng, and D. Huang, “DHCT-GAN: improving EEG signal quality with a dual-branch hybrid CNN-Transformer network,” *Sensors*, vol. 25, no. 1, art. 231, 2025.",
    "nestedgan": "T. Yang, N. Hu, S. Cai, and D. Xu, “End-to-end EEG artifact removal method via nested generative adversarial network,” *Biomed. Phys. Eng. Express*, vol. 11, no. 6, 2025, doi: 10.1088/2057-1976/ae1a8c.",
    "gatedwgan": "S. Xie, X. Liu, X. Wang, X. Xie, and H. Tang, “EOG artifact removal from EEG using a gated WGAN with multi-scale and multi-domain feature extraction,” *Brain Sci.*, vol. 16, no. 10, art. 1124, 2026.",
    "snoar": "R. Juyal, H. Muthusamy, and N. Kumar, “SNOAR: a new regression approach for the removal of ocular artifact from multi-channel electroencephalogram signals,” *Med. Biol. Eng. Comput.*, vol. 60, no. 12, pp. 3567–3583, 2022.",
    "lupi": "V. Vapnik and A. Vashist, “A new learning paradigm: learning using privileged information,” *Neural Netw.*, vol. 22, no. 5–6, pp. 544–557, 2009.",
    "moddrop": "N. Neverova, C. Wolf, G. Taylor, and F. Nebout, “ModDrop: adaptive multi-modal gesture recognition,” *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 38, no. 8, pp. 1692–1706, 2016.",
    "hifigan": "J. Kong, J. Kim, and J. Bae, “HiFi-GAN: generative adversarial networks for efficient and high fidelity speech synthesis,” in *Proc. NeurIPS*, 2020.",
}
ORDER = []
LATEX = False


def c(*keys):
    for k in keys:
        if k not in ORDER:
            ORDER.append(k)
    return raw(r"\cite{" + ",".join(keys) + "}") if LATEX else ", ".join(f"[{ORDER.index(k) + 1}]" for k in keys)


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
    global LATEX
    LATEX = style == "latex"; ORDER.clear()
    if LATEX:
        P = Latex(HERE / "template" / "ieee_access_latex_20260513", "Regional Approach for EOG Artifact Removal")
        Latex.resolve = staticmethod(lambda t: re.sub(r"@T:(\w+)@", lambda m: raw(rf"Table~\ref{{tab:{m[1]}}}"),
                                                      re.sub(r"@F:(\w+)@", lambda m: raw(rf"Fig.~\ref{{fig:{m[1]}}}"), t)))
    else:
        P = Paper(TEMPLATE) if style == 'access' else Classic()

    def fig(name, cap, **kw):
        assert FIG_ORDER[P.fig] == name, (P.fig, name)
        P.figure(FIG / f"{name}.png", cap, **kw)
        if LATEX:
            return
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
        P.next_label = key
        P.table(*a, **kw)
        if LATEX:
            return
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
    cv_rec = {m: r.kl_rec(m) for m in ["cv"] + [m_ for _, m_ in BL]}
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
    won_txt = (" and ".join(f"{won(b)} ({bl_name[b]})" for b in won_part))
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
    NAME = "SuperFrontal-GAN"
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
    from make_figures_final import ablation_runs
    AB = ablation_runs(); ABG = {k_: float(v_["snr"].mean()) for k_, v_ in AB.items()}; ABO = AB
    ABW = int((AB["gan2"]["snr"] > AB["cnnlstm2"]["snr"]).sum())
    from scipy.stats import wilcoxon as _wx
    ABP = float(_wx(AB["gan2"]["snr"], AB["cnnlstm2"]["snr"]).pvalue)
    AB2000 = float(np.mean([v_ for f_ in range(5) for v_ in json.loads((EXP / f"kaggle/b/runs/fold{f_}/gan2_k3a2000.json").read_text())
                            ["modes"]["none"]["klados_always"]["per_recording"]["snr"]]))
    VCLEAN = lambda k_: V("variants", k_, "clean_back", d=1, p=True)  # noqa: E731
    ICA = r.tb["ica_iclabel"]
    ica_rec = lambda blk: np.array([v for fo in blk.values() for v in fo["per_recording"]["snr"]])  # noqa: E731
    ica_f, ica_b = ica_rec(ICA["klados"]), ica_rec(ICA["back"])
    ASRB = float(ica_rec(r.tb["asr_calibfree"]["back"]).mean())            # asrpy, k = 10, high-passed: non-frontal SNR
    ICAW = float(np.mean((7 * ica_f + 12 * ica_b) / 19))                  # whole head = mean over the 19 channels
    LAST_DL = "eegoarnet"                                                 # most recent published deep model we ran (2025)
    abstract = (
        "Eye movements and blinks are the largest artifacts in frontal electroencephalography (EEG). Most correction "
        "methods either need a separate eye channel or remove brain activity together with the artifact. This paper "
        "presents a region-specific method that needs only the EEG at run time. The seven frontal channels are cleaned by "
        f"{NAME}: variational mode decomposition splits each channel into three components, and a generator trained "
        "against five discriminators decides, sample by sample, how much of each component to remove. The other twelve "
        "channels, where eye activity is weaker, are handled by artifact subspace reconstruction. In five-fold "
        f"cross-validation on {n_rec} semi-simulated recordings, {NAME} reaches a signal-to-noise ratio of "
        f"{f(fin['none'])} dB. This is {f(gain(LAST_DL))} dB above the most recent published deep model we tested, run "
        f"with its released weights, and {f(gain(best_bl))} dB above the best of {NUM[nb]} existing methods. It changes "
        f"clean EEG by {f(ci_f, 1, True)} %, against {pct(min(bl_ci.values()))} to {pct(max(bl_ci.values()))} for those "
        f"methods. In real recordings from seven unseen people, a final model lowers the residual correlation with the eye channel from "
        f"{f(O('raw', 'corr_H'))} to {f(O('final', 'corr_H'))} for horizontal movements, from {f(O('raw', 'corr_V'))} to {f(O('final', 'corr_V'))} for "
        f"vertical movements, and from {f(O('raw', 'corr_B'))} to {f(O('final', 'corr_B'))} for blinks.")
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

    P.h1("Introduction")
    RS = json.loads((HERE / "osf_region_stats.json").read_text()); rs = lambda c_, g_, m_: RS["region"][f"{c_}|{g_}|{m_}"][0]  # noqa: E731
    P.para("Electroencephalography (EEG) records ocular potentials together with brain activity. A standing "
           "potential between the cornea and the retina makes each eyeball an electric dipole. A gaze shift rotates the "
           f"dipole and a blink slides the eyelid across it, and both change the potential over the forehead "
           f"{c('croft', 'plochl')}. In the {RS['n_participants']} people of the OSF dataset, blinks "
           f"raise the standard deviation of the frontal channels from {f(rs('rest', 'frontal', 'sd'), 0)} to "
           f"{f(rs('blink', 'frontal', 'sd'), 0)} µV. The artifact also shares its frequency range with the δ and θ "
           f"rhythms, so filtering cannot separate the two {c('uriguen', 'jiang')}.", first=True)
    P.para("Regression needs an electrooculogram (EOG), which many headsets "
           f"do not record, and the EOG contains brain activity that is then subtracted as well {c('gratton', 'schlogl')}. "
           "Independent component analysis (ICA) needs many channels and a new fit for each recording "
           f"{c('jung', 'eeglab')}. Single-channel decomposition methods run on one electrode, but they usually delete a "
           f"component as a whole, and the slow component holds slow brain waves as well as the artifact "
           f"{c('svmdfcm', 'vmegmetv')}. Deep networks learn the correction from data, yet a network that maps noisy EEG "
           "directly to clean EEG can alter any part of the signal. All of these are commonly applied to every channel in "
           "the same way, although the artifact weakens steadily from the forehead to the back of the head.")
    P.para("In this paper the head is divided into two regions, and each gets a method that suits its "
           f"artifact. At the front, {NAME} splits every channel into three components with variational mode decomposition "
           f"(VMD) {c('vmd')} and learns when, and how much of, each component to remove. The network can only remove "
           "shares of components, apart from a correction bounded to 10 % of the channel, so what it did can be read from "
           f"its gates. It is trained as a generative adversarial network (GAN) {c('gan')}, which lets real recordings "
           "without a clean reference take part in training. At the back, artifact subspace reconstruction (ASR) "
           f"{c('mullen', 'chang')} reconstructs segments that depart from the recording's own clean baseline. The EOG is used "
           "in training and is not needed afterward.")
    P.para("The main contributions of this paper are as follows:")
    P.bullets([
        f"{NAME}, a frontal eye-artifact remover that runs on the EEG alone. It joins VMD with gates that a generator "
        "sets at every sample, and it is trained against five discriminators, one of which judges the removed signal "
        "itself.",
        "A region-specific design for the whole head, motivated by measurements of how eye activity spreads from front to "
        f"back in {RS['n_participants']} people and scored over all 19 channels, with seven ASR variants compared at the back.",
        "A data-driven rule, autoVMD, that chooses the number of components and the bandwidth penalty from the share of "
        "eye energy they capture and the share of calm EEG they would sacrifice.",
        f"A held-out evaluation on {n_rec} semi-simulated recordings and on real recordings from seven unseen people. It "
        "measures removal and damage together, and ablations examine the discriminators, the use of the EOG in "
        "training, the EOG input and the detector.",
    ])
    P.para(f"Section II reviews related work and Section III derives the design. Section IV presents the proposed "
           "methodology and Section V the experimental setup. Sections VI and VII report results and ablations. Section "
           "VIII discusses limits, and Section IX concludes.")

    # ================================================================== II. Related work
    P.h1("Related Work")
    P.h2("ICA and ASR")
    P.para(f"ICA unmixes a multichannel recording into statistically independent sources {c('jung', 'eeglab')}. Ocular "
           f"sources are then rejected by inspection, by rules such as those of ADJUST {c('mognon')}, or by a classifier "
           f"such as ICLabel {c('iclabel')}; pipelines such as FASTER {c('faster')} and PREP {c('prep')} automate the "
           "surrounding steps. Rejecting a source removes its neural content too, and wavelet-enhanced ICA was "
           f"proposed to recover part of it {c('castellanos')}. The result also depends on how ICA is fitted. Dimigen "
           "found that Infomax ICA with commonly used settings left ocular residue and distorted activity in intervals "
           "without eye movements, whereas training it on suitably filtered and reweighted data largely solved both "
           f"problems in free-viewing recordings {c('dimigen')}. ICA is therefore strong when there are many channels, enough data and an expert to "
           "tune it.", first=True)
    P.para(f"ASR takes a different route {c('mullen')}. It learns the covariance of clean calibration data, finds "
           "directions whose variance in a short window exceeds a cutoff k, and reconstructs them from the remaining "
           f"directions. Chang et al. studied the cutoff and recommended values between 20 and 30 {c('chang')}. Later "
           f"variants change the covariance geometry {c('blum')}, let the reference drift with the recording "
           f"{c('tsai')}, select calibration samples individually {c('juggler')}, or embed a single channel in time "
           f"{c('easr')}. The method was designed for transient, high-variance events. Eye movements recur throughout a "
           "recording and can enter the calibration data themselves.")
    P.h2("VMD and Other Decomposition Methods")
    P.para(f"Decomposition methods work on one channel at a time. Empirical mode decomposition {c('huang')} and its "
           f"ensemble form {c('wu')} adapt to the signal, but the content of each mode is not controlled. VMD instead "
           "poses the decomposition as an optimization problem with a set number of band-limited modes "
           f"{c('vmd')}. For ocular artifacts it has been combined with higher-order statistics that locate the "
           f"artifact {c('bisht')}, with a genetic search for its parameters followed by blind source separation "
           f"{c('xiong')}, and with ICA in a multichannel framework {c('gvica')}. Successive VMD with fuzzy clustering "
           f"{c('svmdfcm')} and variational mode extraction {c('vmegmetv')} target the eye component directly. These "
           "methods decide with thresholds or clusters.", first=True)
    P.para("The study closest to ours in this group is by Shaikh et al., who learn weights for the VMD modes of a single "
           "channel and add a gate that sets the strength of the correction from an estimate of the contamination "
           f"{c('shaikh')}. Their gate reduced distortion of clean input, which supports the same aim here. The same "
           "group also compared how well an ideal weighting of components could recover clean EEG. Singular spectrum "
           "analysis gave the lowest error in most conditions, and VMD improved as the number of modes grew "
           f"{c('oracle')}. These are upper bounds for ideal fixed weights on short synthetic segments. We use few modes, because more "
           "modes split the eye activity among them (Section IV), and let the weights change at every sample.")
    P.h2("Deep Learning Methods")
    P.para("Deep models learn the correction from pairs of contaminated and clean EEG. Examples are a one-dimensional "
           f"residual network {c('rescnn')}, DeepSeparator, which separates signal and artifact in an embedding space "
           f"{c('deepsep')}, and the networks of the EEGdenoiseNet benchmark {c('denoisenet')}. IC-U-Net trains a U-Net "
           f"on mixtures of independent components {c('icunet')}, ART uses a transformer for multichannel EEG {c('art')}, "
           f"and EEGOAR-Net reduces ocular artifacts without calibration or a fixed montage {c('eegoar')}. The last is the "
           "most recent deep model in our comparison.", first=True)
    P.para(f"GANs add a discriminator that judges whether the output looks like clean EEG. EEGANet applied this to ocular "
           f"artifacts {c('eegannet')}, and AR-WGAN {c('arwgan')}, AnEEG {c('aneeg')} and DHCT-GAN {c('dhct')} followed "
           "with different generators. Recent work moves in two directions that matter here. Yang et al. use several "
           "discriminators, two in the time-frequency domain and two at different time resolutions "
           f"{c('nestedgan')}. Xie et al. use a gate that sends a signal to the generator only when it is judged "
           f"contaminated, so that clean EEG is not processed unnecessarily {c('gatedwgan')}.")
    P.h2("Position of This Work")
    P.para(f"Decomposition methods are transparent but act on whole modes, whereas deep networks are "
           f"unconstrained. {NAME} keeps the VMD modes as the only main route by which signal can be removed and gives the "
           "decision to a network. Among the studies cited above, we found none that combines sample-wise gates on VMD modes, "
           "several discriminators including one for the removed signal, and a different treatment for the front and the "
           "back of the head that is scored over all channels.", first=True)

    # ================================================================== Why this design
    P.h1("Design Rationale")
    P.h2("Why the Head Is Treated by Region")
    P.para(f"@F:rf_osf_regions@ shows raw EEG from one OSF participant at a common scale. During blinks, F7, F8 and Fz "
           "carry deflections several times larger than the background. They shrink at Cz and are hard to find at O1 and "
           "O2. During horizontal eye movements F7 and F8 move in opposite directions, the signature of a rotating "
           "dipole, while the non-frontal channels show little change.", first=True)
    P.para(f"The same gradient holds across all {RS['n_participants']} participants. Between rest and blink trials the standard deviation rises "
           f"from {f(rs('rest', 'frontal', 'sd'), 1)} to {f(rs('blink', 'frontal', 'sd'), 1)} µV at the front, from {f(rs('rest', 'central', 'sd'), 1)} to "
           f"{f(rs('blink', 'central', 'sd'), 1)} µV at central sites, from {f(rs('rest', 'temporal', 'sd'), 1)} to {f(rs('blink', 'temporal', 'sd'), 1)} µV at "
           f"temporal sites, from {f(rs('rest', 'parietal', 'sd'), 1)} to {f(rs('blink', 'parietal', 'sd'), 1)} µV at parietal sites, and from "
           f"{f(rs('rest', 'occipital', 'sd'), 1)} to {f(rs('blink', 'occipital', 'sd'), 1)} µV at occipital sites. The correlation with the EOG during "
           f"blinks falls from {f(rs('blink', 'frontal', 'r'))} at the front to {f(rs('blink', 'occipital', 'r'))} at occipital sites. The non-frontal channels are "
           "not free of eye activity, but only at the front does it dominate the EEG. Klados agrees: before correction the signal-to-noise "
           f"ratio (SNR) is {f(W['raw']['frontal']['snr'])} dB at the front and {f(W['raw']['non-frontal']['snr'])} dB on the other twelve channels.")
    fig("rf_osf_regions", "Eye activity from the front to the back of the head in raw OSF recordings. (a) Blinks and (b) "
        "horizontal eye movements in one participant, all channels at the same scale; the EOG is scaled to fit. Each "
        "trial is the one with median frontal amplitude for its condition. (c) Standard deviation per region at rest and "
        f"during blinks and (d) absolute correlation with the EOG, mean and standard deviation over {RS['n_participants']} "
        "participants. F: frontal, C: central, T: temporal, P: parietal, O: occipital.", width=7.0, wide=True)
    P.para("The two regions therefore fail in different ways. At the front the artifact is as large as the EEG or larger, and the "
           "main error is leaving it in. Elsewhere the EEG dominates, and the main error is changing it. ASR applied to all 19 "
           f"channels shows the conflict: it reaches only {f(wh_asr['frontal']['snr'])} dB at the front and still changes clean frontal "
           f"EEG by {pct(wh_ci['ASR kval front'])}. We therefore apply the learned model to the seven frontal channels only, which also keeps "
           "the trained part small.")
    P.h2("Why VMD Instead of ICA")
    P.para("ICA is the usual choice, and with a dense montage and careful tuning it is a good one. Four properties make "
           "VMD the better basis for this problem.", first=True)
    P.para("*Channels.* ICA can separate at most as many sources as there are channels, so its ocular source is reliable "
           "only with a rich montage. VMD needs one channel. A headset with a few forehead electrodes can use it.")
    P.para("*Data.* ICA estimates a mixing matrix from a long recording and assumes that it stays fixed. The fit has to be "
           "repeated for each session, and the result changes with the filter and the data used for training "
           f"{c('dimigen')}. VMD treats each 5.1 s window on its own, with the same two parameters for everyone.")
    P.para("*Meaning.* ICA components arrive in arbitrary order and must be labeled, and a wrong label removes brain "
           "activity or keeps the artifact. VMD modes are sorted by center frequency, so the first input of the network is "
           "always the slowest mode. A network can learn what to do with an input that has a stable meaning. Empirical mode "
           "decomposition does not offer this, because its modes mix frequencies, and wavelets fix the bands in advance.")
    P.para("*Reversibility.* The modes and the remainder add up to the input exactly. If every gate is closed, the output "
           "is the input, and any change can be traced to a gate.")
    P.para(f"The slow mode captures the artifact in practice. With the settings chosen in Section IV it is centered near "
           "0.6 Hz and follows the eye signal closely (@F:rf_vmd_example@). In our comparison, ICA with ICLabel reaches "
           f"{f(bl_snr['ica_iclabel'])} dB on the frontal channels and leaves a blink correlation of "
           f"{f(O('ica_iclabel', 'corr_B'))} on OSF. That result describes a standard automatic setup with 19 channels or "
           "fewer, not the best that an expert could obtain.")
    P.h2("Why a GAN on Top of VMD")
    P.para(f"VMD isolates the slow mode but does not set how much of it to remove. The slow mode also contains δ activity, and "
           f"deleting it removes both: plain VMD changes clean EEG by {pct(bl_ci['vmd_plain'])} and reaches "
           f"{f(bl_snr['vmd_plain'])} dB. The mode should be removed during a blink and kept a second later. This decision "
           "depends on time, on the shape of the waveform and on the neighboring channels, which is a task for a "
           "trained network.", first=True)
    P.para("Training that network with reconstruction losses alone has two weaknesses. First, the accuracy losses need the clean "
           "signal. Klados provides it, but only for simulated mixtures; real recordings such as OSF have none. Second, a "
           "pointwise loss does not ask whether the output still looks like EEG. A discriminator answers both. It needs "
           "examples of clean EEG but no clean version of the same window, so real recordings can take part in training, beside the "
           "guidance they already receive from the EOG.")
    P.para("A single discriminator covers one representation of the signal. We therefore use five, each "
           "aimed at a different failure. Three judge the waveform at 200, 100 and 50 samples per second, following the "
           f"multi-scale discriminators used for speech waveforms {c('melgan', 'hifigan')}; the finest sees residual sharp "
           "edges and the coarsest sees slow drift. The fourth judges the spectrogram and sees a rhythm that has lost "
           "power. The fifth judges the removed signal beside the input, and can tell when brain activity was "
           "taken out with the artifact.")
    P.para(f"A matched ablation with an earlier version of the generator supports this choice (Section VII). With the same network and data, "
           f"adding discriminators raised the held-out SNR by {f(ABG['gan2'] - ABG['cnnlstm2'])} dB, on {ABW} of {n_rec} recordings. The lowest blink residual on OSF "
           "was obtained only when the unpaired and the paired discriminators were used together.")
    P.h2("Why Three EOG Modes")
    P.para("The EOG measures eye activity directly, but it is often missing. We therefore train one generator "
           "for three situations. With a *recorded* EOG, the generator starts from the least-squares regression "
           "solution and refines it. With an *estimated* EOG, a small network (EOGNet) predicts the eye signal from the EEG "
           "and the generator uses the prediction in the same way. With *no* EOG, that input is zero and "
           "the generator relies on the VMD modes and the spatial pattern of the EEG.", first=True)
    P.para("Two established ideas underlie this scheme. The first is learning using privileged information, in which a "
           f"signal available only during training guides a model that must work without it {c('lupi')}. The second is "
           "modality dropout, in which whole inputs are removed at random during training so that the model does not "
           f"come to depend on any of them {c('moddrop')}. In each training step we draw the mode of every window at random "
           "with equal probability. Estimating the eye signal from the EEG also has precedents: SNOAR derives it from a few "
           f"frontal electrodes before regression {c('snoar')}, and ARMBR builds a blink reference from the EEG "
           f"{c('armbr')}.")
    P.para("One set of weights then serves a laboratory with EOG electrodes and a headset without them. All main results "
           "use the no-EOG mode, because it is the hardest and the most widely applicable. The recorded mode serves as an "
           "upper bound.")
    P.h2("Why ASR for the Non-Frontal Channels")
    ob_a = r.tb["asr_calibfree"]["osf_back"]
    P.para("The non-frontal channels need a method that intervenes only when something abnormal happens. ASR is built this way. It "
           "compares each short window with the recording's own clean baseline and reconstructs only the directions whose variance "
           f"exceeds a cutoff {c('mullen')}. Its single parameter sets how readily it intervenes.", first=True)
    P.para("It also fits the practical setting. ASR needs no training set and no EOG, runs in real time, and uses the "
           "spatial covariance of all channels, so a deflection that spreads from the forehead is judged against the whole "
           f"head. It reacts to any high-variance event, including movement and electrode artifacts for which {NAME} was not trained. It is well "
           f"documented and widely available {c('chang', 'asrpy')}. Our own networks are no substitute here: they were trained to correct frontal "
           "channels, and nothing in that training shows them what a clean occipital channel looks like.")
    P.para("The cutoff decides between removal and protection, and the two datasets show both ends. At k = 10 after a 0.5 Hz high-pass, ASR lowers the "
           f"blink correlation of the non-frontal OSF channels from {f(ob_a['raw_B'])} to {f(ob_a['corr_B'])}, with a change to resting EEG of {pct(ob_a['rest_change'])}; on "
           f"Klados filtered in the same way it costs {f(HS['hp']['raw']['back'] - ASRB, 1)} dB. At k = 20 to 30 without the filter it is neutral on Klados "
           f"({f(wh_raw['non-frontal']['snr'])} dB before and {f(wh_n['non-frontal']['snr'])} dB after). ASR thus gives the user a remedy for blinks that "
           "reach the back of the head, and a setting that keeps the SNR when they do not, although even then clean non-frontal EEG changes by "
           f"{VCLEAN('asrpy')} %. Section VI compares seven variants and ICA in the same role.")
    P.para("@T:design@ summarizes how the design differs from earlier families of methods.")
    tab("design", "Properties of eye-artifact correction methods", ["Method family", "Channels needed", "EOG at run time", "Fitting",
                                                                     "Unit of removal", "Decision"],
        [["Regression", "any", "yes", "per recording", "scaled EOG", "linear fit"],
         ["ICA", "many", "no", "per recording", "whole source", "label or rule"],
         ["ASR", "many", "no", "calibration", "high-variance direction", "variance threshold"],
         ["Decomposition (VMD, SVMD, VME)", "one", "no", "none", "whole mode", "threshold or cluster"],
         ["Deep networks", "one or many", "no", "trained", "not restricted", "learned"],
         [f"**{NAME} (front)**", "**7, reads 19**", "**optional**", "**trained**", "**share of a mode per sample**", "**learned**"]],
        [2.3, 0.95, 0.95, 0.95, 1.5, 1.2], wide=True)

    # ================================================================== IV. Method
    P.h1("Proposed Methodology")
    P.h2("Overview")
    raw_rg = W["raw"]
    P.para(f"@F:rf_regional@ shows the complete system. A recording with 19 channels is divided into the two regions of "
           f"@T:regions@. The seven frontal channels are corrected by {NAME}. The other twelve are corrected by ASR. The "
           "frontal network also reads the twelve other channels, because they help it to tell a frontal eye deflection "
           "from brain activity that spreads over the head, but it does not change them.", first=True)
    tab("regions", "Scalp regions and the method used in each", ["Region", "Electrodes", "Input SNR dB", "Method"],
        [["Frontal", "Fp1 Fp2 F3 F4 F7 F8 Fz", f(raw_rg["frontal"]["snr"]), NAME],
         ["Central", "C3 Cz C4", f(raw_rg["central"]["snr"]), "ASR"],
         ["Temporal", "T3 T4 T5 T6", f(raw_rg["temporal"]["snr"]), "ASR"],
         ["Parietal", "P3 Pz P4", f(raw_rg["parietal"]["snr"]), "ASR"],
         ["Occipital", "O1 O2", f(raw_rg["occipital"]["snr"]), "ASR"]],
        [0.6, 1.22, 0.55, 0.95], note=f"Input SNR: mean over all {n_rec} Klados recordings before correction.")
    fig("rf_regional", f"The regional design. Frontal channels are corrected by {NAME} and the other channels by ASR.",
        width=6.5, wide=True)
    P.para(f"@F:rf_frontal@ follows one window of 1,024 samples (5.1 s at 200 Hz) through {NAME}. VMD splits each frontal "
           "channel into three modes and a remainder. EOGNet can estimate the eye signal from the EEG. The generator sets "
           "a gate for every mode at every sample, sums the gated modes into an artifact estimate and subtracts it. An "
           "optional detector returns windows without eye activity untouched. The discriminators exist only during "
           "training.")
    fig("rf_frontal", f"{NAME} at run time. The EOG input is optional; without it the model runs on the EEG alone.",
        width=7.0, wide=True)

    P.h2("Variational Mode Decomposition")
    P.para(f"VMD {c('vmd')} represents a channel *x* as *K* modes u_k, each concentrated around its own center frequency ω_k. "
           f"The modes are the solution of the following problem, which we solve with vmdpy {c('vmdpy')}:", first=True)
    P.equation([
        under("min", "u, ω") + p(" ") + total(t("α") + sup(wrap(sub("∂", "t") + wrap(
            subsup("u", "k", "A") + t("(t) ") + sup("e", t("−j") + sub("ω", "k") + t("t")), "[", "]"), "‖", "‖"), p("2")), "k"),
        t("+ ") + sup(wrap(t("x − ") + total(sub("u", "k"), "k"), "‖", "‖"), p("2"))])
    P.para("Here u_k^A is the analytic signal of u_k. The first term penalizes bandwidth and the second keeps the sum of the "
           "modes close to the input. A larger α gives narrower modes. We sort the modes from slow to fast and keep the "
           "remainder *r* = *x* − Σu_k as a fourth stream, so the streams always add up to the input.")
    fig("rf_vmd_example", "VMD (K = 3, α = 500) of one contaminated Fp1 window. Red: input and true artifact; "
        "grey: clean EEG. The slowest mode u1 follows the artifact.", width=3.45)

    P.h2("Selecting K and α with autoVMD")
    th = r.av["threshold"]; at = r.av["table"]
    P.para("VMD needs two settings, and published work often fixes them by hand. We choose them with a rule, called "
           "autoVMD, that tests whether a candidate decomposition puts the eye activity into its own "
           "modes without drawing calm EEG in with it. The EOG provides the test. It is used at design "
           f"time only, on {len(r.av['sessions'])} sessions of the 17 OSF training participants. The rule has four steps.",
           first=True)
    P.para("*Step 1: threshold.* For every trial and frontal channel, we compute the multiple correlation of the raw EEG with "
           "the horizontal and with the vertical EOG, allowing shifts of up to ±5 samples (±25 ms), and keep the larger of the "
           f"two. The average over all {th['n']:,} channel-trials is the threshold τ = {th['tau']:.3f}. It states how strongly an "
           "average frontal channel follows the eyes.")
    P.para("*Step 2: labeling.* Each candidate (K, α) decomposes up to four trials per condition and session. A mode is labeled ocular when its own "
           "correlation reaches the threshold:")
    P.equation(sub("r", "k") + t(" = ") + p("max") + wrap(sub("r", t("k,H")) + t(", ") + sub("r", t("k,V"))) + t(" ≥ τ"))
    P.para("*Step 3: scoring.* Let E_k be the share of the energy of the channel in mode *k* and *O* the set of ocular modes. On eye trials the "
           "capture C is the share of the EOG-related energy that falls in ocular modes. On rest trials the false-alarm share "
           "F is the energy that those modes would take from calm EEG:")
    P.equation([t("C = ") + frac(total(sub("E", "k") + subsup("r", "k", "2"), t("k ∈ O")), total(sub("E", "k") + subsup("r", "k", "2"), "k"))
                + p(",    ") + t("F = ") + total(sub("E", "k"), t("k ∈ O"))])
    P.equation(t("J = ") + p("median") + t("(C) − ") + p("mean") + t("(F)"))
    P.para("*Step 4: constraints.* A setting is excluded if VMD reaches its iteration limit in more than 5 % of the "
           "decompositions or if the median remainder holds more than 5 % of the energy. The admissible setting with the "
           "largest J is selected.")
    P.para(f"We scored {len(at)} settings, with *K* from 3 to 12 and α from 500 to 4000 (@F:rf_autovmd@). K = {win['K']} and "
           f"α = {win['alpha']} score highest, with J = {win['J']:.3f}: ocular modes capture {pct(win['capture'])} of the eye "
           f"energy and would take {pct(win['false_rest'])} of calm EEG. More modes split the artifact, and the "
           f"best score falls to {max(v['J'] for v in at.values() if v['K'] == 4 and v['cap_rate'] <= .05 and v['residual'] <= .05):.3f} "
           f"at K = 4. The optimum is flat in α ({at['3_2000']['J']:.3f} at α = 2000). In the earlier generator of Section "
           f"VII, α = 2000 even gave a slightly higher Klados SNR ({f(AB2000)} against {f(ABG['gan2'])} dB), so the method "
           "does not depend on this exact value. Both selected values lie at the lower edge of the grid; smaller ones "
           "were not tested.")
    fig("rf_autovmd", "autoVMD. (a) Score J for every (K, α); open markers are excluded settings. (b) Eye energy "
        "captured against calm EEG wrongly flagged; the ring marks the chosen setting.", width=7.0, wide=True)

    P.h2("EOGNet: Estimating the EOG from the EEG")
    P.para(f"EOGNet (@F:rf_networks@a, {eog['params']:,} parameters) estimates the waveforms of the horizontal and vertical "
           "EOG for the estimated-EOG mode. Its input is the seven frontal channels, a mask that marks missing electrodes, "
           "the twelve other channels, and two helper signals. The mean of the frontal channels follows blinks and "
           "vertical movements. The difference F8 − F7 follows horizontal movements, because the dipole drives the two "
           "electrodes in opposite directions.", first=True)
    P.para("Two strided convolution stages shorten the sequence, a bidirectional long short-term memory (LSTM) layer "
           f"{c('lstm')} with 96 units per direction reads the whole window, and two upsampling stages with skip "
           f"connections {c('unet')} restore the length. The network is trained on Klados and OSF training windows, with the "
           "recorded EOG as the target and one minus the correlation plus half the L1 error as the loss. Both signals are "
           "scaled to unit power, so EOGNet learns the shape of the eye signal and leaves its size to the generator. It is "
           "then frozen. On the unseen OSF participants its estimate correlates "
           f"{f(eog['osf_test'][0])} with the recorded horizontal EOG and {f(eog['osf_test'][1])} with the vertical one.")

    P.h2("Generator")
    P.para(f"The generator (@F:rf_generator@, {s1['params']:,} parameters) is a U-Net with a bidirectional LSTM at its center. "
           "The same weights serve all seven frontal channels. For one channel it reads 27 input rows: the four VMD streams, "
           "the channel itself, the two helper signals, a code for the electrode position, the two rows of the eye "
           "reference, a flag for the EOG mode, and eight signals that summarize all 19 channels. It produces three "
           "outputs, which form the artifact estimate:", first=True)
    P.equation([hat("a") + t(" = ") + total(sub("m", "k") + sub("u", "k"), "k") + t(" + ")
               + total(sub("β", "a") + sub("k", "a") + sub("e", "a"), "a"),
               t("+ ") + p("0.1 RMS") + t("(x) ") + p("tanh ") + t("h")])
    P.para("The corrected channel is ŝ = x − â. The *first* term is the main one: the gate m_k(t), between 0 and 1, sets the "
           "share of mode *k* that is removed at sample *t*. The *second* term is active only when an eye reference "
           "e = (e_H, e_V) is available. Its weights β_a are the least-squares fit of the reference to the channel, which is "
           "EOG regression, and the gain k_a(t), between 0 and 2, adapts that fit over time. The *third* term is a free "
           "correction *h* that cannot exceed 10 % of the root-mean-square (RMS) value of the channel. Missing electrodes, such as "
           "Fp1 and Fp2 on OSF, are masked.")
    P.para("This form limits what the network can do. In the no-EOG mode it can remove shares of the VMD modes and make a "
           "small bounded correction, and nothing else. The gate biases start at −4, so the initial gates are about 0.02 and "
           "the untrained generator returns nearly the input.")
    fig("rf_generator", f"The {NAME} generator. The inputs of one frontal channel pass an encoder, an LSTM over the "
        "whole window and a decoder with skip connections. Three heads give the mode gates, the EOG gains and the "
        "bounded correction, which add up to the artifact estimate â.", width=7.0, wide=True)

    P.h2("Discriminators")
    P.para(f"Five discriminators with spectral normalization {c('sn')} are trained against the generator "
           "(@F:rf_networks@d). They fall into two groups.", first=True)
    P.para("*Four unpaired discriminators* judge whether a single channel looks like clean EEG. Three read the waveform at "
           "200, 100 and 50 samples per second, and one reads the log spectrogram (128-sample Hann window). Their real examples "
           "are clean Klados windows and OSF resting windows. Their fake examples are generator outputs for Klados windows, OSF "
           "eye trials and OSF resting trials. No clean version of the same window is needed, so the real eye movements of OSF "
           "take part in adversarial training.")
    P.para("*One paired discriminator* judges the removed signal. It sees the contaminated input beside the part that was "
           "taken out. Its real example is the true Klados artifact *x* − *s*, where *s* is the clean signal, and its fake "
           "example is x − ŝ. An output can look like clean EEG after brain activity has been removed from it; the removed "
           "part then does not look like an artifact, which this discriminator penalizes.")
    P.para("All five are trained with the hinge loss. Their influence is ramped up between epochs 2 and 12, so that the "
           "generator first learns the basic correction from the supervised losses.")
    fig("rf_networks", "The networks. (a) EOGNet. (b) Generator, shared by the seven frontal channels. (c) Detector. "
        "(d) The five discriminators, used only in training.", width=7.0, wide=True)

    P.h2("Loss Functions")
    P.para("Removal and preservation pull the generator in opposite directions, and each loss term in @T:losses@ guards one side. "
           "The total is", first=True)
    Ls = lambda n: sub("L", p(n))  # noqa: E731
    P.equation([
        t("L = ") + Ls("sup") + t(" + ") + Ls("SNR") + t(" + ") + p("½") + Ls("art") + t(" + ") + p("½") + Ls("band"),
        t("+ ") + p("2") + Ls("HFD") + t(" + ") + p("5") + Ls("idt") + t(" + ") + p("1.5") + Ls("rest"),
        t("+ ") + p("½") + Ls("keep") + t(" + ") + Ls("eog") + t(" + ρ") + wrap(p("0.05 ") + Ls("adv") + t(" + ") + Ls("fm"))])
    P.para("where ρ is the ramp of the adversarial terms, from 0 to 1.")
    tab("losses", "Loss terms of the generator", ["Term", "Computed on", "Weight", "What it measures", "What it prevents"],
        [["L_sup", "Klados", "1", "L1 and spectrogram error between ŝ and s", "Wrong waveform"],
         ["L_SNR", "Klados", "1", "Negative SNR divided by 10", "Errors on small channels being ignored"],
         ["L_art", "Klados", "0.5", "Spectrogram error of the removed part", "Removing the wrong signal"],
         ["L_band", "Klados", "0.5", "Power error in five frequency bands", "Loss of a brain rhythm"],
         ["L_HFD", "Klados, OSF rest", "2", "Change in Higuchi fractal dimension", "Oversmoothing"],
         ["L_idt", "Clean Klados", "5", "Change when the input is already clean", "Unneeded correction"],
         ["L_rest", "OSF rest", "1.5", "Change to resting EEG", "Unneeded correction in real data"],
         ["L_keep", "OSF eye trials", "0.5", "Change in α, β and γ power", "Damage to faster rhythms"],
         ["L_eog", "OSF eye trials", "1", "Remaining covariance with the EOG", "Leaving real eye activity in"],
         ["L_adv", "All", "0.05", "Score of the five discriminators", "Output that does not look like EEG"],
         ["L_fm", "All", "1", "Distance between discriminator features", "Unstable adversarial training"]],
        [0.6, 1.1, 0.5, 2.6, 2.2], wide=True,
        note=f"HFD: Higuchi fractal dimension {c('higuchi')}. Feature matching follows {c('salimans')}. L_adv and L_fm are "
             "averaged over the five discriminators.")
    P.para("Three groups can be distinguished. The supervised terms (L_sup, L_SNR, L_art, L_band) use the clean reference of "
           "Klados and set the accuracy. The preservation terms (L_idt, L_rest, L_keep, L_HFD) teach the generator to leave "
           "alone what is already good; the largest weight, 5, belongs to the term that feeds it clean EEG. The terms for "
           "real data (L_eog and the adversarial terms) carry the correction from simulated mixtures to real eye movements. "
           "Section VII shows what happens without the EOG terms.")

    P.h2("Correcting Only When Needed")
    P.para("Two mechanisms keep the method from acting on EEG that needs no correction. The first is built into the generator: "
           "its gates open and close within a window. On OSF the average gate of the slow mode is "
           f"{f(g['B'][0])} during blinks and {f(g['rest'][0])} at rest. This mechanism is always active.", first=True)
    P.para(f"The second is an explicit detector (@F:rf_networks@c, {det['params']:,} parameters) for users who want clean "
           "windows returned untouched. Three convolution blocks and a bidirectional LSTM read the frontal channels and "
           "output the probability that the window contains eye activity. The labels come mainly from the OSF dataset, where "
           "every trial is marked as rest, horizontal, vertical or blink: rest trials are negative examples and the other "
           "three are positive. Each training batch holds 48 such OSF windows and 16 Klados windows, of which the clean ones "
           "are negative and the contaminated ones positive when the artifact holds at least 5 % of the frontal energy.")
    P.para("In gated mode a window is corrected only if this probability reaches a threshold θ. The threshold is "
           f"chosen on the three OSF validation participants with Youden's index {c('youden')}, which balances the "
           "true-positive rate (TPR) against the false-positive rate (FPR):")
    P.equation(t("θ = ") + under("arg max", "t") + wrap(p(" TPR") + t("(t) − ") + p("FPR") + t("(t)"), "[", "]"))
    P.para("A window that the detector misses keeps its whole artifact, and the SNR counts that in full, so gated mode "
           "trades accuracy for protection. Section VII measures the trade. All main results are reported without the detector, that is, with "
           "every window corrected.")

    P.h2("Training Procedure")
    P.para("EOGNet and the detector are trained first and frozen. Each generator step then draws 16 Klados windows, 12 OSF eye "
           "windows and 8 OSF rest windows, each scaled by a random factor between 0.7 and 1.4. Fp1 and Fp2 are hidden in half of "
           "the Klados windows to match the OSF montage. The EOG mode of every window (recorded, estimated or none) is drawn with "
           f"equal probability. We use Adam {c('adam')} with a cosine learning rate {c('sgdr')} and evaluate an exponential "
           f"moving average of the weights {c('ema')}.", first=True)
    P.para(f"Two sets of models are trained. For the Klados test, five fold models are trained for {cv_ep} epochs each, and every "
           "recording is scored by the model that did not see it. For OSF, one final model is trained on all Klados recordings "
           f"and the OSF training participants for {epochs} epochs, in four stages of " +
           ", ".join(str(e) for e in stage_ep[:-1]) + f" and {stage_ep[-1]} epochs. Each stage restarts the learning rate from the "
           "best generator weights of the previous one, with new discriminators. The checkpoint is chosen by the validation SNR; in stages two to four "
           "this SNR was computed with the recorded EOG as input and on recordings that belong to the training set of the final model. "
           "It involves no OSF test participant. @F:rf_training@ shows the schedule and @T:settings@ lists the settings.")
    fig("rf_training", f"Losses and training schedule of the final model ({epochs} epochs in total).", width=7.0, wide=True)
    tab("settings", "Training settings", ["Setting", "Value"],
        [["Window", "1,024 samples at 200 Hz"], ["VMD", f"K = {win['K']}, α = {win['alpha']}"],
         ["Batch per step", "16 Klados, 12 OSF eye, 8 OSF rest windows"],
         ["Epochs", f"{cv_ep} per fold model; {epochs} final model"], ["Steps per epoch", "120"],
         ["Generator", "Adam (0.5, 0.9); peak rate 0.001, then 0.0002 from stage 2; averaging 0.998"],
         ["Discriminators", "Adam (0.5, 0.9), rate 0.0002, hinge loss"],
         ["Parameters", f"generator {s1['params']:,}; EOGNet {eog['params']:,}; detector {det['params']:,}; discriminators 557,285"],
         ["Training time", f"{sum(gg['seconds'] for _, gg in r.stages) / 3600:.1f} h (final model, Kaggle GPUs)"]],
        [0.95, 2.3])

    P.h2("Non-Frontal Correction with ASR")
    P.para("ASR receives all 19 channels and only its twelve non-frontal outputs are kept. It first finds clean stretches of the "
           "recording and computes their covariance. It then moves a 0.5 s window over the recording, compares the variance along "
           "each principal direction with the calibration statistics, and reconstructs directions that exceed the mean by "
           "more than *k* standard deviations. The cutoff *k* is the only setting. We choose it in each fold on the validation "
           f"recordings; asrpy {c('asrpy')} received k = {kpf[0]:.0f} in one fold and {kpf[1]:.0f} in the other four, within the "
           f"range recommended in {c('chang')}.", first=True)
    P.para("Variants of ASR differ in how they select calibration data and treat covariance. We compare seven:")
    P.bullets([
        f"asrpy {c('asrpy')}, which finds its calibration windows automatically. It is the default in our design.",
        f"The clean_rawdata port, which follows the reference implementation of EEGLAB {c('eeglab', 'chang')}.",
        f"rASR {c('blum')}, which computes covariances and their averages on the Riemannian manifold.",
        "Windowed rASR, which is standard ASR with only the calibration covariances averaged in the Riemannian way.",
        f"Adaptive ASR {c('tsai')}, which updates the calibration reference along the recording.",
        f"Juggler ASR {c('juggler')}, which selects calibration samples one by one from the clustering of their amplitudes.",
        f"E-ASR {c('easr')}, which embeds a single channel in time and runs ASR on the result, with k = 17 as in its paper.",
    ])
    P.para(f"All except asrpy and E-ASR use mne-denoise {c('mnedenoise')}; E-ASR is our delay embedding around its "
           "standard ASR.")
    # ASR study under the standard protocol (0.5 Hz high-pass first): seven variants, cutoff sweep
    AS = [("asrpy", "asr_calibfree"), ("ASR, clean_rawdata port", "asr"), ("rASR", "rasr"),
          ("rASR, windowed", "rasr_windowed"), ("Adaptive ASR", "adaptive_asr"), ("Juggler ASR", "juggler_asr"),
          ("E-ASR", "easr")]
    TBS = getattr(r, "tb", {})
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

    # ================================================================== V. Setup
    P.h1("Experimental Setup")
    P.para("Two public datasets are used. Klados has a known clean signal, so accuracy can be measured directly. OSF has real "
           "eye movements, so generalization can be tested. @F:rf_protocol@ shows the role of each.", first=True)
    P.h2("Datasets")
    P.para(f"*Klados* {c('klados')} contains {n_rec} recordings of 19-channel EEG at 200 Hz, 27 s each, in which recorded eye "
           "signals were added to clean EEG. We use the recordings as distributed, without further filtering. They are divided "
           "into five folds. The dataset does not state which recordings belong to the same person, so we group recordings with "
           "similar spatial covariance and neighboring index, and keep each group in one fold. For training, each window is also mixed "
           "twice with its EOG using a physiological field that is antisymmetric at F7 and F8, because the original mixing contains "
           "few strong horizontal movements. The same mixtures of the test recordings form an additional stress test.", first=True)
    P.para(f"*OSF* {c('kobler')} contains real EEG with HEOG and VEOG from 27 participants who moved their eyes horizontally or vertically, blinked, or "
           "rested. Fp1 and Fp2 were not recorded. We band-pass filter it at 0.5–40 Hz and resample it to 200 Hz. Seventeen participants are used for training, three "
           "for validation and seven for testing. The test participants were not used for any model, threshold or parameter choice. The descriptive statistics of "
           "@F:rf_osf_regions@ include them; no setting was derived from those.")
    P.para("Both datasets are cut into windows of 1,024 samples, with 50 % overlap on Klados and two windows per trial on OSF. "
           "Each recording is divided by a robust estimate of its frontal amplitude before it enters the networks, and the output is scaled back.")
    fig("rf_protocol", "Data and evaluation. Klados has a known clean signal and is tested with five-fold "
        "cross-validation. The OSF test participants were not seen by any model. The clean-input test measures how much a "
        "method changes EEG that contains no artifact.", width=7.0, wide=True)
    P.h2("Comparison Methods")
    P.para("All methods process the same windows of the same recordings and are scored by the same code. None uses the EOG at run "
           "time.", first=True)
    P.bullets([
        f"ICA + ICLabel {c('jung', 'iclabel')}: extended Infomax ICA on all available channels, fitted per recording after a 1 Hz "
        "high-pass. Components that ICLabel assigns to the eye with probability above 0.5 are removed.",
        f"Plain VMD {c('vmd')}: our decomposition with the slowest mode deleted. It shows what VMD achieves without learning.",
        f"SVMD + FCM {c('svmdfcm')}: successive VMD {c('svmd')} followed by fuzzy c-means {c('fcm')}; the slow cluster is removed.",
        f"VME-GMETV {c('vmegmetv')}: variational extraction of one eye component per window, which is smoothed and removed.",
        f"ARMBR {c('armbr')}: regression on a blink reference built from Fp1 and Fp2 (F7, F8 and Fz on OSF), with the authors' package.",
        f"k-means + SSA {c('kmssa')}: clustering finds the eye segments and singular spectrum analysis removes the eye component; our "
        "implementation of the published steps.",
        f"EEGOAR-Net {c('eegoar')}: a U-Net published in 2025, the most recent deep model in the comparison, run with the released "
        "weights. Fp1 and Fp2 are not among its inputs and pass through unchanged.",
        f"IC-U-Net {c('icunet')}: a U-Net published in 2022, run with the released weights; 11 of its 30 inputs are interpolated "
        "from our 19 channels.",
        f"ASR {c('mullen')}: asrpy applied to all 19 channels, for the whole-head comparison.",
    ])
    P.para("The two deep models were not retrained. Their scores show how the released models transfer to these recordings, not "
           "what their architectures could reach after training on Klados.")
    P.h2("Evaluation Metrics")
    P.para("With *s* the clean EEG, *x* the input and ŝ the output of a frontal channel, accuracy on Klados is measured by the SNR, the "
           "relative RMS error (RRMSE) and the correlation coefficient (CC):", first=True)
    P.equation(p("SNR") + t(" = ") + p("10 ") + sub(p("log"), p("10")) + wrap(frac(
        total(sup("s", p("2"))), total(sup(wrap(hat("s") + t(" − s")), p("2"))))))
    P.equation(p("RRMSE = ") + frac(p("RMS") + wrap(hat("s") + t(" − s")), p("RMS") + wrap("s"))
               + p(",    CC = ") + frac(p("cov") + wrap(hat("s") + t(", s")), sub("σ", hat("s")) + sub("σ", "s")))
    P.para(f"Preservation is measured in the bands that carry the main EEG rhythms {c('buzsaki', 'klimesch')}: δ (1–4 Hz), θ (4–8 Hz), "
           "α (8–13 Hz), β (13–30 Hz) and γ (30–40 Hz). The power error of band b is")
    P.equation(sub("E", "b") + t(" = ") + wrap(p("10 ") + sub(p("log"), p("10")) + wrap(frac(
        sub("P", "b") + wrap(hat("s")), sub("P", "b") + wrap("s"))), "|", "|"))
    P.para(f"We also report the deviation of the Higuchi fractal dimension (HFD) {c('higuchi')}, a measure of signal complexity used "
           f"for EEG {c('accardo')}. The clean-input test feeds s itself to each method and reports RMS(ŝ − s)/RMS(s). The "
           "ideal value is zero, and any other value is distortion.")
    P.para("OSF has no clean reference. We measure the absolute correlation |r| of each frontal output with the horizontal EOG (HEOG) on "
           "horizontal trials and with the vertical EOG (VEOG) on vertical and blink trials. Because correlation ignores amplitude, "
           "we add the residual fraction of the eye covariance:")
    P.equation(p("RF = ") + frac(
        total(wrap(p("cov") + wrap(sub(hat("s"), "c") + t(", e")), "|", "|"), "c"),
        total(wrap(p("cov") + wrap(sub("x", "c") + t(", e")), "|", "|"), "c")))
    P.para("On resting trials we report the relative change RMS(ŝ − x)/RMS(x). Rest is not free of eye activity: the uncorrected "
           f"frontal channels still correlate {f(O('raw', 'rest_corr_max'))} with the EOG because the eyes drift, so part of this change is legitimate. "
           f"Scores are averaged per recording or participant first. Paired comparisons use the Wilcoxon signed-rank test {c('wilcoxon')}, "
           f"and the detector is scored by the area under the ROC curve (AUROC) {c('fawcett')}.")

    # ================================================================== VI. Results
    P.h1("Results")
    P.h2("Held-Out Accuracy on Klados")
    cvrows = [["Uncorrected", f(K("raw")), "–", "–", "–", "0", "–"]]
    for n, m in BL:
        cvrows.append([n, f(KB(m)), f(gain(m)), f"{won(m)}/{n_rec}", sci(pw[m]), f(r.clean_input(m)[0], 1, True), f(r.ms(m), 0)])
    cvrows.append([NAME, f"{f(CVS['none']['snr'])} ± {f(CVS['none']['snr_sd'])}", "–", "–", "–",
                   f(r.clean_input("cv", "none")[0], 1, True), f(sf_ms, 0)])
    P.para(f"@T:cv@ gives the main result. {NAME} reaches {f(fin['none'])} dB on recordings it did not see. The best existing "
           f"method, {bl_name[best_bl]}, reaches {f(bl_snr[best_bl])} dB, and the most recent deep model, EEGOAR-Net, reaches "
           f"{f(bl_snr[LAST_DL])} dB. {NAME} scores higher than EEGOAR-Net on {won(LAST_DL)} of {n_rec} recordings and higher than "
           f"every other method on at least {won_min} (@F:rf_cv5@). All differences are significant (Wilcoxon {p_all}). Its worst "
           f"recording still reaches {f(CVS['none']['snr_min'])} dB.", first=True)
    tab("cv", f"Held-out test on all {n_rec} Klados recordings, frontal channels, EEG only",
        ["Method", "SNR dB", "Gain dB", "Recordings won", "Wilcoxon p", "Clean change %", "ms / window"], cvrows,
        [2.0, 0.75, 0.75, 0.7, 0.8, 0.65, 0.6], wide=True,
        note=f"Gain and recordings won: {NAME} against the method in that row. Clean change: change to an input without artifact. "
             f"± one standard deviation over recordings. Run time on a CPU per 5.1 s window; for {NAME}, {f(vmd_ms, 0)} ms of VMD on "
             f"the CPU plus {f(net_ms, 1)} ms of network time on a GPU.")
    fig("rf_cv5", f"Held-out test on all {n_rec} Klados recordings, EEG only. (a) SNR of {NAME} against ICA + ICLabel and "
        "EEGOAR-Net on the same recording; points below the diagonal are recordings that SuperFrontal-GAN wins. (b) SNR gain per "
        "recording over each method; black: mean.", width=6.2, wide=True)
    P.para(f"@F:rf_main@a sets the SNR against the change to clean EEG. The "
           f"decomposition methods lie far to the right: they delete the slow band in every window, whether or not it holds an artifact, "
           f"and change clean EEG by {pct(min(bl_ci['vmd_plain'], bl_ci['svmd_fcm'], bl_ci['vme_gmetv']))} or more. ICA + ICLabel is "
           f"gentler ({pct(bl_ci['ica_iclabel'])}) but less accurate. {NAME} changes clean EEG by {f(ci_f, 1, True)} %, the smallest value in the "
           f"comparison. Plain VMD uses the same modes, so the {f(gain('vmd_plain'), 1)} dB between the two come from learning what to do "
           "with them.")
    fig("rf_main", f"(a) Held-out Klados SNR against the change to clean EEG; the upper left corner is best. (b) SNR at the front and "
        f"over the whole head on all {n_rec} recordings: ASR on the whole head, {NAME} at the front with the back "
        f"unchanged, and {NAME} at the front with ASR at the back.", width=7.0, wide=True)

    P.h2("Preservation of Brain Rhythms")
    rows = []
    KM = [("Uncorrected", "raw")] + BL + [(NAME, "cv")]
    for n, m in KM:
        rows.append([n, f(K(m, "rrmse"), 3), f(K(m, "cc"), 3), f(K(m, "band_delta")), f(K(m, "band_theta")), f(K(m, "band_alpha")),
                     f(K(m, "band_beta")), f(K(m, "band_gamma")), f(K(m, "hfd_dev"), 4), f(K(m, src="kphys"))])
    P.para(f"@T:klados@ compares the output with the clean EEG in more detail. {NAME} has the lowest error (RRMSE "
           f"{f(K('cv', 'rrmse'), 3)}), the highest correlation ({f(K('cv', 'cc'), 3)}) and the smallest power error in every band. "
           f"Its largest band error, {f(K('cv', 'band_delta'))} dB, is in the δ band, where artifact and EEG overlap. Plain VMD and "
           f"SVMD + FCM show what a fixed rule costs there: {f(K('vmd_plain', 'band_delta', **F0))} and "
           f"{f(K('svmd_fcm', 'band_delta', **F0))} dB. In the β and γ bands the error of {NAME} is at most "
           f"{f(max(K('cv', 'band_beta'), K('cv', 'band_gamma')))} dB. On mixtures with stronger horizontal movements, generated in the "
           f"same way as the additional training mixtures, it reaches {f(K('cv', src='kphys'))} dB. @F:rf_sig_klados@ shows one window.", first=True)
    tab("klados", f"Agreement with the clean EEG on Klados ({n_rec} recordings, held out)",
        ["Method", "RRMSE", "CC", "δ dB", "θ dB", "α dB", "β dB", "γ dB", "HFD dev.", "Strong H SNR dB"], rows,
        [1.8, 0.55, 0.55, 0.5, 0.5, 0.5, 0.5, 0.5, 0.6, 0.85], wide=True,
        note="δ to γ: absolute band-power error. HFD dev.: deviation of the Higuchi fractal dimension. Strong H: mixtures with stronger "
             "horizontal eye fields. Several of these measures are related to terms of the training loss.")
    fig("rf_sig_klados", f"Example Klados window on Fp1 and F8 (†, the final model was trained on this recording). Red: input; grey: clean EEG; blue: "
        f"{NAME}, EEG only. Bottom: remaining error.", width=7.0, wide=True)

    P.h2("Real Eye Movements in Unseen People")
    crow = lambda lab, g: [lab] + [f(g(k)) for k in ("corr_H", "corr_V", "corr_B", "rf", "rest_change", "rest_corr_max", "rest_ab_db")]  # noqa: E731
    crows = [crow("Uncorrected", lambda k: O("raw", k))]
    crows += [crow(n, lambda k, m=m: OB(m, k)) for n, m in BL]
    crows += [crow(NAME, lambda k: O("final", k))]
    P.para(f"@T:corr@ reports the OSF test. In seven people it never saw, {NAME} lowers the correlation with the HEOG from "
           f"{f(O('raw', 'corr_H'))} to {f(O('final', 'corr_H'))} on horizontal trials, with the VEOG from {f(O('raw', 'corr_V'))} to "
           f"{f(O('final', 'corr_V'))} on vertical trials and from {f(O('raw', 'corr_B'))} to {f(O('final', 'corr_B'))} on blink trials. It "
           "lowers all three in every participant (@F:rf_participants@). Vertical movements are the hardest, because their slow field, "
           "with the same sign on both sides of the forehead, resembles δ activity.", first=True)
    tab("corr", "Residual eye activity and change to resting EEG on OSF (seven unseen participants, EEG only)",
        ["Method", "|r| HEOG horizontal", "|r| VEOG vertical", "|r| VEOG blink", "Eye cov. left", "Rest change", "Rest |r| EOG", "Rest α+β dB"],
        crows, [1.9, 0.75, 0.75, 0.75, 0.7, 0.7, 0.7, 0.7], wide=True,
        note="Frontal channels. Eye cov. left: residual fraction of the covariance with the EOG. Rest: relative change to resting trials, "
             "their remaining correlation with the EOG, and the change in α + β power. Lower is better in every column.")
    P.para("Some methods leave less eye activity in one column, and the rest columns show how. SVMD + FCM and plain VMD score lower on horizontal and vertical "
           f"trials but change resting EEG by {pct(OB('svmd_fcm', 'rest_change'))} and {pct(OB('vmd_plain', 'rest_change'))}. k-means + SSA "
           f"matches the blink result ({f(OB('kmeans_ssa', 'corr_B'), 3)} against {f(O('final', 'corr_B'), 3)}) at a rest change of "
           f"{pct(OB('kmeans_ssa', 'rest_change'))}. ICA + ICLabel changes resting EEG as much as our method and leaves blinks in place ({f(OB('ica_iclabel', 'corr_B'))}), "
           f"since ICLabel marked few components as ocular in these recordings. {NAME} changes resting EEG by {pct(O('final', 'rest_change'))} on "
           "average. Three participants account for most of this average; in the median resting window the change is below 0.01 %, and the "
           f"α + β power changes by {f(O('final', 'rest_ab_db'))} dB.")
    fig("rf_participants", f"Correlation with the EOG for each OSF test participant, before correction and after {NAME}, EEG only.",
        width=7.0, wide=True)
    P.para("@F:rf_sig_osf@ shows typical windows. The shaded spans mark where signal was removed. During blinks and horizontal movements the "
           "correction switches on with the event and off after it. In the resting window the output equals the input. The vertical window is a "
           "failure case: the generator did not react and the correlation is unchanged. @F:rf_sig_more@ adds two "
           "further windows per condition, taken at one and three quarters of the test set.")
    fig("rf_sig_osf", "OSF windows on F7 and F8 for each condition. Red: input; blue: output, EEG only; shaded: where "
        "signal was removed; bottom: the EOG, shown for reference only.", width=7.0, wide=True)
    if FINAL_SIG:
        fig("rf_sig_more", f"Further windows corrected by {NAME} with the EEG only. Rows 1–3: two OSF windows per condition "
            "on F7 or F8. Row 4: two Klados windows on Fp1 with the clean EEG (grey, †). Shaded: signal removed.",
            width=7.0, wide=True)
    from make_figures_final import scorecard
    sc_n, sc_m, sc_V, sc_R = scorecard(r)
    sc_first = [sc_m[j] for j in range(len(sc_m)) if sc_R[-1, j] == 1]
    WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
    P.para(f"@F:rf_scorecard@ collects twelve measures from both datasets. {NAME} ranks first on {WORD[len(sc_first)]} of them"
           + (", including all six on Klados" if all(m_ in sc_first for m_ in sc_m[:6]) else "") +
           ". No other method combines low residual eye activity with a small change to the EEG.")
    fig("rf_scorecard", f"Twelve measures for every EEG-only method. Color shows the rank within each column (green: best, red: worst); bold "
        "marks the best value. Klados: held out; OSF: unseen participants.", width=7.0, wide=True)

    P.h2("Over-Correction")
    from make_figures_final import KLCORR
    KC = json.loads(KLCORR.read_text())["methods"]; fl = KC["clean"]["-"]
    gap = lambda h, v: (abs(h - fl["corr_H"]) + abs(v - fl["corr_V"])) / 2  # noqa: E731
    sn = KC["sfgan_r3c"]["none_always"]
    P.para(f"Correlation below the level of clean EEG indicates over-correction. On Klados the clean EEG itself has a small incidental correlation with the EOG, "
           f"{f(fl['corr_H'])} with the HEOG and {f(fl['corr_V'])} with the VEOG. A result below this floor means that brain activity was "
           f"removed with the artifact. @F:rf_klcorr@ shows that plain VMD and SVMD + FCM fall well below it ({f(KC['vmd_plain']['-']['corr_H'])} and "
           f"{f(KC['svmd_fcm']['-']['corr_H'])} with the HEOG). {NAME} lands closest to the floor, at {f(sn['corr_H'])} and {f(sn['corr_V'])}. "
           "This measurement was made with the final model on 11 recordings that were part of its training set (†), so it illustrates the principle and is not a "
           "held-out comparison.", first=True)
    fig("rf_klcorr", "Klados: correlation of the output with the HEOG and VEOG (11 recordings). Dashed: floor of the clean EEG; values "
        f"below it (grey) mean that brain activity was removed. {NAME} is in-sample (†).", width=5.3, wide=True)

    P.h2("What the Gates Learned")
    P.para(f"@F:rf_gates@ shows the average gate of each mode on OSF. The slow mode is removed most during blinks ({f(g['B'][0])}) and "
           f"horizontal movements ({f(g['H'][0])}), less during vertical movements ({f(g['V'][0])}), and hardly at rest ({f(g['rest'][0])}). "
           f"The second mode opens a little for blinks ({f(g['B'][1])}), whose sharp edges extend to higher frequencies. The third mode and the "
           "remainder stay closed.", first=True)
    fig("rf_gates", "Average gate per mode on OSF test windows, EEG only. 0 keeps the mode and 1 removes it.", width=2.9)

    P.h2("Whole-Head Evaluation")
    ica_reg = {g_: float(np.mean([v for fo in ICA["regions"].values() for v in fo[g_]["per_recording"]["snr"]]))
               for g_ in ("central", "temporal", "parietal", "occipital")}
    ica_whole = ICAW
    regs = ["frontal", "central", "temporal", "parietal", "occipital", "whole"]
    keep = [("Uncorrected", "raw"), ("ASR on all 19 channels", "ASR k=val whole head (all 19 ch)"),
            (f"{NAME} front, back unchanged", "SF-GAN [none] + back unchanged"),
            (f"**{NAME} front, ASR back (proposed)**", "SF-GAN [none] + ASR k=val back")]
    whrows = [[lab] + [f(W[k][gg]["snr"]) for gg in regs] for lab, k in keep]
    whrows.insert(2, ["ICA + ICLabel on all 19 channels", f(ica_f.mean())] + [f(ica_reg[g_]) for g_ in regs[1:5]] + [f(ica_whole)])
    P.para(f"@T:wholehead@ and @F:rf_electrodes@ show the SNR over all 19 channels. ASR applied to the whole head raises the SNR from {f(wh_raw['whole']['snr'])} to "
           f"{f(wh_asr['whole']['snr'])} dB but reaches only {f(wh_asr['frontal']['snr'])} dB at the front. The regional design reaches "
           f"{f(wh_n['whole']['snr'])} dB. The gain comes from the frontal channels: with the back left unchanged the score is "
           f"{f(wh_nb['whole']['snr'])} dB, so on Klados ASR at the back is neutral on average. It helps in "
           f"{sum(d_ > 0 for d_ in bdiff)} folds and hurts in {sum(d_ < 0 for d_ in bdiff)}, by {f(min(bdiff))} to +{f(max(bdiff))} dB. Running "
           f"ASR after its customary 0.5 Hz high-pass narrows the difference but does not remove it: "
           f"{f(HS['hp']['regional']['none']['ASR']['whole'])} dB for the regional design and {f(HS['hp']['whole_head']['ASR']['whole'])} dB for whole-head ASR.",
           first=True)
    P.para(f"ICA + ICLabel shows the opposite profile. It is {f(gain('ica_iclabel'))} dB below {NAME} at the front but reaches {f(ica_b.mean())} dB "
           f"at the back, where many channels help it, and its whole-head score of {f(ica_whole)} dB is higher than ours on this dataset. Real blinks "
           f"reverse the order at the back. On OSF, ICA + ICLabel leaves the blink correlation at {f(ICA['osf_back']['corr_B'])}, the value of the "
           f"uncorrected EEG, and ASR at k = 10 lowers it to {f(r.tb['asr_calibfree']['osf_back']['corr_B'])}; for horizontal movements ICA leaves less (@T:osfback@). We "
           "keep ASR for this reason, and because it runs in real time and needs no component labels.")
    tab("wholehead", "SNR (dB) per region over all 19 channels of Klados, EEG only",
        ["Configuration", "Frontal", "Central", "Temporal", "Parietal", "Occipital", "Whole"], whrows,
        [2.6, 0.62, 0.62, 0.65, 0.65, 0.65, 0.6], wide=True,
        note=f"All {n_rec} recordings, held out. Whole: mean over the 19 channels. ASR (asrpy) cutoff chosen per fold on validation recordings.")
    fig("rf_electrodes", "Electrode regions on the 10-20 layout and SNR per region on Klados, held out. (a) Regions and the method used in "
        "each. (b) Before correction. (c) After ASR on the whole head. (d) After the regional design.", width=6.2, wide=True)

    P.h2("ASR Variants for the Non-Frontal Channels")
    vrows = [["Back unchanged", V("back_unchanged", "non-frontal"), V("back_unchanged", "whole"), "–", "–", "–", "–", "0"]]
    for lab, k_ in VARIANTS:
        vv = VAR["variants"][k_]["vs_back_unchanged"]
        vrows.append([lab, V("variants", k_, "regional", "non-frontal"), V("variants", k_, "regional", "whole"),
                      f"{var_gain[k_]:+.2f}", f"{vv['won']}/{vv['n']}", f(var_holm[k_], 2) if var_holm[k_] >= 0.001 else sci(var_holm[k_]),
                      f(vwh(k_, "whole")), VCLEAN(k_)])
    vb = VAR["variants"][var_best]["vs_back_unchanged"]
    P.para(f"@T:variants@ places seven ASR variants behind {NAME}. On Klados none improves on leaving the back unchanged after "
           f"correction for seven tests {c('holm')}. The best, {var_lab[var_best]}, adds {f(var_gain[var_best])} dB and wins on {vb['won']} of "
           f"{vb['n']} recordings (Holm p = {f(var_holm[var_best], 2)}); E-ASR is reliably worse. The regional design is nevertheless better with "
           f"every variant ({f(min(VAR['variants'][k_]['regional']['whole'] for k_ in var_gain))} to "
           f"{f(max(VAR['variants'][k_]['regional']['whole'] for k_ in var_gain))} dB) than the same variant on the whole head "
           f"({f(min(vwh(k_, 'whole') for k_ in var_gain))} to {f(max(vwh(k_, 'whole') for k_ in var_gain))} dB).", first=True)
    tab("variants", "ASR variants on the non-frontal channels of Klados (EEG only)",
        ["Variant at the back", "Back SNR dB", "Whole SNR dB", "Gain dB", "Rec. won", "Holm p", "Variant on all 19 ch. dB", "Back clean change %"], vrows,
        [2.4, 0.6, 0.65, 0.5, 0.55, 0.65, 1.0, 0.65], wide=True,
        note=f"{NAME} corrects the front in every row. Gain: whole-head SNR against the back left unchanged; Holm p: paired Wilcoxon test, "
             "corrected over the seven variants.")
    TBF = {"asrpy": "asr_calibfree", "asr_cr": "asr", "rasr": "rasr", "rasr_win": "rasr_windowed",
           "adaptive": "adaptive_asr", "juggler": "juggler_asr", "easr": "easr"}
    ob_ = {k_: r.tb[TBF[k_]]["osf_back"] for k_ in TBF}
    ob0 = ob_["asrpy"]
    orow = [["Uncorrected", f(ob0["raw_H"]), f(ob0["raw_V"]), f(ob0["raw_B"]), "0"]]
    orow += [[var_lab[k_], f(v_["corr_H"]), f(v_["corr_V"]), f(v_["corr_B"]), f(v_["rest_change"])] for k_, v_ in ob_.items()]
    orow += [["ICA + ICLabel"] + [f(ICA["osf_back"][k_]) for k_ in ("corr_H", "corr_V", "corr_B", "rest_change")]]
    P.para(f"Real recordings show what ASR contributes (@T:osfback@). Blinks do reach the back of the head, with a correlation of {f(ob0['raw_B'])}. "
           f"asrpy, the clean_rawdata port, windowed rASR, Adaptive ASR and Juggler ASR lower it to between {f(min(ob_[k_]['corr_B'] for k_ in ('asrpy', 'asr_cr', 'rasr_win', 'adaptive', 'juggler')))} and "
           f"{f(max(ob_[k_]['corr_B'] for k_ in ('asrpy', 'asr_cr', 'rasr_win', 'adaptive', 'juggler')))}, with a change to resting EEG of "
           f"{pct(min(ob_[k_]['rest_change'] for k_ in ('asrpy', 'asr_cr', 'rasr_win', 'adaptive', 'juggler')))} to "
           f"{pct(max(ob_[k_]['rest_change'] for k_ in ('asrpy', 'asr_cr', 'rasr_win', 'adaptive', 'juggler')))}. Horizontal and vertical movements, which are weak "
           "there, change little.")
    tab("osfback", "Non-frontal channels of OSF: residual correlation with the EOG (seven unseen participants)",
        ["Method", "Horiz.", "Vert.", "Blink", "Rest change"], orow, [1.6, 0.45, 0.45, 0.45, 0.5],
        note="The ASR variants and the uncorrected row are high-passed at 0.5 Hz, with the cutoffs of @T:asrstudy@. ICA + ICLabel was run without that filter; its uncorrected values are 0.24, 0.29 and 0.57.")
    P.h2("ASR Under Its Standard Protocol")
    P.para("ASR is normally run after a high-pass filter, so we also tested the seven variants in that setting: a 0.5 Hz zero-phase "
           "Butterworth filter on all signals and on the clean reference, whole recordings as input, and cutoffs from 5 to 30. One "
           "cutoff per variant was selected on validation data by the mean of the frontal Klados SNR and one minus the residual blink "
           "correlation on OSF. E-ASR ran only at k = 17.", first=True)
    P.para(f"@F:rf_asr_study@ and @T:asrstudy@ show one trade-off for all variants. A low cutoff removes blinks and distorts clean EEG; a high cutoff "
           f"spares the EEG and keeps the blinks. With asrpy, k = 5 leaves a blink correlation of {f(a5['osf_B'])} and changes clean frontal EEG by "
           f"{pct(a5['clean_change_front'])}, and k = 30 leaves {f(a30['osf_B'])} with a change of {pct(a30['clean_change_front'])}. No cutoff gives both. The best "
           f"variant at the front, {lab_[fb]}, reaches {f(ST[fb]['front'])} dB. On the same filtered data {NAME} reaches "
           f"{V('hp_order', 'before', 'frontal')} dB when the filter precedes it and {V('hp_order', 'after', 'frontal')} dB when the filter follows it. "
           "This supports the central choice of the design: the frontal problem needs a model that recognizes eye activity.")
    tab("asrstudy", "ASR variants under the standard protocol (0.5 Hz high-pass)",
        ["Variant", "k", "Front SNR dB", "Back SNR dB", "Clean change front %", "Clean change back %", "OSF blink |r| front",
         "OSF blink |r| back", "ms / window"],
        [["Filtered input", "–", f(HS["hp"]["raw"]["frontal"]), f(HS["hp"]["raw"]["back"]), "0", "0", f(REF["osf_B"]), f(ref_bb), "–"]] +
        [[n, f"{ST[m]['k']:.0f}", f(ST[m]["front"]), f(ST[m]["back"]), f(ST[m]["ccf"], 1, True),
          f(ST[m]["ccb"], 1, True), f(ST[m]["bf"]), f(ST[m]["bb"]), f"{ST[m]['ms']:,.0f}"] for n, m in AS],
        [1.5, 0.3, 0.5, 0.5, 0.62, 0.62, 0.65, 0.65, 0.6], wide=True,
        note=f"{n_rec} Klados recordings over five folds and seven OSF test participants. k: cutoff selected on validation data (E-ASR: fixed). "
             "Run time per 5.1 s window on a CPU.")
    fig("rf_asr_study", "Cutoff sweep of the seven ASR variants under the standard protocol. Points are means over the five Klados "
        "folds; rings mark the selected cutoff; the dotted line is the filtered input. (a) Frontal SNR. (b) Back SNR. (c) Blink "
        "correlation left at the front on OSF. (d) Change to clean frontal EEG.", width=7.0, wide=True)

    # ================================================================== VII. Ablation
    P.h1("Ablation Studies")
    P.h2("Discriminators and EOG in Training")
    P.para(f"The training components were isolated with an earlier, smaller version of the generator ({AB['gan2']['params']:,} parameters). It uses "
           "the same VMD modes and gates but lacks the EOG regression path, the bounded correction, the context of the twelve non-frontal "
           "channels and the SNR and artifact losses, and it was trained with three unpaired discriminators and one paired one. All variants "
           "share the data, the folds and the test recordings (@T:ablation@, @F:rf_ablation@).",
           first=True)
    abrows = []
    for arm, lab in (("mlp2", "Gates from a small perceptron"), ("cnnlstm2", "Generator, no discriminators"), ("gan2_nopair", "+ three unpaired discriminators"),
                     ("gan2", "+ paired discriminator"), ("gan2_noeog", "Same, EOG removed from training")):
        a_ = AB[arm]; abrows.append([lab, f(a_["snr"].mean()), f(a_["clean"], 1, True), f(a_["corr_H"]), f(a_["corr_V"]), f(a_["corr_B"]), f(a_["rest_change"])])
    g3o = {k_: float(np.mean([g_["modes_snrbest"]["none"]["osf_always"][k_] for g_ in r.cvg.values()])) for k_ in ("corr_H", "corr_V", "corr_B", "rest_change")}
    abrows.append([f"{NAME} (full, fold models)", f(fin["none"]), f(ci_f, 1, True)] + [f(g3o[k_]) for k_ in ("corr_H", "corr_V", "corr_B", "rest_change")])
    tab("ablation", "Effect of the training components (five folds, EEG only)",
        ["Variant", "Klados SNR dB", "Clean change %", "OSF |r| horizontal", "OSF |r| vertical", "OSF |r| blink", "OSF rest change"], abrows,
        [2.5, 0.7, 0.7, 0.75, 0.7, 0.7, 0.7], wide=True,
        note=f"Klados: {n_rec} held-out recordings. OSF: seven unseen participants, mean over the five fold models. The last row differs from the others in "
             "architecture, losses and training length.")
    P.para(f"*Discriminators.* Adding the unpaired discriminators raises the held-out SNR from {f(ABG['cnnlstm2'])} to {f(ABG['gan2_nopair'])} dB. With the paired "
           f"one included, the gain over the generator without discriminators is {f(ABG['gan2'] - ABG['cnnlstm2'])} dB, on {ABW} of {n_rec} recordings (p = {sci(ABP)}). On OSF the "
           f"unpaired discriminators alone leave more blink activity ({f(ABO['gan2_nopair']['corr_B'])}) than no discriminators ({f(ABO['cnnlstm2']['corr_B'])}); with the paired one "
           f"added it is lowest ({f(ABO['gan2']['corr_B'])}). Horizontal and vertical residuals do not change. Each variant was trained once and the blink residual varies between folds, so this last effect needs "
           "replication. We did not test each temporal scale separately.")
    fig("rf_ablation", "Training components of the generator, five-fold test, EEG only. (a) Klados SNR. (b) Correlation with the EOG left on OSF, "
        "mean over the five fold models.", width=7.0, wide=True)
    P.para(f"*EOG in training.* When the EOG was removed from training, both as an input and as a loss, the generator scored {f(ABG['gan2_noeog'] - ABG['gan2'])} dB higher on Klados but left real eye activity almost "
           f"uncorrected ({f(ABO['gan2_noeog']['corr_H'])}, {f(ABO['gan2_noeog']['corr_V'])} and {f(ABO['gan2_noeog']['corr_B'])}). Simulated mixtures alone do not teach the "
           "network what eye movements look like in real recordings. This is the reason for using the EOG as privileged information.")
    P.para(f"*Learned gates.* A perceptron that sets one gate value per window reaches {f(ABG['mlp2'])} dB. Gates that change at every sample "
           f"reach {f(ABG['cnnlstm2'])} dB with the same modes.")
    P.para(f"*Full model.* {NAME} adds {f(fin['none'] - ABG['gan2'])} dB over the best earlier variant. This step combines several changes and cannot be assigned to one of "
           f"them. On OSF its fold models, trained for only {cv_ep} epochs, leave a blink correlation of {f(g3o['corr_B'])}, more than the {f(ABO['gan2']['corr_B'])} of that "
           f"variant. The final model, trained for {epochs} epochs on all Klados recordings, leaves {f(O('final', 'corr_B'))}. Longer training and more data "
           "may both contribute to this difference.")

    P.h2("Correcting Only When Needed")
    gl = [(g_["modes_snrbest"]["none"]["klados_always"]["snr"] - g_["modes_snrbest"]["none"]["klados_gated"]["snr"]) for _, g_ in sorted(r.cvg.items())]
    wi = int(np.argmax(gl))
    P.para(f"@F:rf_gating@ and @F:rf_detector@ examine the detector. It separates eye trials from rest in unseen participants with an AUROC of "
           f"{f(det['osf_test']['auroc'])}. It passes {pct(1 - det['osf_test']['fire_rate']['rest'])} of resting windows and corrects "
           f"{pct(det['osf_test']['fire_rate']['H'])} of horizontal and {pct(det['osf_test']['fire_rate']['B'])} of blink windows, but only "
           f"{pct(det['osf_test']['fire_rate']['V'])} of vertical ones.", first=True)
    P.para(f"The change to resting EEG falls from {pct(O('final', 'rest_change'))} to {pct(O('final', 'rest_change', tag='gated'))}, and the "
           f"change to clean Klados EEG from {f(ci_f, 1, True)} to {f(ci_g, 1, True)} %. In return, the SNR falls by {f(fin['none'] - K('cv', tag='gated'))} dB, from "
           f"{f(fin['none'])} to {f(K('cv', tag='gated'))} dB, because every missed window keeps its full artifact. The loss is uneven: in one fold the "
           f"detector missed about half of the contaminated windows and {f(gl[wi])} dB were lost, while the other four folds lost {f(np.mean([v for i_, v in enumerate(gl) if i_ != wi]))} dB on average. On "
           f"OSF the residual correlation rises from {f(O('final', 'corr_V'))} to {f(O('final', 'corr_V', tag='gated'))} on vertical trials. Gated mode suits "
           "long recordings in which eye events are rare. For heavily contaminated data the always-on mode is better, and its own gates already "
           "leave most resting windows unchanged.")
    fig("rf_gating", "Residual eye covariance against change to resting EEG on OSF. Filled: every window corrected; open: gated by the detector.", width=3.45)
    fig("rf_detector", "Share of windows that the detector sends to correction. Klados: fold detectors on recordings "
        "they did not see; OSF: final detector, unseen participants.", width=3.45)

    P.h2("EOG Input Modes")
    rows = []
    for md in MODES:
        for tag in ("always", "gated"):
            rows.append([f"{ML[md]}, {tag}", f(K("cv", md=md, tag=tag)),
                         f(r.clean_input("cv", md, tag)[0], 1, True), f(O("final", "corr_H", md, tag)),
                         f(O("final", "corr_V", md, tag)), f(O("final", "corr_B", md, tag)),
                         f(O("final", "rest_change", md, tag))])
    P.para(f"@T:modes@ and @F:rf_modes@ compare the three inputs for one set of weights. The estimated EOG adds {f(fin['est'] - fin['none'])} dB on Klados "
           f"({f(fin['est'])} against {f(fin['none'])} dB) and changes little on OSF. This is expected, since EOGNet derives its estimate from the same EEG that the "
           f"generator already reads. The recorded EOG brings new information and raises the SNR to {f(fin['real'])} dB. Part of this gain is favorable to the "
           f"dataset, because Klados was mixed from these very EOG signals; for the same reason plain regression on the recorded EOG scores {f(K('eog_reg', **F0))} dB "
           f"there, yet it changes resting EEG on OSF by {pct(O('eog_reg', 'rest_change'))}, against {pct(O('final', 'rest_change', 'real'))} for {NAME} with the same input. "
           "A user with EOG electrodes should connect them; a user without them loses accuracy but needs no other model.", first=True)
    tab("modes", f"{NAME} with each EOG mode, always on and gated",
        ["EOG mode", "SNR dB", "Clean %", "H", "V", "B", "Rest"], rows,
        [1.25, 0.5, 0.45, 0.28, 0.28, 0.28, 0.28],
        note="SNR and clean change: Klados, held out. H, V, B: residual correlation on OSF (final model). Rest: relative change to "
             "resting EEG.")
    fig("rf_modes", f"EOG modes of {NAME}: recorded, estimated by EOGNet, and none. "
        "Solid bars: every window corrected; hatched bars: gated by the detector. (a) Held-out Klados SNR (dB). (b) Change to clean "
        "EEG (%). (c)–(e) Residual correlation on OSF for horizontal, vertical and blink trials. (f) Change to "
        "resting EEG on OSF.", width=7.0, wide=True)

    P.h2("Folds, ASR Cutoff and Filter Order")
    FW = r.wh["fold_whole"]
    frows = [[str(i), str(dw[i]), f(kpf[i], 0), f(CVS["none"]["snr_per_fold"][i]),
              f(FW["SF-GAN [none] + ASR k=val back"][i]), f(bdiff[i])] for i in range(len(dw))]
    gaps = [W[f"SF-GAN [none] + ASR k={k} back"]["whole"]["snr"] - W[f"ASR k={k} whole head (all 19 ch)"]["whole"]["snr"]
            for k in (10, 15, 20, 30)]
    P.para(f"The frontal SNR lies between {f(min(CVS['none']['snr_per_fold']))} and {f(max(CVS['none']['snr_per_fold']))} dB in the five folds "
           f"(@T:folds@), so no single fold carries the result. The regional design stays {f(min(gaps), 1)} to {f(max(gaps), 1)} dB above "
           "whole-head ASR at every cutoff from 10 to 30.", first=True)
    tab("folds", "Held-out result of each fold, EEG only",
        ["Fold", "Test windows", "ASR k", "Front SNR dB", "Whole SNR dB", "Back ASR effect dB"], frows,
        [0.45, 0.6, 0.45, 0.65, 0.65, 0.75],
        note="Back ASR effect: whole-head SNR with ASR at the back minus that with the back unchanged.")
    P.para(f"The order of filtering and correction matters. A 0.5 Hz high-pass alone gives {V('hp_order', 'filter_only', 'frontal')} dB at the front. "
           f"Filtering before {NAME} gives {V('hp_order', 'before', 'frontal')} dB and filtering after it gives {V('hp_order', 'after', 'frontal')} dB. "
           f"{NAME} was trained on Klados recordings without this filter, so for such recordings the filter should follow the correction. The OSF recordings were "
           "band-passed before they entered the network, in training and in testing.")

    # ================================================================== VIII. Discussion
    P.h1("Discussion")
    P.para(f"The results support the premise that the head should not be treated uniformly. At the front the artifact must be recognized, "
           f"and {NAME} does this better than methods that delete a component, reject a source or apply a variance threshold. The learned gates "
           "are consistent with this difference. A fixed rule treats the slow mode in the same way in every window. The gates remove it during an eye "
           "event and return it afterward, which is why accuracy improves while the change to clean EEG falls.", first=True)
    P.para("The ablations show that the result depends on the training signals as well as on the architecture. Removing the EOG from training raised "
           "the Klados score and left real eye movements almost uncorrected. The lowest blink residual on real EEG in that series was reached with "
           "the paired discriminator, which had no effect on the Klados score. Evaluations on simulated mixtures alone would have missed both.")
    P.para("Several limits apply. First, the non-frontal stage is the weaker part of the design. With a low cutoff ASR removes blinks from real "
           f"recordings, but it also changes clean EEG and does not raise the SNR on Klados, where ICA + ICLabel scores higher over the whole head ({f(ica_whole)} against "
           f"{f(wh_n['whole']['snr'])} dB). Methods other than ASR may therefore serve these channels better in some recordings. Second, vertical eye movements "
           f"are only partly corrected, with a residual correlation of {f(O('final', 'corr_V'))}. Third, the deep models we compare with were not retrained, and every "
           "model of ours was trained with a single random seed. Fourth, the OSF test covers seven participants from one laboratory. Fifth, the "
           f"method targets eye activity; {NAME} was not trained on muscle or movement artifacts.")

    # ================================================================== IX. Conclusion
    P.h1("Conclusion")
    P.para(f"This paper presented a region-specific method for removing eye artifacts from EEG without an EOG at run time. {NAME} corrects the "
           "seven frontal channels by setting sample-wise gates on VMD modes, learned against five discriminators, and ASR corrects the "
           f"twelve non-frontal channels. On {n_rec} held-out Klados recordings {NAME} reaches {f(fin['none'])} dB, {f(gain(LAST_DL))} dB above EEGOAR-Net, the "
           f"most recent deep model tested, and {f(gain(best_bl))} dB above the best existing method, while changing clean EEG by {f(ci_f, 1, True)} %. In seven "
           f"unseen people it lowers the correlation with blinks from {f(O('raw', 'corr_B'))} to {f(O('final', 'corr_B'))}. The regional design "
           f"improves whole-head ASR from {f(wh_asr['whole']['snr'])} to {f(wh_n['whole']['snr'])} dB, while ICA, which left blinks in place on real recordings, reaches {f(ica_whole)} dB. In an ablation, using the EOG "
           f"during training lowered the residual blink correlation on real EEG from {f(ABO['gan2_noeog']['corr_B'])} to {f(ABO['gan2']['corr_B'])}, although it did not help on simulated data. Better correction of vertical movements and of the non-frontal channels remains open.", first=True)
    P.h1("Code and Data Availability")
    P.para("Code, result files and figure sources are available at https://github.com/saltypal/Lateral-eye-Artifact-removal. Klados and "
           f"OSF are public datasets {c('klados', 'kobler')}.", first=True)

    P.references([REFS[k] for k in ORDER], **({"keys": ORDER} if style == "latex" else {}))
    cp = P.doc.core_properties                      # document properties shown by Word (File > Info)
    cp.title = "Regional Approach for EOG Artifact Removal"
    cp.author = "Satya Srinivas Paladugu; K. V. Jahnvi Shashi; Sunita R; Manju Khanna"
    cp.last_modified_by = "Satya Srinivas Paladugu"
    cp.subject = "EEG eye artifact removal: SuperFrontal-GAN on frontal channels and ASR on the rest of the head"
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
    ap.add_argument("--style", choices=["access", "classic", "latex"], default="latex")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    a.out = a.out or str(HERE / ('overleaf' if a.style == 'latex' else 'Regional_Lateral_Eye_IEEE.docx' if a.style == 'access' else 'Regional_Lateral_Eye_IEEE_Classic.docx'))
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
