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
FIG_ORDER = ["rf_protocol", "rf_regional", "rf_frontal", "rf_vmd_example", "rf_networks", "rf_training", "rf_main",
             "rf_osf", "rf_gating", "rf_sig_osf", "rf_sig_klados", "rf_sig_rest", "rf_regions", "rf_gates"]
TAB_ORDER = ["glossary", "settings", "main", "modes", "wholehead"]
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
    F0 = dict(folds=(0,))
    win = r.av["winner"]; det = r.final_det; eog = r.final_eog
    fin = {md: K("final", md=md) for md in MODES}
    ci_f = r.clean_input("final")[0]
    BL = [("ICA + ICLabel", "ica_iclabel"), ("VME-GMETV", "vme_gmetv"), ("Plain VMD", "vmd_plain"), ("SVMD + FCM", "svmd_fcm")]
    bl_snr = {m: K(m, **F0) for _, m in BL}
    bl_ci = {m: r.clean_input(m)[0] for _, m in BL}
    best_bl = max(bl_snr, key=bl_snr.get); bl_name = {m: n for n, m in BL}
    epochs = r.final_epochs
    stage_ep = [len(g["history"]) for _, g in r.stages]
    s1 = r.stages[0][1]
    W = r.wh["rows"]
    wh_raw, wh_asr = W["raw"], W["ASR k=20 whole head (all 19 ch)"]
    wh_n, wh_e, wh_r = (W[f"SF-GAN [{md}] + ASR k=20 back"] for md in ("none", "est", "real"))
    wh_asr_all = [W[f"ASR k={k} whole head (all 19 ch)"]["whole"]["snr"] for k in (10, 15, 20, 30)]
    wh_ci = r.wh["clean_input_change"]
    net_ms = 1000 * r.wh["seconds"]["sfgan_none_per_window"]; vmd_ms = r.ms("vmd_plain"); sf_ms = net_ms + vmd_ms
    g = r.gates("none")
    pct = lambda v: f(v, 0, True) + " %"  # noqa: E731
    NAME = "SuperFrontalGAN"

    # ================================================================== title block
    abstract = (
        "Eye movements and blinks add large unwanted signals, called artifacts, to EEG recordings. Most methods that "
        "remove them need a separate eye channel (EOG), which many headsets do not have, or they also change the brain "
        "signal. We clean the head in two regions. The seven frontal electrodes, where the eye signal is as large as the "
        f"brain signal, are cleaned by {NAME}, a network that splits each channel into {win['K']} frequency components "
        "and learns how much of each component is eye signal. The other twelve electrodes, where the eye signal is about "
        "17 dB weaker, are cleaned by artifact subspace reconstruction (ASR). The method needs no EOG, and a detector "
        f"leaves windows without an eye artifact unchanged. On the Klados test recordings {NAME} reaches "
        f"{f(fin['none'])} dB SNR without EOG (these recordings were part of its training), against "
        f"{f(min(bl_snr.values()))}–{f(max(bl_snr.values()))} dB for four methods that need no training. Those methods "
        f"change clean EEG by {pct(min(bl_ci.values()))} to {pct(max(bl_ci.values()))}; {NAME} changes it by "
        f"{f(ci_f, 2, True)} %. Over all 19 channels the regional design reaches {f(wh_n['whole']['snr'])} dB, against "
        f"{f(wh_asr['whole']['snr'])} dB for ASR on the whole head. On real EEG from seven people the model never saw, "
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
        f"No damage to clean EEG. A detector switches the correction off for windows without an eye artifact, so clean "
        f"EEG passes unchanged. Without the detector, {NAME} changes clean EEG by {f(ci_f, 2, True)} %; four standard "
        f"methods change it by {pct(min(bl_ci.values()))} to {pct(max(bl_ci.values()))}.",
        f"A regional design that beats ASR on the whole head: {f(wh_n['whole']['snr'])} dB against "
        f"{f(wh_asr['whole']['snr'])} dB over 19 channels, and {f(wh_n['frontal']['snr'])} dB against "
        f"{f(wh_asr['frontal']['snr'])} dB at the front.",
        "A fair comparison: every method runs on the same windows and is scored the same way, for both removal of eye "
        "signal and protection of the EEG.",
    ])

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

    # ================================================================== III. Data
    P.h1("Data and evaluation")
    P.para("We use two public datasets: one with a known clean answer and one with real eye movements. "
           "@F:rf_protocol@ shows how each is used.", first=True)
    fig("rf_protocol", f"Data and evaluation. Klados has a known clean signal; {NAME} saw its test recordings during "
        "training, the other methods did not. The OSF test participants were never seen by any model. The clean-input "
        "test checks that clean EEG passes unchanged.", width=7.0, wide=True)
    P.h2("Klados")
    P.para(f"Klados {c('klados')} has 53 recordings of 19-channel EEG at 200 Hz, 27 s each. The clean EEG and the eye "
           "signals were recorded separately and then mixed, so the clean answer is known. We also make extra mixtures "
           "with stronger sideways eye fields, which the original mixing lacks. Recordings are split into five groups so "
           "that both recordings of one person stay in the same group. We report results on the 11 test recordings of "
           f"the first group. {NAME} was trained on all 53 recordings, so its Klados scores are in-sample (†); the other "
           "methods need no training or never saw these recordings.", first=True)
    P.h2("OSF")
    P.para(f"The OSF dataset {c('kobler')} has real EEG from 27 people who moved their eyes sideways, up and down, "
           "blinked, or rested. It has an EOG but no Fp1 and Fp2. We train on 17 people, tune on 3 and test on 7 that no "
           "model ever saw. Because there is no clean answer, we measure how much the output still follows the EOG.")
    P.h2("Windows and scores")
    P.para("All signals are resampled to 200 Hz, band-pass filtered to 0.5–40 Hz and cut into windows of 1,024 samples "
           "(5.1 s). We score the seven frontal channels. On Klados, SNR = 10 log₁₀(Σs² / Σ(ŝ − s)²), where s is the "
           "clean EEG and ŝ the output. On OSF we report:", first=True)
    P.bullets([
        "H, V and B left: the correlation of the output with the EOG on sideways, vertical and blink trials "
        f"(uncorrected: {f(O('raw', 'corr_H'))}, {f(O('raw', 'corr_V'))}, {f(O('raw', 'corr_B'))}). Lower means more "
        "eye signal was removed.",
        "Rest change: how much resting EEG was changed, RMS(ŝ − x)/RMS(x). Lower means the EEG was better kept.",
        "Clean change: the same measure when clean Klados EEG is fed in. Ideally zero.",
    ])

    # ================================================================== IV. Method
    P.h1("Method")
    P.h2("Regional design")
    P.para("@F:rf_regional@ shows the design. The frontal channels go to SuperFrontalGAN; the other twelve go to ASR. "
           "The frontal network also sees the other channels as context but does not change them.", first=True)
    fig("rf_regional", f"The regional design. Frontal channels are cleaned by {NAME}, the other channels by ASR.",
        width=6.0, wide=True)
    P.h2(NAME)
    P.para(f"@F:rf_frontal@ shows {NAME} at run time. It has four parts.", first=True)
    fig("rf_frontal", f"{NAME} at run time. The EOG input is optional; without it the model runs on EEG alone.",
        width=7.0, wide=True)
    P.para(f"VMD. Each frontal channel is split into K = {win['K']} components, from slow to fast, plus a remainder "
           f"(@F:rf_vmd_example@), computed with vmdpy {c('vmdpy')}. K and the smoothness α are chosen by our autoVMD method on training people only: it "
           "tries each setting and keeps the one whose slow components hold the most eye signal while flagging the least "
           f"resting EEG. It chose K = {win['K']} and α = {win['alpha']}, which captures "
           f"{pct(win['capture'])} of the eye energy.")
    P.equation("min_{u,ω} Σ_{k} α‖∂_{t}[u_{k}^{A}(t) e^{−jω_{k}t}]‖² + ‖x − Σ_{k}u_{k}‖²")
    fig("rf_vmd_example", "VMD (K = 3, α = 500) of one contaminated Fp1 window. Red: input and true artifact; "
        "grey: clean EEG. The slowest component u1 follows the artifact.", width=3.45)
    P.para(f"Generator. A U-Net with a bidirectional LSTM {c('unet', 'lstm')} ({s1['params']:,} parameters) looks at the "
           "components and outputs a gate between 0 (keep) and 1 (remove) for each component at each moment. The "
           "estimated artifact is the gated components, plus a scaled EOG term when an EOG is given, plus a small "
           "bounded correction. The output is the input minus this estimate.")
    P.equation("â = Σ_{k} m_{k}u_{k} + β k e + 0.1 RMS(x) tanh h")
    P.para(f"EOGNet. A second network ({eog['params']:,} parameters) estimates the EOG from the EEG alone, using the "
           f"average of the forehead channels and F8 − F7. On the OSF test people its estimate correlates "
           f"{f(eog['osf_test'][0])} with the real sideways EOG and {f(eog['osf_test'][1])} with the vertical EOG. "
           f"{NAME} can run with the recorded EOG, with this estimate, or with no EOG at all.")
    P.para(f"Detector. A small network ({det['params']:,} parameters) decides whether a window contains an eye artifact. "
           f"It separates eye trials from resting trials with an AUROC of {f(det['osf_test']['auroc'], 3)}. In gated "
           "mode, windows it marks as clean pass through unchanged.")
    fig("rf_networks", "The networks. (a) EOGNet. (b) Generator, shared by the seven frontal channels. (c) Detector. "
        "(d) The five discriminators, used only in training.", width=7.0, wide=True)
    P.h2("Training")
    P.para(f"The generator is trained as a GAN against five discriminators {c('sn', 'melgan')}: three look at the "
           "waveform at different time scales, one at the spectrogram and one at the input and output together. Next to "
           "the adversarial loss, the generator is trained to match the clean Klados signal, to leave clean and resting "
           "EEG unchanged, to keep the α, β and γ rhythms, and to remove the part of OSF trials that follows the EOG "
           f"(@F:rf_training@). The EOG input is randomly set to recorded, estimated or none, so the EEG-only mode is "
           f"trained as much as the others. We use Adam with a cosine learning rate "
           f"{c('sgdr')} and an average of the weights {c('ema')}. In total the GAN was trained for {epochs} epochs, in four stages of "
           + ", ".join(str(e) for e in stage_ep) + " epochs, on Kaggle GPUs. @T:settings@ lists the settings.",
           first=True)
    fig("rf_training", f"Losses and training schedule ({epochs} epochs in total).", width=7.0, wide=True)
    LW = s1["weights"]
    tab("settings", "Training settings", ["Setting", "Value"],
        [["Window", "1,024 samples at 200 Hz"], ["VMD", f"K = {win['K']}, α = {win['alpha']}"],
         ["Batch per step", "16 Klados, 12 OSF eye, 8 OSF rest windows"],
         ["GAN training", f"{epochs} epochs (" + " + ".join(str(e) for e in stage_ep) + ")"],
         ["Optimiser", "Adam, cosine learning rate, EMA 0.998"],
         ["Parameters", f"generator {s1['params']:,}; EOGNet {eog['params']:,}; detector {det['params']:,}"],
         ["Training time", f"{sum(gg['seconds'] for _, gg in r.stages) / 3600:.1f} h on Kaggle GPUs"]],
        [1.2, 2.3])
    P.h2("Back of the head: ASR")
    P.para(f"The twelve other channels are cleaned with ASR (asrpy {c('asrpy')}) at cutoff k = "
           f"{r.wh['k_val']:.0f}, chosen on validation recordings. Here the eye signal is about 17 dB weaker than the "
           "brain signal, and ASR only repairs rare large bursts.", first=True)

    # ================================================================== V. Results
    P.h1("Results")
    P.h2("Comparison with other EEG-only methods")
    def mrow(name, train, m, tag="always", ms="–"):
        fo = {} if m == "final" else F0
        ci = r.clean_input(m, "none", tag, folds=(0,)) if m == "cnn" else r.clean_input(m, "none", tag)
        oo = lambda k: r.osf(m, k, "none", tag, folds=(0,))  # noqa: E731
        return [name, train, f(K(m, tag=tag, **fo)), f(ci[0], 2 if m in ("final", "raw") else 1, True),
                f(oo("corr_H")), f(oo("corr_V")), f(oo("corr_B")), f(oo("rest_change")), ms]
    rows = [mrow("Uncorrected", "–", "raw")]
    rows += [mrow(n, "none", m, ms=f(r.ms(m), 0)) for n, m in BL]
    rows += [mrow("CNN-LSTM", "trained", "cnn"),
             mrow(f"**{NAME}**", "trained †", "final", ms=f"{f(sf_ms, 0)}"),
             mrow(f"{NAME}, gated", "trained †", "final", tag="gated")]
    P.para(f"@T:main@ and @F:rf_main@ compare {NAME} with ICA + ICLabel, VME-GMETV, plain VMD (K = 3, α = 500, slowest "
           f"component removed), SVMD + FCM and a CNN-LSTM, all without EOG. {NAME} reaches {f(fin['none'])} dB "
           f"(in-sample); the best method without training, {bl_name[best_bl]}, reaches {f(bl_snr[best_bl])} dB. The "
           "decomposition methods remove eye signal by deleting whole slow components. This leaves little eye signal "
           f"(sideways: {f(O('vmd_plain', 'corr_H'))} for plain VMD) but changes clean EEG by {pct(bl_ci['vmd_plain'])} "
           f"and resting EEG by {pct(O('vmd_plain', 'rest_change'))}. ICA + ICLabel changes clean EEG by "
           f"{pct(bl_ci['ica_iclabel'])} but leaves most blinks in place ({f(O('ica_iclabel', 'corr_B'))}), because seven "
           f"frontal channels are too few for ICA. {NAME} removes most of the blink signal ({f(O('final', 'corr_B'))} "
           f"left) and changes clean EEG by only {f(ci_f, 2, True)} %. It needs {f(sf_ms, 0)} ms per window on a CPU, "
           f"less than ICA + ICLabel ({f(r.ms('ica_iclabel'), 0)} ms) and SVMD + FCM ({f(r.ms('svmd_fcm'), 0)} ms).",
           first=True)
    tab("main", "EEG-only methods compared (no EOG used)",
        ["Method", "Training", "Klados SNR dB", "Clean chg %", "H left", "V left", "B left", "Rest chg", "ms / window"],
        rows, [1.45, 0.62, 0.62, 0.6, 0.48, 0.48, 0.48, 0.55, 0.62], wide=True,
        note="Klados: 11 test recordings. † in-sample: SuperFrontalGAN was trained on all Klados recordings. OSF: 7 unseen "
             "people. Run times on a CPU; the SuperFrontalGAN time includes VMD.")
    fig("rf_main", "(a) SNR against damage to clean EEG; top left is best. (b) SNR at the front and over the whole head: "
        "ASR on the whole head against the regional design with no, estimated and recorded EOG (†).",
        width=7.0, wide=True)
    P.para("**[Five-fold cross-validation results on all 53 Klados recordings will be added here.]**")

    P.h2("Real eye movements")
    P.para(f"On the seven unseen OSF people (@F:rf_osf@), {NAME} without EOG lowers the sideways correlation from "
           f"{f(O('raw', 'corr_H'))} to {f(O('final', 'corr_H'))}, the vertical one from {f(O('raw', 'corr_V'))} to "
           f"{f(O('final', 'corr_V'))} and the blink one from {f(O('raw', 'corr_B'))} to {f(O('final', 'corr_B'))}. "
           "Vertical movements are the hardest case, because their slow, even field at the forehead looks like slow "
           f"brain activity. The α and β power of resting EEG changes by only {f(O('final', 'rest_ab_db'), 2)} dB.",
           first=True)
    fig("rf_osf", "OSF, seven unseen people, no EOG. (a) Eye signal left on sideways, vertical and blink trials. "
        "(b) Change to resting trials and their remaining link to the EOG.", width=7.0, wide=True)

    P.h2("With and without EOG")
    rows = []
    for md in MODES:
        for tag in ("always", "gated"):
            rows.append([f"{ML[md]}, {tag}", f(K("final", md=md, tag=tag)),
                         f(r.clean_input("final", md, tag)[0], 2, True), f(O("final", "corr_H", md, tag)),
                         f(O("final", "corr_V", md, tag)), f(O("final", "corr_B", md, tag)),
                         f(O("final", "rest_change", md, tag))])
    tab("modes", f"{NAME} with each EOG input, always on and gated",
        ["EOG input", "SNR dB †", "Clean %", "H", "V", "B", "Rest"], rows,
        [1.0, 0.52, 0.45, 0.37, 0.37, 0.37, 0.37],
        note="† in-sample Klados SNR. H, V, B: eye signal left on OSF; Rest: change to resting EEG. Always: every window "
             "is corrected; gated: only windows the detector marks.")
    P.para(f"@T:modes@ shows the same model with each kind of EOG input. A recorded EOG gives {f(fin['real'])} dB, the "
           f"EOG estimated from the EEG gives {f(fin['est'])} dB, and no EOG gives {f(fin['none'])} dB. With the "
           f"detector on, clean EEG is not changed at all, and resting EEG changes by "
           f"{pct(O('final', 'rest_change', tag='gated'))} instead of {pct(O('final', 'rest_change'))}. The cost is "
           f"that missed eye events stay in the signal: the detector catches {pct(det['osf_test']['fire_rate']['H'])} "
           f"of sideways and {pct(det['osf_test']['fire_rate']['B'])} of blink trials, but only "
           f"{pct(det['osf_test']['fire_rate']['V'])} of vertical ones (@F:rf_gating@). Always-on mode suits data with "
           "many eye artifacts; gated mode suits long recordings where clean EEG must stay untouched.", first=True)
    fig("rf_gating", "Removal against change to resting EEG on OSF. Filled: always on; open: gated.", width=3.45)

    P.h2("Signals before and after")
    P.para(f"@F:rf_sig_osf@, @F:rf_sig_klados@ and @F:rf_sig_rest@ show single windows, cleaned by a {NAME} model that "
           "was trained without these recordings and people. On OSF the sideways and blink artifacts are removed on F7 "
           "and F8. On Klados the output follows the clean signal closely, and resting EEG is left almost unchanged.",
           first=True)
    fig("rf_sig_osf", "OSF windows on F7 and F8 for each eye event. Red: input; blue: output without EOG; shaded: where "
        "signal was removed; bottom: the EOG.", width=5.6, wide=True)
    fig("rf_sig_klados", "Klados window on Fp1 and F8. Red: input; grey: clean truth; blue: no EOG; green dashed: "
        "recorded EOG. Bottom: remaining error.", width=7.0, wide=True)
    fig("rf_sig_rest", "Resting EEG before and after: (a) time signal, (b) spectrum, (c) change per person.",
        width=7.0, wide=True)

    P.h2("Whole head")
    keep = [("Uncorrected", "raw"), ("ASR on all 19 channels", "ASR k=20 whole head (all 19 ch)"),
            ("Uncorrected front + ASR back", "raw front + ASR k=20 back"),
            (f"{NAME} front, back unchanged", "SF-GAN [none] + back unchanged"),
            (f"**{NAME} front + ASR back**", "SF-GAN [none] + ASR k=20 back"),
            (f"{NAME} (estimated EOG) + ASR", "SF-GAN [est] + ASR k=20 back"),
            (f"{NAME} (recorded EOG) + ASR", "SF-GAN [real] + ASR k=20 back")]
    regs = ["frontal", "central", "temporal", "parietal", "occipital", "whole"]
    tab("wholehead", "SNR (dB) per region over all 19 channels",
        ["Configuration", "Frontal", "Central", "Temporal", "Parietal", "Occipital", "Whole"],
        [[lab] + [f(W[k][gg]["snr"]) for gg in regs] for lab, k in keep],
        [2.4, 0.62, 0.62, 0.65, 0.65, 0.65, 0.6], wide=True,
        note="Klados test recordings; in-sample (†) for SuperFrontalGAN. ASR cutoff k = 20 throughout.")
    P.para(f"@T:wholehead@ and @F:rf_regions@ compare the regional design with ASR applied to the whole head. ASR on all "
           f"19 channels raises the whole-head SNR from {f(wh_raw['whole']['snr'])} to {f(wh_asr['whole']['snr'])} dB, "
           f"but reaches only {f(wh_asr['frontal']['snr'])} dB at the front, where eye artifacts are too large and too "
           f"frequent for it. With {NAME} at the front and ASR at the back, the front reaches {f(wh_n['frontal']['snr'])} "
           f"dB and the whole head {f(wh_n['whole']['snr'])} dB, without EOG ({f(wh_e['whole']['snr'])} dB with the "
           f"estimated EOG, {f(wh_r['whole']['snr'])} dB with the recorded one). Other ASR cutoffs (k = 10 to 30) keep "
           f"whole-head ASR between {f(min(wh_asr_all))} and {f(max(wh_asr_all))} dB. On clean EEG, ASR changes the "
           f"frontal channels by {pct(wh_ci['ASR k=20 front'])}.", first=True)
    fig("rf_regions", "SNR per scalp region over all 19 channels (†).", width=7.0, wide=True)

    P.h2("What the generator learned")
    P.para(f"@F:rf_gates@ shows the average gate of each component on OSF test windows without EOG. The slowest "
           f"component is removed at {f(g['rest'][0])} on resting windows, {f(g['V'][0])} on vertical, "
           f"{f(g['H'][0])} on sideways and {f(g['B'][0])} on blink windows. The second component opens only for "
           f"blinks ({f(g['B'][1])}), whose sharp edges reach above 4 Hz. The faster components stay closed, so the "
           "brain rhythms above about 8 Hz are left alone.", first=True)
    fig("rf_gates", "Average gate per component on OSF test windows (no EOG). 0 keeps the component, 1 removes it.",
        width=3.45)

    # ================================================================== VI. Discussion
    P.h1("Discussion")
    P.para("Removing eye signal and keeping brain signal pull in opposite directions. A method that returns its input "
           "unchanged keeps all the EEG and removes nothing; a method that deletes the slow components removes the eye "
           f"signal and much of the EEG with it. The decomposition methods sit at that second extreme. {NAME} learns, "
           "from real eye movements and from clean EEG, when and how much to remove, which is why it scores well on "
           f"both. Its Klados scores are in-sample and therefore optimistic. The OSF results come from people the model "
           f"never saw, and there {NAME} removes most of the sideways and blink signal without an EOG.", first=True)

    # ================================================================== VII. Conclusion
    P.h1("Conclusion")
    P.para(f"We clean eye artifacts region by region: {NAME} at the front and ASR at the back. Without any EOG, {NAME} "
           f"reaches {f(fin['none'])} dB on Klados (in-sample) and changes clean EEG by {f(ci_f, 2, True)} %, while four "
           f"standard methods reach at most {f(bl_snr[best_bl])} dB and change clean EEG by "
           f"{pct(min(bl_ci.values()))} to {pct(max(bl_ci.values()))}. The regional design reaches "
           f"{f(wh_n['whole']['snr'])} dB over the whole head, against {f(wh_asr['whole']['snr'])} dB for whole-head "
           f"ASR. On unseen real EEG it lowers the blink correlation from {f(O('raw', 'corr_B'))} to "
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
