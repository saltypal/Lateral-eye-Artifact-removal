# Regional VMD (frontal) + ASR (posterior) ocular removal: literature review

Date: 2026-12-13. Method: web search (standard mode) plus page fetches. Sources were read at abstract or snippet level unless noted "full text read". Items marked **[unverified]** were not confirmed against the primary paper. "Not found" means the searches did not surface it, not that it does not exist. Numbers are quoted only where a page stated them.

Design context: no EOG at inference; EOG allowed only for training/calibration; VMD on Fp1, Fp2, F3, F4, F7, F8, Fz; ASR on the other channels; goal is a robust EEG-only substitute for the previous "per-mode correlation with HEOG/VEOG" mode selector.

---

## Q1. Frontal EEG as a "virtual EOG" reference, and the circularity problem

**Key findings**
- When no EOG channel exists, regression-type methods commonly fall back on frontal, prefrontal or anterofrontal EEG channels as the blink/artifact template. A 2024 review states this and notes the templates are subject-specific (Bioengineering review, PMC11505294).
- ARMBR (Alkhoury et al., J Neural Eng 2025, 22(3):036048, DOI 10.1088/1741-2552/ade566; full text read) is the best recent example. It averages Fp1 and Fp2 into one blink reference, binarises it with an automatically chosen threshold, and regresses it against all channels. Threshold selection maximises the ratio of 1-8 Hz to 8-40 Hz power in the estimated blink component. No EOG is needed. On semi-synthetic data it beat MNE SSP and MNE regression and was comparable to ASR and ICA+ICLabel. On real data it was similar to ICA+ICLabel, and the authors say ASR often failed to remove blinks. It was tested only on blinks, not on saccades. The authors say a derivative-based reference could target saccades but did not evaluate it. They also note that using Fp1/Fp2 as references costs rank.
- Circularity: the Kass-group comparison of regression and component methods (Wallstrom, Kass, et al. 2004, Int J Psychophysiol; URL https://www.stat.cmu.edu/~kass/papers/artifacts.pdf) states that brain activity also contaminates the EOG, so subtracting EOG removes neural signal. That problem is worse when the "EOG" is itself frontal EEG, because the reference then contains the neural activity you want to keep, and anterior brain activity is removed from every channel in proportion to its propagation weight. Low-pass filtering the reference is the usual mitigation, but it also removes high-frequency ocular content, which matters for the saccadic spike potential (Q6).
- Croft & Barry 2000 (Neurophysiol Clin 30(1):5-19, "Removal of ocular artifact from the EEG: a review") is the standard review of EOG correction. I found only its abstract. The claim that it covers bidirectional contamination in detail is **[unverified]**.
- Plochl et al. 2012 (Front Hum Neurosci 6:278, DOI 10.3389/fnhum.2012.00278) argue that one regression coefficient per channel inevitably over- or under-corrects, because eye-movement artifact has several independent sources (corneo-retinal dipole, saccadic spike potential, eyelid movement).
- A head-to-head validation of "F7-F8 / Fp1-Fp2 bipolar virtual-EOG regression vs true-EOG regression" for horizontal saccades was **not found**.

**Best papers**
1. Alkhoury et al. 2025, ARMBR, J Neural Eng, DOI 10.1088/1741-2552/ade566.
2. Wallstrom/Kass et al. 2004 (regression vs component methods), https://www.stat.cmu.edu/~kass/papers/artifacts.pdf.
3. Plochl, Ossandon, Konig 2012, DOI 10.3389/fnhum.2012.00278.
4. Croft & Barry 2000, Neurophysiol Clin 30:5-19 (abstract only).

**Implication for our design:** a virtual EOG (F7-F8 for horizontal, Fp1/Fp2 mean for vertical) is acceptable as a detector or as a mode-ranking feature, but the subtracted quantity should be the VMD ocular modes, not a regression on the raw virtual reference. Fit any regression weights on the EOG-calibrated training data and freeze them.

---

## Q2. EOG at training/calibration only; EOG-free at test time

**Key findings**
- SGEYESUB (Kobler, Sburlea, Lopes-Dias, Schwarz, Hirata, Muller-Putz; NeuroImage 218:117000, Sept 2020) is the strongest classical example. The abstract states calibration needs roughly 5 min of data, after which correction is a single matrix multiplication. It compares against 4 methods on M/EEG of 69 participants and reports the best trade-off between artifact correction and brain preservation. Residual correlations between corrected channels and eye artifacts were below 0.1. The CRD and eyelid artifacts are stable for at least 1-1.5 h. Code: https://github.com/rkobler/eyeartifactcorrection. At test time it needs no EOG, because EOG is used only during calibration to estimate the subspace. (Source: DOAJ record and search snippets; the DOAJ page returned 403 on fetch, so these details are from snippets **[partially unverified]**.)
- EEGOAR-Net (Marcos-Martinez et al., Univ. Valladolid repository, uvadoc handle 10324/78224): a U-Net trained with SGEYESUB as the reference corrector, with channel masking for montage independence. It reports EEG-EOG correlations reduced to chance across most regions, comparable to SGEYESUB without calibration or EOG channels. The venue (publisher listed as Elsevier) was not confirmed, so cite it by the repository handle until checked. This is the cleanest "EOG knowledge transferred into an EOG-free network" template: the teacher uses EOG, the student does not. It matches the project's teacher-to-GAN-student scope.
- Mashhadi et al. 2020 (arXiv 2009.08809, "Deep learning denoising for EOG artifacts removal from EEG signals") trains on EEG vs clean eyes-closed EEG pairs, so no EOG reference is needed at inference.
- ART (arXiv 2409.07326) builds noisy-clean pairs via ICA as the teacher. I did not confirm its authorship or details **[unverified]**.
- EEGdenoiseNet-style training uses EOG segments only to synthesise contamination; the network sees only EEG at inference.

**Best papers:** Kobler et al. 2020 (NeuroImage 218:117000); Marcos-Martinez et al. (EEGOAR-Net); Mashhadi et al. 2020 (arXiv 2009.08809); Alkhoury 2025 (ARMBR, as an automatic-reference variant).

**Implication:** use EOG only to build a teacher (SGEYESUB-like frozen spatial filter, or the old EOG-correlated VMD selection) and to train a small EEG-only mode classifier or student. Evaluate the student against HEOG/VEOG on held-out data.

---

## Q3. Decomposition methods: selecting ocular components

**Key findings**
- VMD/EMD/EEMD/wavelet/SSA methods typically select by correlation with EOG, or by entropy or kurtosis. Examples found:
  - VMD+SOBI single-channel (Sensors 2022, PMC9460664) claims better EOG/EMG removal than EEMD-SOBI on semi-simulated data and says VMD handles mode mixing better than EMD. Its selection rule was not read in detail **[unverified]**.
  - Multi-scale sample entropy first flags EOG-contaminated channels, then VMD identifies artifact modes (cited in the same search; paper not individually identified **[unverified]**).
  - GA-optimised VMD + SOBI for ocular artifacts in sleep-apnea EEG (Sensors 2024, 24(5):1642, DOI 10.3390/s24051642) **[snippet only]**.
  - Ruhi & Hu (IEEE NER 2013) and Ruhi (IEEE JBHI 2015): sample entropy / modified multiscale entropy plus kurtosis to identify blink ICs without EOG, then wavelet clean-up. Not verified as EOG-free beyond the abstract-level description.
  - Mannan et al. 2016 hybrid ICA-regression (PMC4853904): composite multiscale entropy and kurtosis flag ocular ICs, but the regression step uses VEOG/HEOG, so it is not EOG-free.
  - Fractal dimension of ICs for blink minimisation (ICEE 2012, civilica.com/doc/154410): only a record found; details unverified.
- Hybrid eye-tracker + ICA (Plochl 2012) is a reference-based selector that separates saccade-related from blink-related components; useful as a teacher, not available at inference.
- Oracle upper-bound study (Shaikh, Kalra, Lowe, Niazi; Sensors 26(9):2581, April 2026, DOI 10.3390/s26092581; full text partly read): shows how much clean EEG a single-channel VMD/SSA/DWT/CEEMDAN decomposition could recover if the modes were selected perfectly. It does not propose a deployable selector. It suggests bandpower ratios, time-frequency concentration and transient morphology as candidate features, and notes that many single-channel VMD studies use fixed or heuristic settings.
- Which criterion works for saccades vs blinks: **no paper found that compares criteria by artifact type.** Physics suggests: blinks are low-frequency, large, with frontal polarity common to Fp1/Fp2 (ARMBR's 1-8 Hz vs 8-40 Hz ratio is such a criterion); horizontal saccades are step-like with opposite sign at left/right lateral sites, so a kurtosis or entropy criterion tuned for blinks is not guaranteed to flag them. A spatial criterion (antisymmetry between F7 and F8) is the natural EEG-only analogue for saccades. This is my inference, not a published result.

**Best papers:** Shaikh et al. 2026; VMD+SOBI 2022 (PMC9460664); Mannan et al. 2016 (PMC4853904); Ruhi 2015.

**Implication:** keep the EOG-correlation rule as a teacher label; derive an EEG-only mode score from (a) low-frequency energy share, (b) F7-F8 antisymmetry or Fp1-Fp2 symmetry across the modes of the frontal group, (c) mode kurtosis/entropy; fit the combination on calibration data against the teacher labels.

---

## Q4. Regional / channel-group handling; frontal-to-posterior decay

**Key findings**
- Gratton, Coles & Donchin 1983 (Electroencephalogr Clin Neurophysiol 55:468-484; PMID 6187540): the propagation factor decreases from frontal to parietal electrodes, is larger for saccades than blinks, and is more consistent within than between sessions. Specific numeric factors were not retrieved.
- Lins, Picton, Berg & Scherg 1993 (Brain Topogr 6:51-63, DOI 10.1007/bf01234127; Part II 6:65-78): scalp topography in terms of propagation factors; blink dipoles radial, saccade dipoles tangential; the source-component correction was most effective. Numeric attenuation values were not retrieved.
- Secondary source: EOG amplitude falls with distance, mostly contaminating frontal channels (citing Croft & Barry 2000) **[secondary]**.
- Keren et al. 2010: the spike potential is largest near the eyes and decreases toward posterior sites.
- Frontal-only correction followed by a different method elsewhere (the exact regional hybrid) was **not found** as a published design. Closest: low-density EEG studies using ASR with few channels (see Q5).
- A numeric posterior propagation factor for lateral saccades was **not found** in my searches. It can be measured from your own EOG-calibrated data.

**Best papers:** Gratton 1983; Lins 1993 I and II; Keren 2010; Plochl 2012.

**Implication:** the premise (strong frontal, weaker posterior) is well supported. Posterior channels still get a non-zero share, particularly for saccades, so ASR at posterior sites must be checked for residual HEOG correlation, and the frontal VMD stage should not be the only ocular handling.

---

## Q5. ASR on ocular artifacts

**Key findings**
- Mullen et al. 2015 (IEEE TBME 62(11):2553-2567, DOI 10.1109/TBME.2015.2481482): original ASR description. It reconstructs high-variance short-window PCA components from a calibration (clean) covariance model.
- Chang, Hsu, Pion-Tonachini, Jung 2020 (IEEE TBME 67(4):1114-1121, DOI 10.1109/TBME.2019.2930186): ASR removes more eye and muscle components than brain components; some eye and muscle components remain, with reduced power; the recommended cutoff is 20-30. A secondary source cites 10-100 as a workable range; a cutoff near 10 may remove brain signal and 100 only removes the largest artifacts **[secondary]**.
- ARMBR paper (above) reports ASR often failed to remove blinks in real data (author statement).
- A 2022 IEEE Sensors study and a Politecnico di Torino comparison report ASR remains effective down to about four channels, but parameters were validated on high-density EEG. The ASR developer notes (EEGLAB list, 2014) that MaxDimensions (default 0.66 of channels) caps the removable subspace, which matters when only a subset of channels is passed in.
- Slow eye movements/saccades: ASR flags windows by variance relative to calibration; slow or low-amplitude lateral drifts may not exceed the threshold. I found **no paper that quantifies ASR failure on saccades**, so this is a hypothesis to test.
- ASR on a subset of channels (posterior only): **not found**. Note the subspace estimate then loses the frontal channels that carry the strongest ocular signal, so the ocular component may be poorly represented and could leak.

**Best papers:** Chang 2020; Mullen 2015; ARMBR 2025 (negative evidence on blinks); Politecnico di Torino low-density ASR work (2022 IEEE Sensors).

**Implication:** use ASR cutoff around 20 as a starting point, pick calibration data that contains saccades in the reference-clean segment or exclude them explicitly, and measure posterior residual HEOG correlation, not only RMSE. Treat ASR-on-posterior as untested and run an ablation: ASR on all channels vs posterior only.

---

## Q6. Horizontal saccade artifact characteristics

**Key findings**
- Three sources (Plochl 2012): corneo-retinal dipole rotation (sustained step-like shift), saccadic spike potential (extraocular muscle, at saccade onset), eyelid movement (mostly vertical/upward saccades and blinks).
- Keren, Yuval-Greenberg & Deouell 2010 (NeuroImage 49(3):2248-2263): spike potential is a brief biphasic deflection of about 22 ms at saccade onset with energy mostly in about 20-90 Hz; amplitude larger near the eyes, falls toward posterior; the topography depends almost entirely on saccade direction; changing the reference changes amplitude and sign but does not remove it; filtering, reference choice and rejection all have limits; a tailored ICA is proposed. Kovach et al. 2011 (NeuroImage) found saccadic spikes in intracranial recordings; ICA and bipolar re-referencing reduced contamination.
- Amplitude vs saccade size: sources disagree (one says spike amplitude scales with saccade size; Keren reports larger saccades give higher spike amplitudes on average; another snippet says only marginal dependence of the presaccadic spike on amplitude/direction). Corneo-retinal step amplitude scales roughly with saccade size by physiology, but I have no verified citation for the slope.
- Polarity: left/right saccades give opposite polarity at lateral frontal sites (standard; supported by a snippet saying EOG artefacts reverse polarity across contralateral directions). An explicit F7/F8 reversal citation was **not found**; the standard Lins 1993 topography is the likely source **[unverified]**.
- Frequency content of the corneo-retinal step itself: not found. A step has broadband content dominated by low frequencies.

**What the method must handle:** (1) a low-frequency step with sign by direction, (2) a 20-90 Hz spike at onset that survives low-pass filtering of the reference and band-limited VMD modes, (3) posterior leakage, (4) different weights for saccades than blinks.

**Best papers:** Keren 2010; Plochl 2012; Lins 1993; Kovach 2011 (NeuroImage; IEEE-style details unverified); Yuval-Greenberg 2008 (Neuron).

**Implication:** a frontal VMD with K large enough to isolate a high-frequency mode (20-90 Hz) is needed or the spike will be left in; do not low-pass the reference for mode selection without a separate high-frequency check.

---

## Q7. Evaluation practice and pitfalls

**Key findings**
- Klados & Bamidis 2016 (Data in Brief 8; published online 2016-06-29, DOI 10.1016/j.dib.2016.06.032; PMID 27508255): semi-simulated EEG/EOG dataset, 27 subjects, eyes-closed EEG, artifact model Contaminated = Pure + a*VEOG + b*HEOG (Elbert et al. 1985). The ground truth is the pure EEG. (Note: this is a Data in Brief paper, not BSPC.)
- EEGdenoiseNet (Zhang et al., J Neural Eng 2021, arXiv 2009.11662): 4514 clean EEG, 3400 EOG, 5598 EMG segments, additive synthesis.
- Pitfalls: (a) both benchmarks are additive linear mixtures with a single scalar gain, which is more stationary and linear than real volume-conducted artifact (stated as a limitation by Shaikh et al. 2026); (b) an arXiv preprint (2606.08594) reports reconstruction-optimised denoising degraded CSP+LDA motor-imagery classification in all nine configurations, so downstream validation is needed **[snippet only]**; (c) a metric-audit preprint (arXiv 2611.21781, "Beyond Reconstruction") found some metrics are unchanged when the reference is replaced by a wrong RMS-matched one **[snippet only]**; (d) eyes-closed baselines lack the alpha reactivity and eye-movement context of real task data; (e) neither benchmark contains lateral saccades with the spike potential, since EEGdenoiseNet EOG segments are generic and Klados is eyes-closed with regression-derived gains (my reading; confirm).
- Real-data metrics used in the literature: residual correlation of corrected channels with the artifact (SGEYESUB reports below 0.1), blink-epoch correlation (ARMBR), downstream classification (preprint above), ERP/alpha preservation (Plochl 2012 used preservation of neural signal and comparison with experts). A study using fractal dimension or entropy as preservation evidence was **not found** (only FD as an IC selector).
- Eye-movement decodability as a residual-leak test: not found as an established metric; it is a sensible adversarial check (train a classifier to predict saccade direction from cleaned EEG; chance level means no leakage), but saccade-related decodability from cleaned EEG may also reflect true neural/oculomotor signal.

**Best papers:** Klados & Bamidis 2016; Zhang et al. 2021 (EEGdenoiseNet); Kobler 2020 (real-data evaluation); Alkhoury 2025; the 2026 arXiv audit preprints (need verification).

**Implication:** report (i) semi-simulated metrics only as a sanity check, (ii) residual HEOG/VEOG correlation per region (frontal vs posterior), (iii) alpha/ERP preservation on real data, (iv) direction decodability from cleaned EEG, (v) FD/entropy only as supplementary evidence, not proof.

---

## Q8. VMD parameter selection (K, alpha)

**Key findings**
- Parameter roles: K (number of modes), alpha (bandwidth penalty; larger means narrower modes), tau (dual ascent step) (comparison in PMC7199290 and the anesthesia paper). Original VMD: Dragomiretskiy & Zosso 2014 (IEEE TSP 62(3):531-544), not searched here.
- Published criteria: grey wolf optimiser with envelope entropy as fitness for K and alpha on anaesthesia EEG (PMC11398215); a GA for ocular removal (Sensors 2024, 24(5):1642); inspection sweeps of centre frequencies and energy (MVMD study with K swept 6-12, K=10, alpha=1000); alpha 2000 chosen for alpha-rhythm targeting in one comparison (data-dependent); successive VMD to avoid specifying K.
- Shaikh et al. 2026: oracle error improves with K; small K (<7) is poor; K around 11-13 is a practical compromise for EOG; alpha not tuned.
- Centre-frequency convergence, energy loss and mode-mixing indices as criteria: the general idea is standard in the VMD literature, but I did not retrieve a specific EEG-artifact paper that compares them.
- A principled criterion tied to our goal: not found as such. My suggestion (inference): choose K as the smallest value at which the highest-centre-frequency mode no longer shifts and reconstruction error is below a set tolerance (so the 20-90 Hz spike has its own mode), and choose alpha so that the ocular mode(s) on EOG-calibrated training data maximise teacher-mode separation without splitting the low-frequency step across modes. Fix K and alpha per channel group from calibration; do not re-optimise at inference.

**Best papers:** Shaikh 2026; GA-VMD Sensors 2024; anesthesia GWO paper (PMC11398215); PMC7199290 comparison; VMD+SOBI 2022.

**Implication:** treat K/alpha as hyperparameters fit on calibration/training with the EOG-correlation teacher, report sensitivity (K 8-16, alpha 500-3000), then freeze.

---

## Ranked design lessons

1. **Use EOG as a teacher, not an input.** SGEYESUB and EEGOAR-Net show the pattern: fit on EOG-calibrated data, freeze, run EEG-only. Convert the old per-mode EOG correlation into labels for an EEG-only mode scorer.
2. **Do not regress on an EEG-derived reference.** The circularity (brain signal in the reference) removes frontal neural activity from all channels. Remove ocular VMD modes instead, or apply frozen weights learnt from true EOG.
3. **Handle the saccadic spike separately.** It is 20-90 Hz, direction-dependent and not removed by reference choice or low-pass; ensure the VMD has a high-frequency mode and that your mode scorer does not use only low-frequency/blink criteria.
4. **Validate the regional split on posterior leakage.** Ocular propagation decays frontal-to-posterior and is larger for saccades than blinks, but is not zero; ASR on the remaining channels is untested for saccades, so ablate ASR (all vs posterior channels, cutoff about 20) and report residual HEOG correlation by region.
5. **Evaluate beyond semi-simulated data.** Klados and EEGdenoiseNet are additive and lack lateral saccade structure; add residual-EOG correlation by region, alpha/ERP preservation, and direction decodability, and fix K/alpha by an explicit, reported criterion.

## Unverified / not found
- Numeric propagation factors posterior vs frontal for saccades: not found.
- Published frontal-VMD plus posterior-ASR hybrid: not found.
- ASR quantified failure on saccades; ASR on channel subsets: not found.
- Head-to-head F7-F8 virtual EOG vs real HEOG regression: not found.
- Saccade-specific vs blink-specific component-selection comparison: not found.
- Items flagged [unverified]/[snippet only] above need checking before citing.

---

## Verification pass (13 Dec 2026, later)
- **Verified in PubMed (PMID):**
  - Kobler 2020 SGEYESUB, 32497788
  - Keren 2010, 19874901
  - Plöchl 2012, 23087632
  - Dimigen 2020 OPTICAT, 31689537
  - Chang 2020 ASR, 31329105
  - Alkhoury 2025 ARMBR, 40527334
  - Gratton 1983, 6187540
  - Klados 2016, 27508255
- **EEGOAR-Net venue confirmed:** Marcos-Martínez, Pérez-Velasco, Martínez-Cagigal, Santamaría-Vázquez, Hornero, *Biomed Signal Process Control* 110 (2025) 108147 (UVaDOC handle 10324/78224).
- **Both arXiv preprints exist:**
  - 2606.08594, "How Much Capacity Does EEG Denoising Need?": CSP+LDA about 4.7 points below raw after denoising.
  - 2611.21781, "Beyond Reconstruction" (TriX-EEG): splits removal into residual artifact, artifact-gain error and clean attenuation.
- **New framing:** Learning Using Privileged Information (Vapnik & Vashist 2009) and its distillation link (Lopez-Paz et al. 2016). EOG at training only is privileged information. No paper applies it to mode-level EEG artifact removal.
- **Still not found:**
  - ASR evaluated on saccades;
  - Higuchi FD used to judge ocular correction (closest is FD in EMG-artifact work).
- **Data facts that change the evaluation** (`experiments/super_frontal_v4/checks/`):
  - Klados HEOG weights are left/right symmetric (F7 = F8 = +0.22); real OSF has opposite F7/F8 signs in 8/8 sessions.
  - Klados recordings come in subject pairs.
