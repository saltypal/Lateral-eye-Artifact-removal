"""Template for adding your own ASR variant to the whole-head comparison (wholehead_v3.py --method).

Copy this file, rename it (e.g. my_asr.py) and change ONLY the body of clean().

Contract (do not break it, or the numbers are wrong):
  input  x  : numpy float32 array, shape (19, T), ONE whole Klados recording, in microvolts (uV),
              channel order = common_v1g.NAMES19 (FP1 FP2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 FZ CZ PZ)
  input  fs : sampling rate in Hz (200)
  output    : numpy array, same shape (19, T), same channel order, still in uV
Rules:
  - Never read the clean (pure) EEG or the EOG inside clean(). The script calls clean() on the contaminated
    recording AND separately on the pure recording (to measure how much clean EEG your method damages).
  - Return all 19 channels. The script decides which channels to keep (all 19, or only the 12 non-frontal ones).
  - Deterministic: fix any random seed inside.

Run:
  python wholehead_v3.py --prep PREP --klados KLADOS_DIR --run WEIGHTS_DIR --fold -1 \
      --method "rASR=asr_plugin_example.py:clean" --out wholehead_mine.json
"""
import warnings

import numpy as np

from common_v1g import NAMES19


def clean(x, fs):
    # Example: plain asrpy with cutoff 20 (same as the built-in baseline). Replace with your variant.
    import mne
    from asrpy import ASR
    raw = mne.io.RawArray(x.astype(np.float64) * 1e-6, mne.create_info(NAMES19, fs, "eeg"), verbose=False)
    asr = ASR(sfreq=fs, cutoff=20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        asr.fit(raw)
        return asr.transform(raw).get_data() * 1e6
