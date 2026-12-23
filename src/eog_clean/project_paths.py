"""Shared locations for the current report, numerical evidence, and replay.

Saved experiment paths remain stable. Human-facing reports belong in docs;
the recorded waveforms and metric arrays remain in results.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCS_ROOT = PROJECT_ROOT / "docs"
RESULTS_ROOT = PROJECT_ROOT / "results"
CURRENT_RESULTS = RESULTS_ROOT / "current"
REPORT_ROOT = DOCS_ROOT / "reports" / "superfrontal_asr_journal_20261021"
EXPERIMENT_ROOT = RESULTS_ROOT / "documentation" / "superfrontal_asr_journal_20261021"
VALIDATION_ROOT = EXPERIMENT_ROOT / "validation"
REPLAY_ROOT = EXPERIMENT_ROOT / "replay"
