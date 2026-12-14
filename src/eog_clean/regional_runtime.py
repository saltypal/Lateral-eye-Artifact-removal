"""Offline/chunk regional inference with an EEG-only public interface.

VMD sees an entire chunk; ASR has window lookahead and is reset per transform.
This interface does not claim causal sample-by-sample streaming behavior.
"""

import numpy as np
from . import eegonly_frontal as frontal
from . import eegonly_asr as asr
from .campaign_contracts import REGIONS


def _eeg(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or x.shape[0] != 19 or x.shape[1] < 32 or not np.isfinite(x).all():
        raise ValueError("Require finite19-channel EEG x at least32 samples")
    return x


class RegionalCleaner:
    """Calibrate regional cleaners and apply a frozen selected configuration.

    Spatial matrices, when supplied, must already be fitted on training data.
    They cannot be estimated from clean reference data through this API.
    """

    def __init__(
        self,
        frontal_config,
        nonfrontal_config,
        *,
        spatial_matrices=None,
        learned_models=None,
        learned_gates=None,
        fs=200,
    ):
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError("Invalid sample rate")
        self.fs = float(fs)
        self.config = {"frontal": frontal_config, "nonfrontal": nonfrontal_config}
        self.matrices = {} if spatial_matrices is None else spatial_matrices
        self.learned_models = {} if learned_models is None else learned_models
        self.learned_gates = {} if learned_gates is None else learned_gates
        self.states = None

    def fit(self, prefix):
        prefix = _eeg(prefix)
        states = {}
        for domain, cfg in self.config.items():
            recipe = cfg.get("recipe", {"family": "identity"})
            family = recipe["family"]
            strength = float(cfg.get("strength", 0.0 if family == "identity" else 1.0))
            if not np.isfinite(strength) or not 0 <= strength <= 1:
                raise ValueError("Strength must be in[0,1]")
            x = prefix[REGIONS[domain]]
            learned_family = family in {"spectral_direct", "mvmd_spectral"}
            detector = (
                frontal.fit(x, dict(family="identity", event_gating=True), self.fs)
                if cfg.get("gated", False) and not learned_family
                else None
            )
            learned_gate = (
                self.learned_gates.get(domain)
                if cfg.get("gated", False) and learned_family
                else None
            )
            if cfg.get("gated", False) and learned_family and not isinstance(learned_gate, dict):
                raise ValueError("Missing frozen training gate for selected learned cleaner")
            if family == "identity":
                model = None
            elif family in {"spectral_direct", "mvmd_spectral"}:
                model = self.learned_models.get(domain)
                if not isinstance(model, dict):
                    raise ValueError("Missing frozen spectral training model")
                if self.fs != 200 or model.get("fs") != self.fs:
                    raise ValueError("Frozen learned cleaner requires matching200 Hz EEG")
            elif family == "spatial_supervised":
                model = np.asarray(self.matrices.get(domain), float)
                if model.shape != (len(x), len(x)) or not np.isfinite(model).all():
                    raise ValueError("Missing or invalid frozen training spatial matrix")
            elif domain == "frontal":
                model = frontal.fit(x, dict(recipe, strength=1.0, event_gating=False), self.fs)
            else:
                model, _ = asr.fit(x, recipe, self.fs)
            states[domain] = dict(
                model=model,
                detector=detector,
                strength=strength,
                family=family,
                recipe=recipe,
                learned_gate=learned_gate,
            )
        self.states = states
        return self

    def _prediction(self, values, state, domain):
        family = state["family"]
        if family in {"spectral_direct", "mvmd_spectral"}:
            from .eegonly_learned import clean

            recipe = {
                k: v
                for k, v in state["recipe"].items()
                if k not in {"penalty", "preservation_weight"}
            }
            return clean(values, state["model"], recipe)
        if family == "spatial_supervised":
            return values - state["model"] @ values, dict(status="ok", frozen_training_matrix=True)
        if domain == "frontal":
            return frontal.transform(values, state["model"])
        return asr.transform(values, state["model"])

    def transform(self, eeg):
        output, details = self.transform_windows(_eeg(eeg)[None])
        return output[0], details

    def _checked_prediction(self, values, state, domain):
        prediction, info = self._prediction(values, state, domain)
        prediction = np.asarray(prediction, dtype=float)
        if prediction.shape != values.shape or not np.isfinite(prediction).all():
            raise RuntimeError("Cleaner output changed waveform shape or contains nonfinite values")
        if info.get("status", "ok") not in ["ok", True]:
            raise RuntimeError("Cleaner failed; output not accepted")
        return prediction, info

    def transform_windows(self, eeg_windows):
        """Match experiment segmentation: frontal per window, ASR contiguous.

        W x19 x T, with consecutive windows from ONE recording. This interface
        is offline; it does not join distinct recordings or claim causal output.
        """
        x = np.asarray(eeg_windows, float)
        if x.ndim != 3 or x.shape[0] < 1:
            raise ValueError("Require consecutive EEG windows W x19 x T")
        for wave in x:
            _eeg(wave)
        if self.states is None:
            raise RuntimeError("Fit an EEG prefix before transform")
        output = x.copy()
        details = {}
        for domain, state in self.states.items():
            rows = REGIONS[domain]
            values = x[:, rows]
            family = state["family"]
            if family == "identity" or state["strength"] == 0:
                details[domain] = [dict(status="identity")]
                continue
            infos = []
            if domain == "nonfrontal" and family in {"standard", "riemannian_windowed"}:
                count, channels, samples = values.shape
                continuous = values.transpose(1, 0, 2).reshape(channels, -1)
                result, info = self._checked_prediction(continuous, state, domain)
                predictions = result.reshape(channels, count, samples).transpose(1, 0, 2)
                infos.append(info)
            else:
                predictions = []
                for wave in values:
                    result, info = self._checked_prediction(wave, state, domain)
                    predictions.append(result)
                    infos.append(info)
                predictions = np.stack(predictions)
            for index, (wave, prediction) in enumerate(zip(values, predictions)):
                if state["learned_gate"] is not None:
                    from .eegonly_learned import weights

                    weight = weights(wave - prediction, state["learned_gate"], fs=self.fs)
                else:
                    weight = (
                        frontal.event_mask(wave, state["detector"])
                        if state["detector"] is not None
                        else np.ones(wave.shape[-1])
                    )
                if (
                    np.shape(weight) != (wave.shape[-1],)
                    or not np.isfinite(weight).all()
                    or np.any((weight < 0) | (weight > 1))
                ):
                    raise RuntimeError("Cleaner gate must contain finite sample weights in [0,1]")
                output[index, rows] = wave + state["strength"] * weight[None] * (prediction - wave)
            details[domain] = infos
        if not np.isfinite(output).all():
            raise RuntimeError("Regional assembly produced nonfinite output")
        return output, dict(
            runtime_inputs=["contaminated EEG"], causal_streaming=False, regions=details
        )
