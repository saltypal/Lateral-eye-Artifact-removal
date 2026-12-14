"""Record-macro metrics, explicit validity, and fixed preservation eligibility."""

import numpy as np
from .metrics import paired, preservation, correlations


def evaluate_windows(
    dirty_output, clean_output, target, baseline_cc, status=True, eyes=None, raw=None
):
    rows = []
    channels = []
    for window, (prediction, counterfactual, truth) in enumerate(
        zip(dirty_output, clean_output, target)
    ):
        metric = paired(prediction, truth)
        preserve = preservation(counterfactual, truth)
        cc = float(np.mean(metric["pearson_cc"]))
        paired_covariance = preservation(prediction, truth)["covariance_relative_error"]
        row = dict(
            window=window,
            snr_db=metric["pooled_window_snr_db"],
            dirty_clean_cc=cc,
            **preserve,
            dirty_target_covariance_relative_error=paired_covariance,
            status=bool(status),
        )
        row["defined"] = bool(
            np.isfinite(list(preserve.values())).all()
            and np.isfinite(cc)
            and not np.isnan(row["snr_db"])
            and np.isfinite(metric["pearson_cc"]).all()
        )
        invalid_keys = [
            axis + "_" + branch + "_invalid_count"
            for axis in ["heog", "veog"]
            for branch in ["before", "after"]
        ]
        row.update({key: 0 for key in invalid_keys})
        row["ocular_correlations_evaluated"] = eyes is not None
        if eyes is not None:
            before = correlations(raw[window], eyes[window])
            after = correlations(prediction, eyes[window])
            for axis, name in enumerate(["heog", "veog"]):
                row[name + "_before_invalid_count"] = int(
                    np.count_nonzero(~np.isfinite(before[:, axis]))
                )
                row[name + "_after_invalid_count"] = int(
                    np.count_nonzero(~np.isfinite(after[:, axis]))
                )
        row["ocular_invalid_correlations"] = sum(row[key] for key in invalid_keys)
        row["defined"] = row["defined"] and row["ocular_invalid_correlations"] == 0
        rows.append(row)
        for channel in range(len(truth)):
            entry = dict(
                window=window,
                channel=channel,
                **{k: float(v[channel]) for k, v in metric.items() if np.ndim(v) == 1},
            )
            if eyes is not None:
                for axis, name in enumerate(["heog", "veog"]):
                    entry[name + "_before_cc"] = float(before[channel, axis])
                    entry[name + "_after_cc"] = float(after[channel, axis])
                    entry[name + "_before_cc_valid"] = bool(np.isfinite(before[channel, axis]))
                    entry[name + "_after_cc_valid"] = bool(np.isfinite(after[channel, axis]))
                    entry[name + "_before_abs_cc"] = float(abs(before[channel, axis]))
                    entry[name + "_after_abs_cc"] = float(abs(after[channel, axis]))
            channels.append(entry)
    record = {
        key: float(np.mean([r[key] for r in rows]))
        for key in [
            "snr_db",
            "dirty_clean_cc",
            "relative_change",
            "alpha_error_db",
            "beta_error_db",
            "covariance_relative_error",
            "dirty_target_covariance_relative_error",
        ]
    }
    record.update(
        {
            key: sum(row[key] for row in rows)
            for key in invalid_keys + ["ocular_invalid_correlations"]
        }
    )
    record["ocular_correlations_evaluated"] = eyes is not None
    record["defined"] = all(r["defined"] for r in rows)
    record["status"] = bool(status)
    record["eligible"] = bool(
        status
        and record["defined"]
        and record["relative_change"] <= 0.01
        and record["alpha_error_db"] <= 0.5
        and record["beta_error_db"] <= 0.5
        and record["covariance_relative_error"] <= 0.02
        and np.isfinite(baseline_cc)
        and record["dirty_clean_cc"] >= baseline_cc - 0.005
    )
    record["baseline_cc"] = float(baseline_cc)
    error = np.sum((target - dirty_output) ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        record["record_global_pooled_snr_db"] = float(10 * np.log10(np.sum(target**2) / error))
    return record, rows, channels


def rank_configs(rows):
    """Every record stays in denominator, failure fallback cannot qualify."""
    grouped = {}
    for row in rows:
        grouped.setdefault(row["config_id"], []).append(row)
    ranked = []
    for key, values in grouped.items():
        ranked.append(
            dict(
                config_id=key,
                records=len(values),
                eligible=all(v["eligible"] for v in values),
                failed_records=sum(not v["status"] for v in values),
                defined=all(v["defined"] for v in values),
                snr_db=float(np.mean([v["snr_db"] for v in values])),
                dirty_clean_cc=float(np.mean([v["dirty_clean_cc"] for v in values])),
                runtime_s=float(sum(v["runtime_s"] for v in values)),
            )
        )
    return sorted(
        ranked,
        key=lambda r: (
            -r["snr_db"] if not np.isnan(r["snr_db"]) else np.inf,
            -r["dirty_clean_cc"] if np.isfinite(r["dirty_clean_cc"]) else np.inf,
            r["runtime_s"],
            r["config_id"],
        ),
    )
