"""Layer 2a: per-wafer sensor pattern extraction and cross-sensor relationship analysis.

For every individual wafer, captures ALL THREE states:
  1. Abnormal sensors (shape, direction, timing, magnitude, z-score)
  2. Normal sensors (explicit ruling-out evidence)
  3. Missing sensors (dead / unobservable channels)
And ALL meaningful cross-sensor relationship states:
  - abnormal_co_movement (both abnormal, overlapping windows)
  - emergent_coupling (normally uncoupled pair moving together)
  - broken_normal_coupling (normally coupled pair diverging)
  - normal_coupling_preserved (normally coupled pair behaving normally)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import warnings

import numpy as np

from .signals import (
    CYCLE_S,
    CYCLES,
    STARTUP_END_CYCLE,
    STEADY_END_CYCLE,
    HealthyBaseline,
    _safe_pair_corr,
    inspect_missingness,
    reduce_to_cycles,
)


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive [start, end] intervals where boolean mask is True."""
    runs: list[tuple[int, int]] = []
    start = None
    for i, val in enumerate(mask):
        if val and start is None:
            start = i
        elif not val and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def _local_baseline_residual(s: np.ndarray, half_window: int = 4) -> np.ndarray:
    """Vectorized residual relative to each cycle's local neighborhood median."""
    if np.isfinite(s).all():
        padded = np.pad(s, (half_window, half_window), mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * half_window + 1)
        return s - np.median(windows, axis=1)
    padded = np.pad(s, (half_window, half_window), constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * half_window + 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        med = np.nanmedian(windows, axis=1)
    return s - med


def _best_step(s: np.ndarray) -> tuple[float, int, float]:
    """Find best split-point step change on steady-state array s (vectorized)."""
    n = len(s)
    fin = np.isfinite(s)
    csum = np.cumsum(np.where(fin, s, 0.0))
    ccnt = np.cumsum(fin.astype(np.float64))
    idx = np.arange(6, n - 6)
    c1 = ccnt[idx - 1]
    c2 = ccnt[-1] - c1
    valid = (c1 >= 4) & (c2 >= 4)
    if not valid.any():
        return 0.0, 0, 0.0
    v_idx = idx[valid]
    diffs = (csum[-1] - csum[v_idx - 1]) / c2[valid] - csum[v_idx - 1] / c1[valid]
    pos = int(np.argmax(np.abs(diffs)))
    signed = float(diffs[pos])
    return signed, int(v_idx[pos]), abs(signed)


def _best_bump(s: np.ndarray, width: int = 6) -> tuple[float, int, float]:
    """Find strongest smooth window excursion vs run median (vectorized)."""
    bw = np.lib.stride_tricks.sliding_window_view(s, width)
    if np.isfinite(s).all():
        w_means = np.mean(bw, axis=1)
        g_med = float(np.median(s))
        diffs = w_means - g_med
        pos = int(np.argmax(np.abs(diffs)))
        signed = float(diffs[pos])
        return signed, pos, abs(signed)
    valid = np.isfinite(bw).sum(axis=1) >= 4
    if not valid.any():
        return 0.0, 0, 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        w_means = np.nanmean(bw, axis=1)
    g_med = float(np.nanmedian(s)) if np.isfinite(s).any() else 0.0
    diffs = np.where(valid, w_means - g_med, 0.0)
    pos = int(np.argmax(np.abs(diffs)))
    signed = float(diffs[pos])
    return signed, pos, abs(signed)


def _drift_stats(s: np.ndarray) -> tuple[float, float, float]:
    """Return (signed_total_drift_z, r_squared, slope_per_cycle)."""
    n = len(s)
    t = np.arange(n, dtype=np.float64)
    fin = np.isfinite(s)
    if fin.sum() < 12:
        return 0.0, 0.0, 0.0
    tf = t[fin]
    yf = s[fin]
    tm = tf - tf.mean()
    ym = yf - yf.mean()
    denom = float(np.sum(tm * tm))
    if denom < 1e-12:
        return 0.0, 0.0, 0.0
    slope = float(np.sum(tm * ym) / denom)
    total = slope * (n - 1)
    y_hat = yf.mean() + slope * tm
    ss_res = float(np.sum((yf - y_hat) ** 2))
    ss_tot = float(np.sum(ym * ym))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return total, max(0.0, r2), slope


@dataclass
class WaferAnalysis:
    """Complete deterministic telemetry analysis of a single wafer."""

    wafer_id: str
    missing_info: dict[str, Any]
    z_res: np.ndarray                        # (100, C)
    delta: np.ndarray                        # (100, C) % or sensor units
    channel_records: list[dict[str, Any]]    # one rich dict per channel
    abnormal_sensors: list[dict[str, Any]]
    normal_sensors: list[dict[str, Any]]
    missing_sensors: list[str]
    relationships: list[dict[str, Any]]      # abnormal / shifted relationships
    preserved_normal_couplings: list[dict[str, Any]]
    unobservable_pairs_count: int
    multivariate_anomaly_score: float
    multivariate_anomaly_flag: bool
    feature_vector: dict[str, float]         # flat deterministic feature dict for model


def analyze_wafer_telemetry(
    run: np.ndarray,
    baseline: HealthyBaseline,
    wafer_id: str = "UNKNOWN",
    precomputed: tuple[np.ndarray, np.ndarray, dict[str, Any]] | None = None,
) -> WaferAnalysis:
    """Analyze a single `(3000, C)` sensor run against a train-only HealthyBaseline."""
    channels = baseline.channels
    n_c = len(channels)
    if precomputed is not None:
        level, raw_level, miss = precomputed
    else:
        miss = inspect_missingness(run, channels)
        level, raw_level, _ = reduce_to_cycles(run, channels)
    dead_mask = miss["dead_mask"]
    z_res, delta = baseline.normalize(level, raw_level)
    z_steady = z_res[STARTUP_END_CYCLE:STEADY_END_CYCLE]   # (89, C)
    d_steady = delta[STARTUP_END_CYCLE:STEADY_END_CYCLE]   # (89, C)

    anom_masks = np.zeros((STEADY_END_CYCLE - STARTUP_END_CYCLE, n_c), dtype=bool)
    channel_records: list[dict[str, Any]] = []
    abnormal_sensors: list[dict[str, Any]] = []
    normal_sensors: list[dict[str, Any]] = []
    summary_vec = baseline.cov_mean.copy()
    feat: dict[str, float] = {}

    for j, ch in enumerate(channels):
        is_h = baseline.is_heater(j)
        unit = "units" if is_h else "%"
        if dead_mask[j]:
            rec = {
                "channel": ch,
                "status": "missing",
                "unit": unit,
                "pattern": "unobservable",
                "reason": "channel completely NaN",
            }
            channel_records.append(rec)
            feat[f"ch_{ch}_is_missing"] = 1.0
            for k in (
                "max_abs_z", "p95_abs_z", "mean_z", "std_z", "abs_drift_z", "drift_r2",
                "step_z", "bump_z", "max_spike_z", "spike_count", "anom_cycles",
                "peak_abs_delta", "is_abnormal", "pat_drift", "pat_step", "pat_bump",
                "pat_spike", "pat_multi_spike",
            ):
                feat[f"ch_{ch}_{k}"] = 0.0
            continue

        s = z_steady[:, j]
        ds = d_steady[:, j]
        th = baseline.channel_thresholds[ch]

        spike_res = _local_baseline_residual(s)
        signed_step, step_k, abs_step = _best_step(s)
        signed_bump, bump_k, abs_bump = _best_bump(s, width=6)
        drift_total, drift_r2, _ = _drift_stats(s)
        abs_drift = abs(drift_total)

        max_abs_z = float(np.nanmax(np.abs(z_res[:STEADY_END_CYCLE, j] if is_h else s)))
        p95_abs_z = float(np.nanpercentile(np.abs(s), 95))
        mean_z = float(np.nanmean(s))
        std_z = float(np.nanstd(s))
        max_spike_z = float(np.nanmax(np.abs(spike_res)))
        summary_vec[j] = p95_abs_z

        # Per-cycle anomaly mask combining absolute deviation and local spike residual.
        # Floor of 2.6 prevents tiny noisy single-cycle jitters from lighting up normal channels.
        abs_gate = max(2.8, min(th["max_abs_z"] * 0.85, 6.0))
        spk_gate = max(2.6, min(th["max_spike_z"] * 0.85, 5.5))
        # Also detect sustained within-wafer step shifts relative to wafer's own early steady state.
        early_ref = float(np.nanmedian(s[:8]))
        s_shifted = s - early_ref
        self_mask = np.abs(s_shifted) > max(2.5, abs_step * 0.55 if abs_step > th["step_z"] else 999.0)
        mask = (np.abs(s) > abs_gate) | (np.abs(spike_res) > spk_gate) | self_mask

        # Spike burst runs using local residual (cleanest for short 6-12 s transients).
        burst_gate = max(2.3, min(th["max_spike_z"] * 0.72, 4.5))
        burst_mask = np.abs(spike_res) > burst_gate
        # Merge bursts separated by <= 1 cycle (6 s) so one spike isn't double-counted.
        merged_mask = burst_mask.copy()
        for t in range(1, len(merged_mask) - 1):
            if burst_mask[t - 1] and burst_mask[t + 1]:
                merged_mask[t] = True
        burst_runs = _contiguous_runs(merged_mask)
        # Filter out trivial 1-cycle bumps unless strong.
        strong_bursts = [
            (a, b) for a, b in burst_runs
            if float(np.nanmax(np.abs(spike_res[a : b + 1]))) >= max(2.8, spk_gate * 0.9)
            or (b - a + 1) >= 2
        ]
        # Note: treat a single global excursion only when it clearly exceeds train envelope.
        anom_ratios = {
            "max_abs": max_abs_z / max(th["max_abs_z"], 1e-6),
            "spike": max_spike_z / max(th["max_spike_z"], 1e-6),
            "step": abs_step / max(th["step_z"], 1e-6),
            "drift": abs_drift / max(th["abs_drift_z"], 1e-6),
            "bump": abs_bump / max(th["bump_z"], 1e-6),
        }
        top_trigger = max(anom_ratios, key=anom_ratios.get)
        top_ratio = anom_ratios[top_trigger]
        # Require exceeding the 99th-percentile healthy envelope (avoids multi-channel FWER blowup).
        is_abnormal = bool(top_ratio >= 1.15)

        # Infer dominant temporal shape.
        if not is_abnormal:
            pattern = "none"
            start_s = None
            end_s = None
            duration_s = 0.0
            direction = "none"
            peak_delta = 0.0
            anom_masks[:, j] = False
        else:
            # Check strong smooth drift FIRST so quantization steps on ramps (e.g. 0.1 heater units)
            # are not mislabeled as `multi_spike`.
            if (
                abs_drift >= th["abs_drift_z"] * 0.95
                and drift_r2 >= 0.60
                and (is_h or anom_ratios["drift"] >= anom_ratios["spike"] * 0.85)
            ):
                pattern = "drift"
                # Estimate onset where cumulative deviation first clears 20% of final drift.
                trend_sign = 1.0 if drift_total >= 0 else -1.0
                prog = (s - float(np.nanmedian(s[:8]))) * trend_sign
                thr = max(1.0, abs_drift * 0.20)
                hits = np.where(prog >= thr)[0]
                a = int(hits[0]) if len(hits) else 0
                start_s = (STARTUP_END_CYCLE + a) * CYCLE_S
                end_s = CYCLES * CYCLE_S
                duration_s = end_s - start_s
                direction = "up" if drift_total >= 0 else "down"
                anom_masks[a:, j] = True
                peak_delta = float(np.nanmedian(ds[-10:]) - np.nanmedian(ds[:10]))
            elif (
                is_h
                and anom_ratios["bump"] >= max(anom_ratios["step"], anom_ratios["drift"]) * 0.95
                and abs_bump >= th["bump_z"] * 0.95
            ):
                pattern = "bump"
                # Expand bump window around bump_k while elevated.
                bsign = 1.0 if signed_bump >= 0 else -1.0
                rest_med = float(np.nanmedian(np.concatenate([s[:bump_k], s[bump_k + 6 :]])))
                elevated = ((s - rest_med) * bsign) >= max(0.8, abs_bump * 0.35)
                runs = _contiguous_runs(elevated)
                chosen = max(runs, key=lambda ab: ab[1] - ab[0], default=(bump_k, bump_k + 5))
                a, b = chosen
                start_s = (STARTUP_END_CYCLE + a) * CYCLE_S
                end_s = (STARTUP_END_CYCLE + b + 1) * CYCLE_S
                duration_s = end_s - start_s
                direction = "up" if signed_bump >= 0 else "down"
                anom_masks[a : b + 1, j] = True
                peak_delta = float(np.nanmax(np.abs(ds[a : b + 1] - rest_med * baseline.steady_scale[j])))
                if ds[a + int(np.nanargmax(np.abs(s[a : b + 1] - rest_med)))] - rest_med < 0:
                    peak_delta = -abs(peak_delta)
            elif len(strong_bursts) >= 2 and anom_ratios["spike"] >= 0.85:
                pattern = "multi_spike"
                first_a, first_b = strong_bursts[0]
                last_a, last_b = strong_bursts[-1]
                start_s = (STARTUP_END_CYCLE + first_a) * CYCLE_S
                end_s = (STARTUP_END_CYCLE + last_b + 1) * CYCLE_S
                duration_s = sum((b - a + 1) for a, b in strong_bursts) * CYCLE_S
                signs = [np.sign(spike_res[a : b + 1][np.argmax(np.abs(spike_res[a : b + 1]))])
                         for a, b in strong_bursts]
                direction = "mixed" if len(set(signs)) > 1 else ("up" if signs[0] > 0 else "down")
                burst_mask_all = np.zeros_like(mask)
                for a, b in strong_bursts:
                    burst_mask_all[a : b + 1] = True
                anom_masks[:, j] = burst_mask_all
                peak_idx = int(np.nanargmax(np.abs(spike_res)))
                peak_delta = float(ds[peak_idx]) - float(np.nanmedian(ds))
            elif (
                anom_ratios["step"] >= anom_ratios["spike"] * 0.85
                and abs_step >= th["step_z"] * 0.95
                and (len(strong_bursts) == 0 or (STEADY_END_CYCLE - STARTUP_END_CYCLE - step_k) >= 6)
            ):
                pattern = "step"
                start_s = (STARTUP_END_CYCLE + step_k) * CYCLE_S
                end_s = CYCLES * CYCLE_S
                duration_s = end_s - start_s
                direction = "up" if signed_step >= 0 else "down"
                anom_masks[step_k:, j] = True
                peak_delta = float(np.nanmedian(ds[step_k:]) - np.nanmedian(ds[:step_k]))
            elif len(strong_bursts) == 1:
                pattern = "spike"
                a, b = strong_bursts[0]
                start_s = (STARTUP_END_CYCLE + a) * CYCLE_S
                end_s = (STARTUP_END_CYCLE + b + 1) * CYCLE_S
                duration_s = (b - a + 1) * CYCLE_S
                seg_sp = spike_res[a : b + 1]
                pk_rel = int(np.nanargmax(np.abs(seg_sp)))
                direction = "up" if seg_sp[pk_rel] >= 0 else "down"
                anom_masks[a : b + 1, j] = True
                peak_delta = float(ds[a + pk_rel] - np.nanmedian(ds))
            elif anom_ratios["bump"] >= 0.95:
                pattern = "bump"
                a, b = bump_k, min(len(s) - 1, bump_k + 5)
                start_s = (STARTUP_END_CYCLE + a) * CYCLE_S
                end_s = (STARTUP_END_CYCLE + b + 1) * CYCLE_S
                duration_s = end_s - start_s
                direction = "up" if signed_bump >= 0 else "down"
                anom_masks[a : b + 1, j] = True
                peak_delta = float(np.nanmean(ds[a : b + 1]) - np.nanmedian(ds))
            else:
                pattern = "spike"
                pk = int(np.nanargmax(np.abs(s)))
                start_s = (STARTUP_END_CYCLE + pk) * CYCLE_S
                end_s = start_s + CYCLE_S
                duration_s = CYCLE_S
                direction = "up" if s[pk] >= 0 else "down"
                anom_masks[pk, j] = True
                peak_delta = float(ds[pk])

        # Fallback: compute a clean delta summary even for normal channels (for ruling-out text).
        nominal_delta = float(np.nanmedian(ds[-10:]) - np.nanmedian(ds[:10])) if np.isfinite(ds).any() else 0.0
        rec = {
            "channel": ch,
            "status": "abnormal" if is_abnormal else "normal",
            "unit": unit,
            "pattern": pattern,
            "direction": direction,
            "start_s": round(float(start_s), 1) if start_s is not None else None,
            "end_s": round(float(end_s), 1) if end_s is not None else None,
            "duration_s": round(float(duration_s), 1),
            "event_count": len(strong_bursts) if is_abnormal and "spike" in pattern else (1 if is_abnormal else 0),
            "peak_delta": round(float(peak_delta if is_abnormal else nominal_delta), 3),
            "max_abs_z": round(max_abs_z, 2),
            "max_spike_z": round(max_spike_z, 2),
            "step_z": round(abs_step, 2),
            "drift_z": round(drift_total, 2),
            "bump_z": round(abs_bump, 2),
            "envelope_ratio": round(float(top_ratio), 2),
            "dominant_trigger": top_trigger,
            "partial_gap_pct": miss["partial_gap_channels"].get(ch, 0.0),
        }
        channel_records.append(rec)
        if is_abnormal:
            abnormal_sensors.append(rec)
        else:
            normal_sensors.append(
                {
                    "channel": ch,
                    "status": "normal",
                    "unit": unit,
                    "max_abs_z": rec["max_abs_z"],
                    "drift_delta": rec["peak_delta"],
                    "envelope_ratio": rec["envelope_ratio"],
                    "note": "within healthy baseline envelope",
                }
            )

        # Populate flat feature dict for interpretable model.
        feat[f"ch_{ch}_is_missing"] = 0.0
        feat[f"ch_{ch}_max_abs_z"] = max_abs_z
        feat[f"ch_{ch}_p95_abs_z"] = p95_abs_z
        feat[f"ch_{ch}_mean_z"] = abs(mean_z)
        feat[f"ch_{ch}_std_z"] = std_z
        feat[f"ch_{ch}_abs_drift_z"] = abs_drift
        feat[f"ch_{ch}_drift_r2"] = drift_r2
        feat[f"ch_{ch}_step_z"] = abs_step
        feat[f"ch_{ch}_bump_z"] = abs_bump
        feat[f"ch_{ch}_max_spike_z"] = max_spike_z
        feat[f"ch_{ch}_spike_count"] = float(len(strong_bursts))
        feat[f"ch_{ch}_anom_cycles"] = float(anom_masks[:, j].sum())
        feat[f"ch_{ch}_peak_abs_delta"] = abs(peak_delta if is_abnormal else nominal_delta)
        feat[f"ch_{ch}_is_abnormal"] = 1.0 if is_abnormal else 0.0
        feat[f"ch_{ch}_pat_drift"] = 1.0 if pattern == "drift" else 0.0
        feat[f"ch_{ch}_pat_step"] = 1.0 if pattern == "step" else 0.0
        feat[f"ch_{ch}_pat_bump"] = 1.0 if pattern == "bump" else 0.0
        feat[f"ch_{ch}_pat_spike"] = 1.0 if pattern == "spike" else 0.0
        feat[f"ch_{ch}_pat_multi_spike"] = 1.0 if pattern == "multi_spike" else 0.0

    # Multivariate Mahalanobis anomaly score (catches joint subtle departures).
    diff = np.nan_to_num(summary_vec - baseline.cov_mean, nan=0.0)
    mahal = float(np.sqrt(max(float(diff @ baseline.cov_inv @ diff), 0.0)))
    feat["global_mahal_score"] = mahal
    feat["global_abnormal_count"] = float(len(abnormal_sensors))
    feat["global_missing_count"] = float(int(dead_mask.sum()))

    # Cross-sensor relationship analysis across all live pairs.
    relationships: list[dict[str, Any]] = []
    preserved_normal: list[dict[str, Any]] = []
    unobservable_pairs = 0
    rec_by_ch = {r["channel"]: r for r in channel_records}

    for i in range(n_c):
        for j in range(i + 1, n_c):
            ci, cj = channels[i], channels[j]
            if dead_mask[i] or dead_mask[j]:
                unobservable_pairs += 1
                feat[f"pair_{ci}__{cj}_corr_shift"] = 0.0
                feat[f"pair_{ci}__{cj}_overlap"] = 0.0
                feat[f"pair_{ci}__{cj}_co_anom"] = 0.0
                continue

            ri, rj = rec_by_ch[ci], rec_by_ch[cj]
            ai = ri["status"] == "abnormal"
            aj = rj["status"] == "abnormal"

            corr_full = _safe_pair_corr(z_steady[:, i], z_steady[:, j])
            if np.isnan(corr_full):
                corr_full = 0.0
            h_mean = float(baseline.healthy_corr_mean[i, j])
            h_std = float(baseline.healthy_corr_std[i, j])

            union_mask = anom_masks[:, i] | anom_masks[:, j]
            inter_mask = anom_masks[:, i] & anom_masks[:, j]
            overlap = float(inter_mask.sum() / union_mask.sum()) if union_mask.any() else 0.0

            # Compute anomaly-window correlation when there is an active anomaly window.
            corr_win = corr_full
            if union_mask.sum() >= 6:
                # Pad window slightly for context so short spikes have variance.
                pad = union_mask.copy()
                for t in np.where(union_mask)[0]:
                    pad[max(0, t - 2) : min(len(pad), t + 3)] = True
                cw = _safe_pair_corr(z_steady[pad, i], z_steady[pad, j])
                if not np.isnan(cw):
                    corr_win = cw

            corr_shift = corr_full - h_mean
            corr_shift_z = abs(corr_shift) / h_std
            normally_coupled = abs(h_mean) >= 0.30

            # Pair features for interpretable model (focused on informative shift & overlap).
            feat[f"pair_{ci}__{cj}_corr_shift"] = abs(corr_win - h_mean) if (ai or aj) else abs(corr_shift)
            feat[f"pair_{ci}__{cj}_overlap"] = overlap
            feat[f"pair_{ci}__{cj}_co_anom"] = 1.0 if (ai and aj) else 0.0

            if ai and aj and (overlap >= 0.25 or abs(corr_win) >= 0.50):
                relationships.append(
                    {
                        "pair": [ci, cj],
                        "relation_state": "abnormal_co_movement",
                        "wafer_corr_full": round(corr_full, 3),
                        "wafer_corr_window": round(corr_win, 3),
                        "healthy_corr_mean": round(h_mean, 3),
                        "corr_shift": round(corr_win - h_mean, 3),
                        "temporal_overlap": round(overlap, 3),
                        "note": (
                            f"both abnormal ({ri['pattern']} & {rj['pattern']}) "
                            f"with {int(round(overlap * 100))}% interval overlap"
                        ),
                    }
                )
            elif (ai or aj) and normally_coupled and abs(corr_win - h_mean) >= 0.45:
                relationships.append(
                    {
                        "pair": [ci, cj],
                        "relation_state": "broken_normal_coupling",
                        "wafer_corr_full": round(corr_full, 3),
                        "wafer_corr_window": round(corr_win, 3),
                        "healthy_corr_mean": round(h_mean, 3),
                        "corr_shift": round(corr_win - h_mean, 3),
                        "temporal_overlap": round(overlap, 3),
                        "note": (
                            f"normally coupled (healthy r={h_mean:+.2f}) but diverged "
                            f"(window r={corr_win:+.2f}) during anomaly"
                        ),
                    }
                )
            elif not normally_coupled and abs(corr_full) >= 0.70 and corr_shift_z >= 2.8:
                relationships.append(
                    {
                        "pair": [ci, cj],
                        "relation_state": "emergent_coupling",
                        "wafer_corr_full": round(corr_full, 3),
                        "wafer_corr_window": round(corr_win, 3),
                        "healthy_corr_mean": round(h_mean, 3),
                        "corr_shift": round(corr_shift, 3),
                        "temporal_overlap": round(overlap, 3),
                        "note": (
                            f"normally weak coupling (healthy r={h_mean:+.2f}) shifted strongly "
                            f"(wafer r={corr_full:+.2f})"
                        ),
                    }
                )
            elif normally_coupled and not ai and not aj and abs(corr_shift) < 0.35:
                preserved_normal.append(
                    {
                        "pair": [ci, cj],
                        "relation_state": "normal_coupling_preserved",
                        "wafer_corr_full": round(corr_full, 3),
                        "healthy_corr_mean": round(h_mean, 3),
                    }
                )

    # Sort relationships so most meaningful shifts appear first.
    state_prio = {
        "abnormal_co_movement": 0,
        "broken_normal_coupling": 1,
        "emergent_coupling": 2,
    }
    relationships.sort(
        key=lambda r: (
            state_prio.get(r["relation_state"], 9),
            -r["temporal_overlap"],
            -abs(r["corr_shift"]),
        )
    )

    return WaferAnalysis(
        wafer_id=wafer_id,
        missing_info=miss,
        z_res=z_res,
        delta=delta,
        channel_records=channel_records,
        abnormal_sensors=abnormal_sensors,
        normal_sensors=normal_sensors,
        missing_sensors=miss["missing_channels"],
        relationships=relationships,
        preserved_normal_couplings=preserved_normal,
        unobservable_pairs_count=unobservable_pairs,
        multivariate_anomaly_score=round(mahal, 3),
        multivariate_anomaly_flag=bool(mahal > baseline.mahal_threshold),
        feature_vector=feat,
    )
