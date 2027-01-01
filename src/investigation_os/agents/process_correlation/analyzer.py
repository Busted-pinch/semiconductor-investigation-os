"""Layer 2a: per-wafer telemetry feature extraction, exact timestamps, and pair relations.

STUDY GUIDE — WHAT THIS FILE ADDS & WHY IT IS NEEDED:
- Motive: An ML model (XGBoost) cannot make sense of 30,000 raw sensor ticks directly, and a
  human engineer needs exact timestamps, real sensor readings, and sensor-to-sensor links.
  This file examines one wafer's 89 steady cycles (`60s` to `594s`) and produces BOTH:
    1. `ml_features` (503 math clues for XGBoost):
       - 23 numbers per sensor x 10 sensors = 230 single-sensor clues (biggest jump, slow drift,
         sudden step shift, smooth bump, sharp spike count, spread, etc.). Dead sensors stay `NaN`.
       - 6 numbers per sensor pair x 45 unique pairs = 270 pair-relationship clues (do two sensors
         move up and down together? Did their normal relationship change on this wafer?).
       - 3 whole-wafer summary scores = 503 total clues!
       - WHY "PATTERN-AGNOSTIC" (NO HARDCODED LABELS IN `ml_features`): We feed continuous numbers
         rather than rigid yes/no shape words into XGBoost so even if a brand-new, unnamed fault
         shape appears, the numbers still capture it cleanly!
    2. Exact human-verifiable evidence (`channel_records` & `relationships`):
       - Labels familiar shapes (`drift`, `bump`, `step`, `spike`, `multi_spike`, or `deviation`).
       - Goes BACK to the raw 0.2-second `(3000, 10)` table (`_exact_peak_sample`) to pull the
         exact real sensor value and exact `0.2s` timestamp where the fault peaked — never a
         made-up number or blurry 10-minute average!

Design goals:
- Extracts continuous, pattern-agnostic ML features (`ml_features`) with `NaN` preserved
  for dead/missing sensors so XGBoost handles missingness natively.
- Captures exact `0.2 s` sensor readings (`peak_value`, `peak_s`, `steady_value`) directly
  from the raw `(3000, C)` run — never fabricated or replaced with 10-minute averages.
- Preserves ALL detected anomaly event windows (`events`), not just first/last.
- Analyzes ALL 45 live sensor pairs using pure math (`corr_full`, `corr_window`, `corr_shift`,
  `corr_shift_z`, `overlap`, `spike_corr`) so unusual/unknown relationships are NEVER lost
  even when they do not match a named shape word (`drift`, `step`, `bump`, `spike`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import warnings

import numpy as np

from .signals import (
    CYCLE_S,
    CYCLES,
    GAS_CHANNELS,
    HZ,
    SAMPLES_PER_CYCLE,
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
    """Vectorized residual relative to each cycle's local neighborhood median.

    STUDY GUIDE — WHY THIS CATCHES SHORT SPIKES:
    Compares each 6-second cycle against the middle value of its 9 immediate neighbors
    (4 cycles before, itself, 4 cycles after). If a sensor slowly drifted up, every neighbor
    is also high so the difference is near 0. If a sensor spiked up for just 1 cycle and came
    right back down, it towers above its neighbors — isolating sharp spikes cleanly!
    """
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
    """Find best split-point step change on steady-state array s (vectorized).

    STUDY GUIDE — HOW WE SPOT A SUDDEN PERMANENT SHIFT ("STEP"):
    Tests every possible split moment `k` during the run, comparing the average reading
    BEFORE `k` against the average reading AFTER `k`. If Gas4Flow ran at `300` up to 200s
    and suddenly jumped to `306` from 200s to 600s, the split at 200s produces the biggest
    before-vs-after jump!
    """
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
    """Find strongest smooth window excursion vs run median (vectorized).

    STUDY GUIDE — HOW WE SPOT A TEMPORARY RISE OR DIP ("BUMP"):
    Slides a 6-cycle (36-second) window across the run and checks where that 36-second
    chunk sits furthest above or below the rest of the run's middle level. This catches
    temporary heater dips/rises (`Edge-Loc`) that recover before the run ends.
    """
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
    """Return (signed_total_drift_z, r_squared, slope_per_cycle).

    STUDY GUIDE — HOW WE SPOT A STEADY START-TO-END CLIMB OR DROP ("DRIFT"):
    Fits a straight tilted line from start to finish across the steady cycles.
    - `total`: how far up or down that tilted line moved from start to end.
    - `r2` (0.0 to 1.0): measures how closely the real readings hug that tilted line
      (`1.0` = a perfectly smooth steady ramp; `0.0` = random jagged noise). Requiring
      `r2 >= 0.60` ensures we don't mislabel a single sudden spike as a slow drift!
    """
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


def _exact_peak_sample(
    raw_col: np.ndarray,
    peak_cycle: int,
    cycle_target: float,
    is_gas: bool,
    direction_hint: float,
    ref_value: float | None = None,
) -> tuple[float, float]:
    """Return exact observed finite `(value, timestamp_s)` from the raw 5 Hz sensor column.

    Selects the real observed reading inside `peak_cycle` closest to the cycle's summarized
    level (`cycle_target`), preferring the same side of `ref_value` as `direction_hint` so
    bimodal pulsing channels (e.g. reflected RF power or Pressure) never show a literal sample
    whose delta sign contradicts the cycle-level shift.
    """
    a = peak_cycle * SAMPLES_PER_CYCLE
    b = a + SAMPLES_PER_CYCLE
    seg = raw_col[a:b]
    fin_idx = np.where(np.isfinite(seg))[0]
    if fin_idx.size == 0:
        lo = max(0, (peak_cycle - 1) * SAMPLES_PER_CYCLE)
        hi = min(len(raw_col), (peak_cycle + 2) * SAMPLES_PER_CYCLE)
        adj = raw_col[lo:hi]
        adj_idx = np.where(np.isfinite(adj))[0]
        if adj_idx.size == 0:
            return float("nan"), round(peak_cycle * CYCLE_S, 1)
        cand_vals = adj[adj_idx]
        cand_idx = adj_idx
        if ref_value is not None and np.isfinite(ref_value) and direction_hint != 0.0:
            side = cand_vals > ref_value if direction_hint > 0 else cand_vals < ref_value
            if np.any(side):
                cand_vals = cand_vals[side]
                cand_idx = cand_idx[side]
        rel = int(cand_idx[int(np.argmin(np.abs(cand_vals - cycle_target)))])
        return float(adj[rel]), round((lo + rel) / HZ, 1)

    vals = seg[fin_idx]
    vals_use = vals
    idx_use = fin_idx
    if is_gas:
        on_thr = max(float(np.max(vals)) * 0.5, 1.0)
        on_pos = np.where(vals >= on_thr)[0]
        if on_pos.size > 0:
            vals_use = vals[on_pos]
            idx_use = fin_idx[on_pos]

    if ref_value is not None and np.isfinite(ref_value) and direction_hint != 0.0:
        side = vals_use > ref_value if direction_hint > 0 else vals_use < ref_value
        if np.any(side):
            vals_use = vals_use[side]
            idx_use = idx_use[side]

    pick = int(np.argmin(np.abs(vals_use - cycle_target)))
    rel = int(idx_use[pick])
    return float(seg[rel]), round((a + rel) / HZ, 1)


def _exact_steady_sample(
    raw_col: np.ndarray,
    is_gas: bool,
    steady_target: float,
) -> float:
    """Return an actual observed steady-state reading closest to the wafer's cycle-level median.

    Using the wafer's steady cycle-level target (cycle mean for non-gas, q90 plateau for gas)
    keeps `steady_value` consistent with `baseline_value` even on pulsing channels while
    guaranteeing the returned number is a literal finite reading from the raw `.npz` run.
    """
    lo = STARTUP_END_CYCLE * SAMPLES_PER_CYCLE
    hi = STEADY_END_CYCLE * SAMPLES_PER_CYCLE
    seg = raw_col[lo:hi]
    fin = seg[np.isfinite(seg)]
    if fin.size == 0:
        return float("nan")
    if is_gas:
        on_vals = fin[fin >= max(float(np.max(fin)) * 0.5, 1.0)]
        if on_vals.size > 0:
            target = float(steady_target) if np.isfinite(steady_target) else float(np.percentile(on_vals, 90))
            return float(on_vals[int(np.argmin(np.abs(on_vals - target)))])
    target = float(steady_target) if np.isfinite(steady_target) else float(np.median(fin))
    return float(fin[int(np.argmin(np.abs(fin - target)))])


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
    relationships: list[dict[str, Any]]      # pattern-agnostic unusual/shifted relationships
    preserved_normal_couplings: list[dict[str, Any]]
    pair_lookup: dict[tuple[str, str], dict[str, Any]]  # ALL live pairs for SHAP-driven reporting
    unobservable_pairs_count: int
    multivariate_anomaly_score: float
    multivariate_anomaly_flag: bool
    feature_vector: dict[str, float]         # linear v1 features (zero-filled dead)
    ml_features: dict[str, float]            # pattern-agnostic continuous ML features (NaN-native)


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
    n_steady = STEADY_END_CYCLE - STARTUP_END_CYCLE

    # Separate masks: `anom_masks` for descriptive events; `exc_masks` for pattern-agnostic overlap.
    anom_masks = np.zeros((n_steady, n_c), dtype=bool)
    exc_masks = np.zeros((n_steady, n_c), dtype=bool)
    spike_residuals = np.full((n_steady, n_c), np.nan, dtype=np.float64)

    channel_records: list[dict[str, Any]] = []
    abnormal_sensors: list[dict[str, Any]] = []
    normal_sensors: list[dict[str, Any]] = []
    summary_vec = baseline.cov_mean.copy()
    feat: dict[str, float] = {}
    ml_feat: dict[str, float] = {}
    max_ch_z_overall = 0.0
    n_high_z_ch = 0

    for j, ch in enumerate(channels):
        is_h = baseline.is_heater(j)
        is_gas = ch in GAS_CHANNELS
        unit = "units" if is_h else "%"
        base_steady_ref = float(np.nanmedian(baseline.raw_template[STARTUP_END_CYCLE:STEADY_END_CYCLE, j]))

        if dead_mask[j]:
            rec = {
                "channel": ch,
                "status": "missing",
                "unit": unit,
                "pattern": "unobservable",
                "direction": "none",
                "start_s": None,
                "end_s": None,
                "duration_s": 0.0,
                "events": [],
                "event_count": 0,
                "baseline_value": round(base_steady_ref, 4),
                "peak_value": None,
                "peak_s": None,
                "steady_value": None,
                "peak_delta": None,
                "max_abs_z": 0.0,
                "envelope_ratio": 0.0,
                "reason": "channel completely NaN",
            }
            channel_records.append(rec)
            # Linear v1 features (zero-filled for legacy linear model)
            feat[f"ch_{ch}_is_missing"] = 1.0
            for k in (
                "max_abs_z", "p95_abs_z", "mean_z", "std_z", "abs_drift_z", "drift_r2",
                "step_z", "bump_z", "max_spike_z", "spike_count", "anom_cycles",
                "peak_abs_delta", "is_abnormal", "pat_drift", "pat_step", "pat_bump",
                "pat_spike", "pat_multi_spike",
            ):
                feat[f"ch_{ch}_{k}"] = 0.0
            # NaN-native continuous ML features for XGBoost (never pretends missing == 0!)
            for k in (
                "max_abs_z", "p95_abs_z", "p75_abs_z", "p50_abs_z", "mean_z", "signed_mean_z",
                "std_z", "iqr_z", "abs_drift_z", "drift_r2", "step_z", "bump_z", "bump_3_z",
                "max_spike_z", "p90_spike_z", "spike_count", "spike_count_hi",
                "early_late_diff_z", "var_ratio", "peak_abs_delta", "max_cycle_jump_z",
                "max_signed_z", "min_signed_z",
            ):
                ml_feat[f"ch_{ch}_{k}"] = float("nan")
            continue

        s = z_steady[:, j]
        ds = d_steady[:, j]
        th = baseline.channel_thresholds[ch]

        spike_res = _local_baseline_residual(s)
        spike_residuals[:, j] = spike_res
        signed_step, step_k, abs_step = _best_step(s)
        signed_bump, bump_k, abs_bump = _best_bump(s, width=6)
        _, _, abs_bump_3 = _best_bump(s, width=3)
        drift_total, drift_r2, _ = _drift_stats(s)
        abs_drift = abs(drift_total)

        max_abs_z = float(np.nanmax(np.abs(z_res[:STEADY_END_CYCLE, j] if is_h else s)))
        p95_abs_z = float(np.nanpercentile(np.abs(s), 95))
        p75_abs_z = float(np.nanpercentile(np.abs(s), 75))
        p50_abs_z = float(np.nanpercentile(np.abs(s), 50))
        signed_mean_z = float(np.nanmean(s))
        mean_z = abs(signed_mean_z)
        std_z = float(np.nanstd(s))
        iqr_z = float(np.nanpercentile(s, 75) - np.nanpercentile(s, 25))
        max_spike_z = float(np.nanmax(np.abs(spike_res)))
        p90_spike_z = float(np.nanpercentile(np.abs(spike_res), 90))
        max_signed_z = float(np.nanmax(s))
        min_signed_z = float(np.nanmin(s))
        early_late_diff_z = abs(float(np.nanmedian(s[-10:]) - np.nanmedian(s[:10])))
        cyc_diff = np.abs(np.diff(s))
        max_cycle_jump_z = float(np.nanmax(cyc_diff)) if cyc_diff.size else 0.0
        var_ratio = float(std_z / 1.0)  # s is already standardized against healthy sigma
        summary_vec[j] = p95_abs_z
        max_ch_z_overall = max(max_ch_z_overall, max_abs_z)
        if max_abs_z > max(3.5, th["max_abs_z"] * 0.9):
            n_high_z_ch += 1

        # Pattern-agnostic excursion mask (used for overlap/correlation math across ANY shape).
        exc_masks[:, j] = (np.abs(s) > 2.5) | (np.abs(spike_res) > 2.5)

        # Spike burst runs using local residual (cleanest for short 6-12 s transients).
        spk_gate = max(2.6, min(th["max_spike_z"] * 0.85, 5.5))
        burst_gate = max(2.3, min(th["max_spike_z"] * 0.72, 4.5))
        burst_mask = np.abs(spike_res) > burst_gate
        merged_mask = burst_mask.copy()
        for t in range(1, len(merged_mask) - 1):
            if burst_mask[t - 1] and burst_mask[t + 1]:
                merged_mask[t] = True
        burst_runs = _contiguous_runs(merged_mask)
        strong_bursts = [
            (a, b) for a, b in burst_runs
            if float(np.nanmax(np.abs(spike_res[a : b + 1]))) >= max(2.8, spk_gate * 0.9)
            or (b - a + 1) >= 2
        ]
        # Softer burst count (continuous ML cue, helps separate repeated faint spikes vs single blip).
        hi_bursts = _contiguous_runs(np.abs(spike_res) > max(2.0, burst_gate * 0.7))

        anom_ratios = {
            "max_abs": max_abs_z / max(th["max_abs_z"], 1e-6),
            "spike": max_spike_z / max(th["max_spike_z"], 1e-6),
            "step": abs_step / max(th["step_z"], 1e-6),
            "drift": abs_drift / max(th["abs_drift_z"], 1e-6),
            "bump": abs_bump / max(th["bump_z"], 1e-6),
        }
        top_trigger = max(anom_ratios, key=anom_ratios.get)
        top_ratio = anom_ratios[top_trigger]
        is_abnormal = bool(top_ratio >= 1.15)

        # Descriptive shape labeling + FULL list of event windows.
        events: list[dict[str, float]] = []
        peak_rel_cyc = int(np.nanargmax(np.abs(s)))
        dir_hint = float(s[peak_rel_cyc])

        if not is_abnormal:
            pattern = "none"
            start_s = None
            end_s = None
            duration_s = 0.0
            direction = "none"
            peak_delta = 0.0
            anom_masks[:, j] = False
        else:
            if (
                abs_drift >= th["abs_drift_z"] * 0.95
                and drift_r2 >= 0.60
                and (is_h or anom_ratios["drift"] >= anom_ratios["spike"] * 0.85)
            ):
                pattern = "drift"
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
                events = [{"start_s": round(start_s, 1), "end_s": round(end_s, 1)}]
                peak_rel_cyc = a + int(np.nanargmax(s[a:] * trend_sign))
                dir_hint = trend_sign
                peak_delta = float(np.nanmedian(ds[-10:]) - np.nanmedian(ds[:10]))
            elif (
                is_h
                and anom_ratios["bump"] >= max(anom_ratios["step"], anom_ratios["drift"]) * 0.95
                and abs_bump >= th["bump_z"] * 0.95
            ):
                pattern = "bump"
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
                events = [{"start_s": round(start_s, 1), "end_s": round(end_s, 1)}]
                peak_rel_cyc = a + int(np.nanargmax(np.abs(s[a : b + 1] - rest_med)))
                dir_hint = bsign
                peak_delta = float(np.nanmax(np.abs(ds[a : b + 1] - rest_med * baseline.steady_scale[j])))
                if ds[peak_rel_cyc] - rest_med < 0:
                    peak_delta = -abs(peak_delta)
            elif len(strong_bursts) >= 2 and anom_ratios["spike"] >= 0.85:
                pattern = "multi_spike"
                events = [
                    {
                        "start_s": round((STARTUP_END_CYCLE + a) * CYCLE_S, 1),
                        "end_s": round((STARTUP_END_CYCLE + b + 1) * CYCLE_S, 1),
                    }
                    for a, b in strong_bursts
                ]
                start_s = events[0]["start_s"]
                end_s = events[-1]["end_s"]
                duration_s = sum((b - a + 1) for a, b in strong_bursts) * CYCLE_S
                signs = [
                    np.sign(spike_res[a : b + 1][np.argmax(np.abs(spike_res[a : b + 1]))])
                    for a, b in strong_bursts
                ]
                direction = "mixed" if len(set(signs)) > 1 else ("up" if signs[0] > 0 else "down")
                for a, b in strong_bursts:
                    anom_masks[a : b + 1, j] = True
                peak_rel_cyc = int(np.nanargmax(np.abs(spike_res)))
                dir_hint = float(spike_res[peak_rel_cyc])
                peak_delta = float(ds[peak_rel_cyc]) - float(np.nanmedian(ds))
            elif (
                anom_ratios["step"] >= anom_ratios["spike"] * 0.85
                and abs_step >= th["step_z"] * 0.95
                and (len(strong_bursts) == 0 or (n_steady - step_k) >= 6)
            ):
                pattern = "step"
                start_s = (STARTUP_END_CYCLE + step_k) * CYCLE_S
                end_s = CYCLES * CYCLE_S
                duration_s = end_s - start_s
                direction = "up" if signed_step >= 0 else "down"
                anom_masks[step_k:, j] = True
                events = [{"start_s": round(start_s, 1), "end_s": round(end_s, 1)}]
                ssign = 1.0 if signed_step >= 0 else -1.0
                peak_rel_cyc = step_k + int(np.nanargmax(s[step_k:] * ssign))
                dir_hint = ssign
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
                events = [{"start_s": round(start_s, 1), "end_s": round(end_s, 1)}]
                peak_rel_cyc = a + pk_rel
                dir_hint = float(seg_sp[pk_rel])
                peak_delta = float(ds[peak_rel_cyc] - np.nanmedian(ds))
            elif anom_ratios["bump"] >= 0.95:
                pattern = "bump"
                a, b = bump_k, min(len(s) - 1, bump_k + 5)
                start_s = (STARTUP_END_CYCLE + a) * CYCLE_S
                end_s = (STARTUP_END_CYCLE + b + 1) * CYCLE_S
                duration_s = end_s - start_s
                direction = "up" if signed_bump >= 0 else "down"
                anom_masks[a : b + 1, j] = True
                events = [{"start_s": round(start_s, 1), "end_s": round(end_s, 1)}]
                peak_rel_cyc = a + int(np.nanargmax(np.abs(s[a : b + 1])))
                dir_hint = float(signed_bump)
                peak_delta = float(np.nanmean(ds[a : b + 1]) - np.nanmedian(ds))
            else:
                pattern = "deviation"  # honest pattern-agnostic fallback!
                pk = int(np.nanargmax(np.abs(s)))
                start_s = (STARTUP_END_CYCLE + pk) * CYCLE_S
                end_s = start_s + CYCLE_S
                duration_s = CYCLE_S
                direction = "up" if s[pk] >= 0 else "down"
                anom_masks[pk, j] = True
                events = [{"start_s": round(start_s, 1), "end_s": round(end_s, 1)}]
                peak_rel_cyc = pk
                dir_hint = float(s[pk])
                peak_delta = float(ds[pk])

        # Exact 0.2 s sensor readings directly from the raw (3000, C) array, aligned to the same
        # cycle-level baseline and shift direction used by the detector (display-only; ML untouched).
        wafer_start_ref = float(np.nanmedian(raw_level[:STARTUP_END_CYCLE, j]))
        wafer_steady_ref = float(np.nanmedian(raw_level[STARTUP_END_CYCLE:STEADY_END_CYCLE, j]))
        if not np.isfinite(wafer_start_ref):
            wafer_start_ref = base_steady_ref
        if not np.isfinite(wafer_steady_ref):
            wafer_steady_ref = base_steady_ref

        disp_peak_abs_cyc = STARTUP_END_CYCLE + peak_rel_cyc
        if is_h:
            if is_abnormal and pattern == "bump":
                non_anom = ~anom_masks[:, j]
                steady_raw_col = raw_level[STARTUP_END_CYCLE:STEADY_END_CYCLE, j]
                valid_rest = steady_raw_col[non_anom & np.isfinite(steady_raw_col)]
                peak_cycle_ref = float(np.nanmedian(valid_rest)) if valid_rest.size >= 4 else wafer_start_ref
            else:
                peak_cycle_ref = wafer_start_ref
            disp_base_steady_ref = wafer_start_ref
        else:
            peak_cycle_ref = float(baseline.raw_template[disp_peak_abs_cyc, j])
            disp_base_steady_ref = base_steady_ref

        peak_cycle_target = (
            float(raw_level[disp_peak_abs_cyc, j])
            if np.isfinite(raw_level[disp_peak_abs_cyc, j])
            else peak_cycle_ref
        )

        # If an abnormal cycle sits literally equal to its reference (e.g. a Gas step ending back
        # at 600.0 after a brief burst at 601.5), show the actual deviating cycle instead.
        if is_abnormal and abs(peak_cycle_target - peak_cycle_ref) <= 1e-9:
            steady_raw_col = raw_level[STARTUP_END_CYCLE:STEADY_END_CYCLE, j]
            dev_from_ref = np.abs(steady_raw_col - peak_cycle_ref)
            if np.isfinite(dev_from_ref).any():
                alt_rel = int(np.nanargmax(dev_from_ref))
                if float(dev_from_ref[alt_rel]) > 1e-9:
                    disp_peak_abs_cyc = STARTUP_END_CYCLE + alt_rel
                    if not is_h:
                        peak_cycle_ref = float(baseline.raw_template[disp_peak_abs_cyc, j])
                    peak_cycle_target = float(raw_level[disp_peak_abs_cyc, j])

        disp_dir_hint = (
            float(peak_cycle_target - peak_cycle_ref)
            if abs(peak_cycle_target - peak_cycle_ref) > 1e-12
            else float(dir_hint)
        )
        peak_val, peak_s = _exact_peak_sample(
            run[:, j],
            disp_peak_abs_cyc,
            peak_cycle_target,
            is_gas,
            disp_dir_hint,
            ref_value=peak_cycle_ref if is_abnormal else None,
        )
        steady_val = _exact_steady_sample(run[:, j], is_gas, wafer_steady_ref)

        # Keep displayed direction label strictly consistent with displayed `peak_val - peak_cycle_ref`.
        disp_direction = direction
        if is_abnormal and np.isfinite(peak_val) and np.isfinite(peak_cycle_ref):
            disp_diff = peak_val - peak_cycle_ref
            if pattern == "multi_spike":
                if (direction == "up" and disp_diff < -1e-12) or (direction == "down" and disp_diff > 1e-12):
                    disp_direction = "mixed"
            elif disp_diff > 1e-12:
                disp_direction = "up"
            elif disp_diff < -1e-12:
                disp_direction = "down"
            else:
                disp_direction = "flat"

        nominal_delta = float(np.nanmedian(ds[-10:]) - np.nanmedian(ds[:10])) if np.isfinite(ds).any() else 0.0
        rec = {
            "channel": ch,
            "status": "abnormal" if is_abnormal else "normal",
            "unit": unit,
            "pattern": pattern,
            "direction": disp_direction,
            "start_s": round(float(start_s), 1) if start_s is not None else None,
            "end_s": round(float(end_s), 1) if end_s is not None else None,
            "duration_s": round(float(duration_s), 1),
            "events": events,
            "event_count": len(events),
            "baseline_value": round(peak_cycle_ref if is_abnormal else disp_base_steady_ref, 4),
            "peak_value": round(peak_val, 4) if np.isfinite(peak_val) else None,
            "peak_cycle_level": round(peak_cycle_target, 4) if np.isfinite(peak_cycle_target) else None,
            "peak_s": round(peak_s, 1),
            "steady_value": round(steady_val, 4) if np.isfinite(steady_val) else None,
            "steady_cycle_level": round(wafer_steady_ref, 4) if np.isfinite(wafer_steady_ref) else None,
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

        # Legacy v1 linear features (kept for fair head-to-head benchmarking).
        feat[f"ch_{ch}_is_missing"] = 0.0
        feat[f"ch_{ch}_max_abs_z"] = max_abs_z
        feat[f"ch_{ch}_p95_abs_z"] = p95_abs_z
        feat[f"ch_{ch}_mean_z"] = mean_z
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

        # Pattern-agnostic continuous ML features (NO hard-coded is_abnormal / pat_* flags!).
        ml_feat[f"ch_{ch}_max_abs_z"] = max_abs_z
        ml_feat[f"ch_{ch}_p95_abs_z"] = p95_abs_z
        ml_feat[f"ch_{ch}_p75_abs_z"] = p75_abs_z
        ml_feat[f"ch_{ch}_p50_abs_z"] = p50_abs_z
        ml_feat[f"ch_{ch}_mean_z"] = mean_z
        ml_feat[f"ch_{ch}_signed_mean_z"] = signed_mean_z
        ml_feat[f"ch_{ch}_std_z"] = std_z
        ml_feat[f"ch_{ch}_iqr_z"] = iqr_z
        ml_feat[f"ch_{ch}_abs_drift_z"] = abs_drift
        ml_feat[f"ch_{ch}_drift_r2"] = drift_r2
        ml_feat[f"ch_{ch}_step_z"] = abs_step
        ml_feat[f"ch_{ch}_bump_z"] = abs_bump
        ml_feat[f"ch_{ch}_bump_3_z"] = abs_bump_3
        ml_feat[f"ch_{ch}_max_spike_z"] = max_spike_z
        ml_feat[f"ch_{ch}_p90_spike_z"] = p90_spike_z
        ml_feat[f"ch_{ch}_spike_count"] = float(len(strong_bursts))
        ml_feat[f"ch_{ch}_spike_count_hi"] = float(len(hi_bursts))
        ml_feat[f"ch_{ch}_early_late_diff_z"] = early_late_diff_z
        ml_feat[f"ch_{ch}_var_ratio"] = var_ratio
        ml_feat[f"ch_{ch}_peak_abs_delta"] = abs(peak_delta if is_abnormal else nominal_delta)
        ml_feat[f"ch_{ch}_max_cycle_jump_z"] = max_cycle_jump_z
        ml_feat[f"ch_{ch}_max_signed_z"] = max_signed_z
        ml_feat[f"ch_{ch}_min_signed_z"] = min_signed_z

    # Multivariate Mahalanobis anomaly score (catches joint subtle departures).
    diff = np.nan_to_num(summary_vec - baseline.cov_mean, nan=0.0)
    mahal = float(np.sqrt(max(float(diff @ baseline.cov_inv @ diff), 0.0)))
    feat["global_mahal_score"] = mahal
    feat["global_abnormal_count"] = float(len(abnormal_sensors))
    feat["global_missing_count"] = float(int(dead_mask.sum()))

    ml_feat["global_mahal_score"] = mahal
    ml_feat["global_max_ch_z"] = max_ch_z_overall
    ml_feat["global_n_high_z_channels"] = float(n_high_z_ch)

    # Pattern-agnostic cross-sensor relationship analysis across ALL 45 live pairs.
    relationships: list[dict[str, Any]] = []
    preserved_normal: list[dict[str, Any]] = []
    pair_lookup: dict[tuple[str, str], dict[str, Any]] = {}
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
                for pk in ("corr_full", "corr_shift", "corr_shift_signed", "corr_shift_z", "overlap", "spike_corr"):
                    ml_feat[f"pair_{ci}__{cj}_{pk}"] = float("nan")
                continue

            ri, rj = rec_by_ch[ci], rec_by_ch[cj]
            ai = ri["status"] == "abnormal"
            aj = rj["status"] == "abnormal"

            corr_full = _safe_pair_corr(z_steady[:, i], z_steady[:, j])
            if np.isnan(corr_full):
                corr_full = 0.0
            spike_corr = _safe_pair_corr(spike_residuals[:, i], spike_residuals[:, j])
            if np.isnan(spike_corr):
                spike_corr = 0.0

            h_mean = float(baseline.healthy_corr_mean[i, j])
            h_std = float(baseline.healthy_corr_std[i, j])

            # Prefer descriptive anomaly overlap when both flagged; otherwise pattern-agnostic excursion overlap!
            anom_union = anom_masks[:, i] | anom_masks[:, j]
            anom_inter = anom_masks[:, i] & anom_masks[:, j]
            anom_overlap = float(anom_inter.sum() / anom_union.sum()) if anom_union.any() else 0.0

            exc_union = exc_masks[:, i] | exc_masks[:, j]
            exc_inter = exc_masks[:, i] & exc_masks[:, j]
            exc_overlap = float(exc_inter.sum() / exc_union.sum()) if exc_union.any() else 0.0

            active_union = anom_union if anom_union.any() else exc_union
            corr_win = corr_full
            if active_union.sum() >= 6:
                pad = active_union.copy()
                for t in np.where(active_union)[0]:
                    pad[max(0, t - 2) : min(len(pad), t + 3)] = True
                cw = _safe_pair_corr(z_steady[pad, i], z_steady[pad, j])
                if not np.isnan(cw):
                    corr_win = cw

            corr_shift_full = corr_full - h_mean
            corr_shift_win = corr_win - h_mean
            effective_shift = corr_shift_win if (ai or aj) else corr_shift_full
            corr_shift_z = abs(effective_shift) / h_std
            normally_coupled = abs(h_mean) >= 0.30
            overlap_use = anom_overlap if (ai and aj) else exc_overlap

            # Legacy v1 pair features
            feat[f"pair_{ci}__{cj}_corr_shift"] = abs(effective_shift)
            feat[f"pair_{ci}__{cj}_overlap"] = anom_overlap
            feat[f"pair_{ci}__{cj}_co_anom"] = 1.0 if (ai and aj) else 0.0

            # Pattern-agnostic continuous ML pair features (NEVER gated by shape words!)
            ml_feat[f"pair_{ci}__{cj}_corr_full"] = corr_full
            ml_feat[f"pair_{ci}__{cj}_corr_shift"] = abs(effective_shift)
            ml_feat[f"pair_{ci}__{cj}_corr_shift_signed"] = effective_shift
            ml_feat[f"pair_{ci}__{cj}_corr_shift_z"] = corr_shift_z
            ml_feat[f"pair_{ci}__{cj}_overlap"] = overlap_use
            ml_feat[f"pair_{ci}__{cj}_spike_corr"] = spike_corr

            # Classify pair state (pattern-agnostic fallback catches ANY unknown/diverging relation!).
            if ai and aj and (anom_overlap >= 0.25 or abs(corr_win) >= 0.50):
                rel_state = "abnormal_co_movement"
                note = f"both abnormal ({ri['pattern']} & {rj['pattern']}) with {int(round(anom_overlap * 100))}% overlap"
            elif (ai or aj) and normally_coupled and abs(corr_win - h_mean) >= 0.45:
                rel_state = "broken_normal_coupling"
                note = f"normally coupled (healthy r={h_mean:+.2f}) but diverged (window r={corr_win:+.2f})"
            elif not normally_coupled and abs(corr_full) >= 0.70 and corr_shift_z >= 2.8:
                rel_state = "emergent_coupling"
                note = f"normally weak link (healthy r={h_mean:+.2f}) shifted strongly (r={corr_full:+.2f})"
            elif abs(effective_shift) >= 0.45 and corr_shift_z >= 2.8:
                rel_state = "shifted_relationship"
                note = f"relationship shifted (healthy r={h_mean:+.2f} -> r={corr_win:+.2f})"
            elif normally_coupled and not ai and not aj and abs(corr_shift_full) < 0.35:
                rel_state = "normal_coupling_preserved"
                note = f"remained coupled (r={corr_full:+.2f}, healthy {h_mean:+.2f})"
            else:
                rel_state = "nominal"
                note = f"healthy corr {h_mean:+.2f}, wafer corr {corr_full:+.2f}"

            entry = {
                "pair": [ci, cj],
                "relation_state": rel_state,
                "wafer_corr_full": round(corr_full, 3),
                "wafer_corr_window": round(corr_win, 3),
                "healthy_corr_mean": round(h_mean, 3),
                "corr_shift": round(effective_shift, 3),
                "corr_shift_z": round(corr_shift_z, 2),
                "temporal_overlap": round(overlap_use, 3),
                "spike_corr": round(spike_corr, 3),
                "pattern_i": ri["pattern"],
                "pattern_j": rj["pattern"],
                "note": note,
            }
            pair_lookup[(ci, cj)] = entry

            if rel_state in (
                "abnormal_co_movement",
                "broken_normal_coupling",
                "emergent_coupling",
                "shifted_relationship",
            ):
                relationships.append(entry)
            elif rel_state == "normal_coupling_preserved":
                preserved_normal.append(entry)

    state_prio = {
        "abnormal_co_movement": 0,
        "broken_normal_coupling": 1,
        "emergent_coupling": 2,
        "shifted_relationship": 3,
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
        pair_lookup=pair_lookup,
        unobservable_pairs_count=unobservable_pairs,
        multivariate_anomaly_score=round(mahal, 3),
        multivariate_anomaly_flag=bool(mahal > baseline.mahal_threshold),
        feature_vector=feat,
        ml_features=ml_feat,
    )