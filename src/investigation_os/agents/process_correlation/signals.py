"""Layer 1: missingness handling, cycle reduction, and train-only healthy baseline.

STUDY GUIDE — WHAT THIS FILE ADDS & WHY EVERY DECISION HERE WAS MADE:
1. Why check missingness FIRST (`inspect_missingness` & `fill_partial_gaps`)?
   - Real factory sensors sometimes blink out for 0.2 seconds (leaving a blank `NaN`, which
     stands for "Not a Number") and sometimes break completely for the whole 10-minute run
     (all 3,000 readings are `NaN`).
   - If a live sensor just missed 1 or 2 readings between `10` and `14`, we fill the blank
     by stepping evenly (`10 -> 12 -> 14`). That is what "linear interpolation" means.
   - If ALL 3,000 readings are blank, there are NO real numbers before or after to step
     between! So we leave a dead sensor completely `NaN` so we NEVER invent fake readings.
2. Why compress 3,000 readings into 100 six-second cycles (`reduce_to_cycles`)?
   - A 10-minute run recorded 5 times per second has 3,000 readings per sensor. In BOSCH
     plasma etching, the machine repeats a 6-second recipe pulse 100 times (30 readings per
     pulse). Summarizing each 6-second pulse into 1 clean number removes tiny 0.2-second jitter
     while keeping every single 6-second change across the 10 minutes.
   - WHY 90TH PERCENTILE FOR GASES (`Gas5Flow`, `Gas4Flow`)?
     Inside every 6-second cycle (30 readings), the gas valve switches ON and OFF (for example:
     15 readings near `0` when OFF, and 15 readings near `600` when ON). If you took a simple
     average of `0` and `600`, you would get `300`, mixing ON and OFF together and hiding
     whether the ON flow was healthy! Instead, we sort all 30 readings from smallest (`#1`)
     to biggest (`#30`) and pick the reading 90% of the way to the top (around `#27`). At `#27`,
     the gas valve is guaranteed to be ON (`600`), while ignoring any single freak glitch at `#30`.
   - WHY SUBTRACT FIRST-60-SECOND TEMPERATURE FOR HEATERS (`Heater2Temp`, `Heater4Temp`)?
     Different wafer runs start at slightly different chamber temperatures (say `54.5` vs `55.0`).
     Subtracting each wafer's starting temperature lets us measure how much the heater CHANGED
     during this run rather than blaming a wafer just because the room started 0.5 units warmer.
3. Why drop the first 60 seconds (cycles 0..9) and last 6 seconds (cycle 99)?
   - First 60s (`STARTUP_END_CYCLE = 10`): The machine just turned on; gases are filling the
     vacuum chamber and plasma is lighting up, so readings swing wildly on EVERY wafer (even
     healthy ones). Checking for faults here would cause constant false alarms.
   - Last 6s (`STEADY_END_CYCLE = 99`): The machine is turning off power and gas at the end of
     the 10-minute recipe. Dropping warm-up and shut-down leaves cycles `10..98` (`60s` to `594s`),
     where a healthy machine is supposed to stay steady!

Strictly operates on `(3000, 10)` sensor arrays and ordered channel names.
Never reads location fields, controls, masks, or raw `.nc` files.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import warnings

import numpy as np

CYCLES = 100
SAMPLES_PER_CYCLE = 30
HZ = 5
CYCLE_S = SAMPLES_PER_CYCLE / HZ  # 6.0 s per cycle
STARTUP_END_CYCLE = 10            # first 60 s (cycles 0..9) startup transient
STEADY_END_CYCLE = 99             # exclude final 6 s (cycle 99) recipe shutdown ramp-down

GAS_CHANNELS = ("Gas5Flow", "Gas4Flow")
HEATER_CHANNELS = ("Heater2Temp", "Heater4Temp")
PRIMARY_CHANNELS = (
    "SourceRFLoadPower",
    "Gas5Flow",
    "Gas4Flow",
    "Pressure",
    "Heater2Temp",
    "Heater4Temp",
)


def _channel_roles(channels: list[str]) -> dict[str, list[int]]:
    return {
        "gas": [i for i, c in enumerate(channels) if c in GAS_CHANNELS],
        "heater": [i for i, c in enumerate(channels) if c in HEATER_CHANNELS],
        "primary": [i for i, c in enumerate(channels) if c in PRIMARY_CHANNELS],
    }


def inspect_missingness(run: np.ndarray, channels: list[str]) -> dict[str, Any]:
    """Summarize dead channels and partial NaN gaps for a single (T, C) run."""
    n_t, n_c = run.shape
    dead_mask = np.isnan(run).all(axis=0)
    gap_pct = np.isnan(run).mean(axis=0) * 100.0
    missing_channels = [channels[j] for j in range(n_c) if dead_mask[j]]
    partial_gap_channels = {
        channels[j]: round(float(gap_pct[j]), 3)
        for j in range(n_c)
        if not dead_mask[j] and gap_pct[j] > 0.0
    }
    return {
        "dead_mask": dead_mask,
        "missing_channels": missing_channels,
        "partial_gap_channels": partial_gap_channels,
        "overall_gap_pct": round(float(np.isnan(run).mean() * 100.0), 3),
        "live_channel_count": int((~dead_mask).sum()),
        "total_channels": int(n_c),
        "samples": int(n_t),
    }


def fill_partial_gaps(run: np.ndarray) -> np.ndarray:
    """Linearly interpolate partial NaN gaps within live channels; leave dead channels NaN."""
    out = np.array(run, dtype=np.float64, copy=True)
    n_t, n_c = out.shape
    idx = np.arange(n_t)
    for j in range(n_c):
        col = out[:, j]
        valid = np.isfinite(col)
        if not valid.any():
            continue  # dead channel stays all-NaN
        if not valid.all():
            out[~valid, j] = np.interp(idx[~valid], idx[valid], col[valid])
    return out


def reduce_to_cycles(
    run: np.ndarray,
    channels: list[str],
    compute_spread: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reduce (3000, C) telemetry to cycle-level arrays (100, C).

    Fast pure-C path: `fill_partial_gaps` makes every live channel 100% finite,
    so we use `np.mean` / `np.percentile` instead of slow `nan*` wrappers.
    """
    n_t, n_c = run.shape
    expected_t = CYCLES * SAMPLES_PER_CYCLE
    if n_t != expected_t:
        raise ValueError(f"Expected {expected_t} samples (100 cycles x 30), got {n_t}")

    filled = fill_partial_gaps(run)
    cyc = filled.reshape(CYCLES, SAMPLES_PER_CYCLE, n_c)
    roles = _channel_roles(channels)
    gas_set = set(roles["gas"])
    dead = np.isnan(filled).all(axis=0)

    raw_level = np.full((CYCLES, n_c), np.nan, dtype=np.float64)
    intra_spread = np.full((CYCLES, n_c), np.nan, dtype=np.float64)

    for j in range(n_c):
        if dead[j]:
            continue
        seg = cyc[:, :, j]
        if j in gas_set:
            # Pulsing gas flows: track the "on" plateau via 90th percentile.
            raw_level[:, j] = np.percentile(seg, 90, axis=1)
        else:
            raw_level[:, j] = np.mean(seg, axis=1)
        if compute_spread:
            intra_spread[:, j] = np.percentile(seg, 75, axis=1) - np.percentile(seg, 25, axis=1)

    level = raw_level.copy()
    for j in roles["heater"]:
        if not dead[j]:
            base = float(np.median(raw_level[:STARTUP_END_CYCLE, j]))
            level[:, j] = raw_level[:, j] - base

    return level, raw_level, intra_spread


def batch_reduce_to_cycles(
    sensors: np.ndarray,
    channels: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized cycle reduction for a batch (N, 3000, C) -> (N, 100, C) level, raw_level."""
    n_w = sensors.shape[0]
    n_c = len(channels)
    levels = np.empty((n_w, CYCLES, n_c), dtype=np.float64)
    raws = np.empty((n_w, CYCLES, n_c), dtype=np.float64)
    for i in range(n_w):
        lv, rw, _ = reduce_to_cycles(sensors[i], channels)
        levels[i] = lv
        raws[i] = rw
    return levels, raws


def _safe_pair_corr(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 12:
        return float("nan")
    xa = a[mask] - np.mean(a[mask])
    xb = b[mask] - np.mean(b[mask])
    denom = np.sqrt(np.sum(xa * xa) * np.sum(xb * xb))
    if denom < 1e-12:
        return 0.0
    return float(np.clip(np.sum(xa * xb) / denom, -1.0, 1.0))


@dataclass
class HealthyBaseline:
    """Robust healthy baseline learned strictly from `train.npz` healthy rows.

    STUDY GUIDE — HOW WE DEFINE "NORMAL" USING HEALTHY TRAINING WAFERS ONLY:
    - `template`: for each of the 100 cycles and 10 sensors, the middle ("median") reading
      across healthy training wafers. We use the middle value instead of the simple average
      because one weird number cannot pull the middle value off course.
    - `scale`: how much a healthy sensor naturally wiggles up and down in each cycle. We
      measure the gap between the 25% mark and 75% mark ("IQR" = middle half of healthy runs)
      and divide by `1.349` so it matches a standard bell-curve spread without getting fooled
      by rare blips.
    - `normalize()` computes `z_res = (level - template) / scale`:
      In plain numbers, if normal Pressure is `100` with a normal wiggle (`scale`) of `2`, and
      today's wafer hits `110`, then `z_res = (110 - 100) / 2 = +5.0` ("5 normal wiggles above
      normal"). This puts every sensor (watts, gas flow, pressure, temperature) onto the SAME
      easy warning scale!
    - `channel_thresholds`: the 99th-percentile ceiling (the level that 99 out of 100 healthy
      training wafers stay below). We use 99% instead of 100% because ~20% of healthy training
      wafers contain tiny harmless blips, and we don't want one freak outlier setting the bar.
    - `mahal_threshold` (Mahalanobis score): checks ALL 10 sensors TOGETHER as a team, catching
      cases where 3 or 4 sensors are each slightly high at the same time.
    """

    channels: list[str]
    template: np.ndarray            # (100, C) median cycle level
    raw_template: np.ndarray        # (100, C) median unshifted cycle level
    scale: np.ndarray               # (100, C) robust sigma (IQR / 1.349 with floor)
    steady_scale: np.ndarray        # (C,) median steady-state scale (cycles 10..99)
    healthy_corr_mean: np.ndarray   # (C, C) mean within-wafer residual correlation
    healthy_corr_std: np.ndarray    # (C, C) std of within-wafer residual correlation
    healthy_corr_pooled: np.ndarray # (C, C) pooled residual correlation across healthy runs
    cov_inv: np.ndarray             # (C, C) regularized inverse cov of per-wafer summary z
    cov_mean: np.ndarray            # (C,) mean summary vector for Mahalanobis score
    mahal_threshold: float          # 97.5th percentile on healthy train runs
    channel_thresholds: dict[str, dict[str, float]]

    def is_heater(self, ch_idx: int) -> bool:
        return self.channels[ch_idx] in HEATER_CHANNELS

    def normalize(self, level: np.ndarray, raw_level: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Convert one wafer's (100, C) levels into z-score residuals and physical deltas.

        delta is expressed in:
          - percent (%) for multiplicative channels (RF, gas flows, pressure, linked signals)
          - sensor units for additive heater channels
        """
        z_res = (level - self.template) / self.scale
        delta = np.full_like(level, np.nan, dtype=np.float64)
        for j in range(len(self.channels)):
            if np.isnan(level[:, j]).all():
                continue
            if self.is_heater(j):
                delta[:, j] = level[:, j] - self.template[:, j]
            else:
                denom = np.maximum(np.abs(self.raw_template[:, j]), 1e-6)
                delta[:, j] = (raw_level[:, j] - self.raw_template[:, j]) / denom * 100.0
        return z_res, delta

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {
            "bl_channels": np.array(self.channels),
            "bl_template": self.template,
            "bl_raw_template": self.raw_template,
            "bl_scale": self.scale,
            "bl_steady_scale": self.steady_scale,
            "bl_corr_mean": self.healthy_corr_mean,
            "bl_corr_std": self.healthy_corr_std,
            "bl_corr_pooled": self.healthy_corr_pooled,
            "bl_cov_inv": self.cov_inv,
            "bl_cov_mean": self.cov_mean,
            "bl_mahal_threshold": np.array([self.mahal_threshold], dtype=np.float64),
        }

    @classmethod
    def from_arrays(
        cls,
        arrays: dict[str, np.ndarray],
        channel_thresholds: dict[str, dict[str, float]],
    ) -> "HealthyBaseline":
        return cls(
            channels=[str(x) for x in arrays["bl_channels"]],
            template=arrays["bl_template"],
            raw_template=arrays["bl_raw_template"],
            scale=arrays["bl_scale"],
            steady_scale=arrays["bl_steady_scale"],
            healthy_corr_mean=arrays["bl_corr_mean"],
            healthy_corr_std=arrays["bl_corr_std"],
            healthy_corr_pooled=arrays["bl_corr_pooled"],
            cov_inv=arrays["bl_cov_inv"],
            cov_mean=arrays["bl_cov_mean"],
            mahal_threshold=float(arrays["bl_mahal_threshold"][0]),
            channel_thresholds=channel_thresholds,
        )


def _quick_channel_stats_for_baseline(
    z_col: np.ndarray,
    is_heater: bool,
) -> dict[str, float]:
    """Compute core per-channel excursion stats on steady-state cycles 10..98."""
    s = z_col[STARTUP_END_CYCLE:STEADY_END_CYCLE]
    if not np.isfinite(s).any():
        return {}
    # Vectorized local-median residual (half-window=4, padded with NaNs).
    n = len(s)
    half = 4
    padded = np.pad(s, (half, half), constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        local_med = np.nanmedian(windows, axis=1)
    spike_res = s - local_med

    # Vectorized best split-point step change (steady-state before vs after).
    fin = np.isfinite(s)
    s_zero = np.where(fin, s, 0.0)
    csum = np.cumsum(s_zero)
    ccnt = np.cumsum(fin.astype(np.float64))
    idx = np.arange(6, n - 6)
    c1 = ccnt[idx - 1]
    c2 = ccnt[-1] - c1
    valid_sp = (c1 >= 4) & (c2 >= 4)
    if valid_sp.any():
        diffs = (csum[-1] - csum[idx[valid_sp] - 1]) / c2[valid_sp] - csum[idx[valid_sp] - 1] / c1[valid_sp]
        best_step = float(np.max(np.abs(diffs)))
    else:
        best_step = 0.0

    # Smooth drift: slope from linear fit over steady-state cycles (total change over 90 cycles).
    t_ax = np.arange(n, dtype=np.float64)
    if fin.sum() >= 10:
        tm = t_ax[fin] - t_ax[fin].mean()
        ym = s[fin] - s[fin].mean()
        denom = np.sum(tm * tm)
        drift_total = float((np.sum(tm * ym) / denom) * (n - 1)) if denom > 1e-12 else 0.0
    else:
        drift_total = 0.0

    # Vectorized windowed bump score: max deviation of 6-cycle smoothed window vs global median.
    bw = np.lib.stride_tricks.sliding_window_view(s, 6)
    bw_cnt = np.isfinite(bw).sum(axis=1)
    valid_bw = bw_cnt >= 4
    if valid_bw.any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            w_means = np.nanmean(bw[valid_bw], axis=1)
        g_med = float(np.nanmedian(s))
        best_bump = float(np.max(np.abs(w_means - g_med)))
    else:
        best_bump = 0.0

    max_abs = float(np.nanmax(np.abs(s)))
    p95_abs = float(np.nanpercentile(np.abs(s), 95))
    max_spike = float(np.nanmax(np.abs(spike_res)))
    if is_heater:
        max_abs = float(np.nanmax(np.abs(z_col[:STEADY_END_CYCLE])))

    return {
        "max_abs_z": max_abs,
        "p95_abs_z": p95_abs,
        "max_spike_z": max_spike,
        "step_z": best_step,
        "abs_drift_z": abs(drift_total),
        "bump_z": best_bump,
    }


def fit_healthy_baseline(
    healthy_sensors: np.ndarray,
    channels: list[str],
    precomputed: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[HealthyBaseline, np.ndarray, np.ndarray]:
    """Fit healthy baseline strictly from healthy (`failureType == 'none'`) train wafers.

    Returns:
        baseline: fitted HealthyBaseline
        healthy_levels: (N_h, 100, C)
        healthy_raws: (N_h, 100, C)
    """
    if len(healthy_sensors) < 20:
        raise ValueError("Need at least 20 healthy train wafers to fit baseline.")

    n_c = len(channels)
    if precomputed is not None:
        levels, raws = precomputed
    else:
        levels, raws = batch_reduce_to_cycles(healthy_sensors, channels)
    roles = _channel_roles(channels)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        template = np.nanmedian(levels, axis=0)
        raw_template = np.nanmedian(raws, axis=0)
        q75 = np.nanpercentile(levels, 75, axis=0)
        q25 = np.nanpercentile(levels, 25, axis=0)

    scale = (q75 - q25) / 1.349
    for j in range(n_c):
        if j in roles["heater"]:
            floor = 0.05
        else:
            floor = np.maximum(0.0005 * np.abs(raw_template[:, j]), 1e-5)
        scale[:, j] = np.maximum(scale[:, j], floor)
    steady_scale = np.nanmedian(scale[STARTUP_END_CYCLE:STEADY_END_CYCLE], axis=0)

    # Normalized residuals across healthy train wafers (steady window 10..98).
    z_all = (levels - template[None, :, :]) / scale[None, :, :]
    z_steady = z_all[:, STARTUP_END_CYCLE:STEADY_END_CYCLE, :]  # (N_h, 89, C)

    # Pairwise within-wafer residual correlation distribution (captures wafer-level coupling).
    corr_stack = np.full((len(healthy_sensors), n_c, n_c), np.nan, dtype=np.float64)
    for k in range(len(healthy_sensors)):
        for i in range(n_c):
            corr_stack[k, i, i] = 1.0
            for j in range(i + 1, n_c):
                r = _safe_pair_corr(z_steady[k, :, i], z_steady[k, :, j])
                corr_stack[k, i, j] = r
                corr_stack[k, j, i] = r

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        healthy_corr_mean = np.nanmean(corr_stack, axis=0)
        healthy_corr_std = np.nanstd(corr_stack, axis=0)
    healthy_corr_mean = np.nan_to_num(healthy_corr_mean, nan=0.0)
    healthy_corr_std = np.maximum(np.nan_to_num(healthy_corr_std, nan=0.2), 0.08)

    # Pooled correlation across all healthy (wafer, cycle) observations.
    pooled = np.eye(n_c, dtype=np.float64)
    flat = z_steady.reshape(-1, n_c)
    for i in range(n_c):
        for j in range(i + 1, n_c):
            r = _safe_pair_corr(flat[:, i], flat[:, j])
            pooled[i, j] = pooled[j, i] = 0.0 if np.isnan(r) else r

    # Per-channel robust healthy envelope thresholds (use high quantiles since ~20% of healthy
    # train runs may carry small harmless blips—without peeking at harmless_blip label!).
    channel_thresholds: dict[str, dict[str, float]] = {}
    summary_vecs = np.zeros((len(healthy_sensors), n_c), dtype=np.float64)
    for j, ch in enumerate(channels):
        is_h = j in roles["heater"]
        collected: dict[str, list[float]] = {
            k: [] for k in ("max_abs_z", "p95_abs_z", "max_spike_z", "step_z", "abs_drift_z", "bump_z")
        }
        for k in range(len(healthy_sensors)):
            st = _quick_channel_stats_for_baseline(z_all[k, :, j], is_h)
            if not st:
                continue
            for key, val in st.items():
                collected[key].append(val)
            summary_vecs[k, j] = st["p95_abs_z"]

        channel_thresholds[ch] = {
            "max_abs_z": round(float(np.percentile(collected["max_abs_z"], 99.0)), 4),
            "p95_abs_z": round(float(np.percentile(collected["p95_abs_z"], 99.0)), 4),
            "max_spike_z": round(float(np.percentile(collected["max_spike_z"], 99.0)), 4),
            "step_z": round(float(np.percentile(collected["step_z"], 99.0)), 4),
            "abs_drift_z": round(float(np.percentile(collected["abs_drift_z"], 99.0)), 4),
            "bump_z": round(float(np.percentile(collected["bump_z"], 99.0)), 4),
        }

    # Regularized Mahalanobis covariance on healthy per-wafer p95_abs_z summary vectors.
    cov_mean = np.nanmean(summary_vecs, axis=0)
    centered = np.nan_to_num(summary_vecs - cov_mean[None, :], nan=0.0)
    cov = (centered.T @ centered) / max(len(centered) - 1, 1)
    # Diagonal shrinkage for numerical stability.
    shrink = 0.25
    diag_cov = np.diag(np.maximum(np.diag(cov), 1e-3))
    reg_cov = (1.0 - shrink) * cov + shrink * diag_cov
    cov_inv = np.linalg.inv(reg_cov)
    mahal_scores = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", centered, cov_inv, centered), 0.0))
    mahal_threshold = float(np.percentile(mahal_scores, 99.0))

    baseline = HealthyBaseline(
        channels=list(channels),
        template=template,
        raw_template=raw_template,
        scale=scale,
        steady_scale=steady_scale,
        healthy_corr_mean=healthy_corr_mean,
        healthy_corr_std=healthy_corr_std,
        healthy_corr_pooled=pooled,
        cov_inv=cov_inv,
        cov_mean=cov_mean,
        mahal_threshold=mahal_threshold,
        channel_thresholds=channel_thresholds,
    )
    return baseline, levels, raws
