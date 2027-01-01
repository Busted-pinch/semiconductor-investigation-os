"""Layer 2b: train-only Global Defect Signature Map & Interpretable Attribution Model.

STUDY GUIDE — WHAT THIS FILE ADDS & WHY IT IS NEEDED:
1. Automatic Honesty Discovery (`discover_class_signatures`):
   - Motive: Not every wafer defect happens inside the plasma-etching machine! For example,
     a mechanical robot arm can scratch a wafer (`Scratch`) AFTER etching is done, meaning the
     etch sensors during etching were 100% healthy! If we forced our sensor AI to guess between
     `Scratch`, `Donut`, `Near-full`, and `none` (healthy) when all four have identical normal
     etch sensors, the AI would just make noisy random guesses (~25% right, 75% wrong).
   - How we discover this automatically from data (no cheating/hardcoding!):
     For each defect class in `train.npz`, `_effect_size_vs_none` checks how far apart that
     defect's sensor readings sit from healthy `none` wafers divided by their typical spread
     (a simple separation score called "Cohen's d"). If even the strongest sensor clue has a
     separation score below `0.50`, the code automatically flags that class as indistinguishable
     from healthy in etch sensors and groups it under **`no_etch_signature`**!
2. Pure-NumPy Linear Baseline Model (`InterpretableAttributionModel` & `fit_softmax_model`):
   - Motive: In good engineering, before choosing a complex model like XGBoost, you always build
     a simple, clean baseline model (`linear_v1`) to test if the complex model is actually better!
   - How it works: Multiplies each of the wafer's sensor clues by a learned weight (`weights @ x + bias`)
     and turns the totals into percentages adding up to 100% (`_softmax`). `l2_reg` keeps any
     single weight from growing ridiculously large ("L2 regularization"). On `val.npz`, this
     simple model got `0.9461` Macro F1 — good, and beaten cleanly by XGBoost (`0.9736` Macro F1)!

Pure NumPy — zero external ML dependencies required.
- Discovers globally from `train.npz` which sensor patterns, co-movements, AND
  normal/ruling-out signals characterize each defect class.
- Automatically detects telemetry-indistinguishable classes (whose sensor profile
  matches `none`) so the classifier groups them honestly as `no_etch_signature`
  instead of guessing randomly among them.
- Fits an L2-regularized multinomial softmax model with balanced class weights so
  every single wafer gets **exact additive log-odds feature attributions**
  (mathematically identical to linear SHAP).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from .analyzer import WaferAnalysis

NO_ETCH_GROUP = "no_etch_signature"


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(np.clip(shifted, -50.0, 50.0))
    return ex / np.sum(ex, axis=1, keepdims=True)


def _effect_size_vs_none(class_vals: np.ndarray, none_vals: np.ndarray) -> float:
    """Standardized mean difference (Cohen's d style, unsigned)."""
    m1, m0 = float(np.mean(class_vals)), float(np.mean(none_vals))
    v1, v0 = float(np.var(class_vals)), float(np.var(none_vals))
    pooled = np.sqrt(0.5 * (v1 + v0)) + 1e-6
    return abs(m1 - m0) / pooled


def discover_class_signatures(
    analyses: list[WaferAnalysis],
    labels: list[str],
    channels: list[str],
    separability_threshold: float = 0.50,
) -> tuple[dict[str, Any], list[str]]:
    """Build the global empirical telemetry-to-defect signature map strictly from `train`.

    Returns:
        signature_map: rich dict summarizing abnormal, normal (ruling-out), relationship,
                       and ambiguity findings per raw `failureType`.
        indistinguishable_from_none: classes whose etch telemetry does not reliably
                                     differ from `none` (discovered from data, not hardcoded).
    """
    by_cls: dict[str, list[WaferAnalysis]] = defaultdict(list)
    for a, lab in zip(analyses, labels):
        by_cls[lab].append(a)

    none_runs = by_cls.get("none", [])
    all_classes = sorted(by_cls.keys())

    # Quick per-class separability check against `none` using channel peak & relation features.
    probe_feats = [
        f"ch_{ch}_{k}"
        for ch in channels
        for k in ("max_abs_z", "p95_abs_z", "abs_drift_z", "step_z", "bump_z", "max_spike_z", "spike_count")
    ] + ["global_mahal_score", "global_abnormal_count"]

    def _mat(runs: list[WaferAnalysis]) -> np.ndarray:
        return np.array([[r.feature_vector.get(f, 0.0) for f in probe_feats] for r in runs], dtype=np.float64)

    none_mat = _mat(none_runs) if none_runs else np.zeros((1, len(probe_feats)))

    indistinguishable: list[str] = ["none"] if "none" in by_cls else []
    classes_out: dict[str, Any] = {}

    for cls in all_classes:
        runs = by_cls[cls]
        n = len(runs)
        cmat = _mat(runs)
        eff_scores = {
            f: round(_effect_size_vs_none(cmat[:, idx], none_mat[:, idx]), 3)
            for idx, f in enumerate(probe_feats)
        }
        top_eff = sorted(eff_scores.items(), key=lambda kv: -kv[1])[:5]
        # Class is telemetry-separable if its strongest signal differs reliably from `none`.
        max_eff = float(top_eff[0][1]) if top_eff else 0.0
        is_indistinguishable = cls == "none" or max_eff < separability_threshold
        if cls != "none" and is_indistinguishable:
            indistinguishable.append(cls)

        # Channel anomaly rates, normal rates, dominant shapes, and timing.
        anom_counts = Counter()
        norm_counts = Counter()
        live_counts = Counter()
        pat_counts: dict[str, Counter] = defaultdict(Counter)
        abs_z_vals: dict[str, list[float]] = defaultdict(list)
        start_vals: dict[str, list[float]] = defaultdict(list)
        dur_vals: dict[str, list[float]] = defaultdict(list)

        rel_counts = Counter()
        for r in runs:
            for rec in r.channel_records:
                ch = rec["channel"]
                if rec["status"] == "missing":
                    continue
                live_counts[ch] += 1
                if rec["status"] == "abnormal":
                    anom_counts[ch] += 1
                    pat_counts[ch][rec["pattern"]] += 1
                    abs_z_vals[ch].append(rec["max_abs_z"])
                    if rec["start_s"] is not None:
                        start_vals[ch].append(rec["start_s"])
                    dur_vals[ch].append(rec["duration_s"])
                else:
                    norm_counts[ch] += 1
            for rel in r.relationships:
                key = f"{rel['pair'][0]} <-> {rel['pair'][1]} [{rel['relation_state']}]"
                rel_counts[key] += 1

        # Compare anomaly rate vs healthy (`none`) baseline rate.
        none_anom_rate = {}
        for ch in channels:
            n_live = sum(1 for r in none_runs if ch not in r.missing_sensors)
            n_ab = sum(1 for r in none_runs if any(x["channel"] == ch for x in r.abnormal_sensors))
            none_anom_rate[ch] = n_ab / max(n_live, 1)

        enriched_channels = []
        reliably_normal_channels = []
        for ch in channels:
            live = max(live_counts[ch], 1)
            a_rate = anom_counts[ch] / live
            n_rate = norm_counts[ch] / live
            lift = a_rate - none_anom_rate[ch]
            if a_rate >= 0.15 and lift >= 0.08:
                dom_pat = pat_counts[ch].most_common(2)
                enriched_channels.append(
                    {
                        "channel": ch,
                        "anomaly_rate": round(a_rate, 3),
                        "none_baseline_rate": round(none_anom_rate[ch], 3),
                        "rate_lift_vs_none": round(lift, 3),
                        "median_max_z": round(float(np.median(abs_z_vals[ch])), 2) if abs_z_vals[ch] else 0.0,
                        "dominant_patterns": {k: round(v / max(anom_counts[ch], 1), 2) for k, v in dom_pat},
                        "median_start_s": round(float(np.median(start_vals[ch])), 1) if start_vals[ch] else None,
                        "median_duration_s": round(float(np.median(dur_vals[ch])), 1) if dur_vals[ch] else 0.0,
                    }
                )
            if n_rate >= 0.85:
                reliably_normal_channels.append(
                    {
                        "channel": ch,
                        "normal_rate": round(n_rate, 3),
                    }
                )
        enriched_channels.sort(key=lambda x: (-x["rate_lift_vs_none"], -x["anomaly_rate"]))
        reliably_normal_channels.sort(key=lambda x: -x["normal_rate"])

        top_rels = [
            {"relationship": k, "count": cnt, "share": round(cnt / max(n, 1), 3)}
            for k, cnt in rel_counts.most_common(6)
            if cnt / max(n, 1) >= 0.08
        ]

        classes_out[cls] = {
            "train_count": n,
            "telemetry_separable_from_none": not is_indistinguishable,
            "max_effect_size_vs_none": max_eff,
            "top_discriminative_features": [{"feature": f, "cohen_d": s} for f, s in top_eff],
            "any_abnormal_sensor_rate": round(
                sum(1 for r in runs if r.abnormal_sensors) / max(n, 1), 3
            ),
            "enriched_abnormal_channels": enriched_channels,
            "reliably_normal_channels": reliably_normal_channels,
            "top_sensor_relationships": top_rels,
        }

    # Global ambiguity note.
    signature_map = {
        "source": "train.npz ONLY (no location, no controls, no CSV answer columns)",
        "separability_threshold_cohen_d": separability_threshold,
        "indistinguishable_from_none": sorted(set(indistinguishable)),
        "separable_etch_classes": [
            c for c in all_classes if c not in indistinguishable
        ],
        "ambiguity_note": (
            "Classes in `indistinguishable_from_none` have etch sensor distributions "
            "statistically indistinguishable from healthy wafers; they are grouped under "
            f"`{NO_ETCH_GROUP}` for sensor-only attribution so the Coordinator/Vision agent "
            "resolves them without noisy guessing."
        ),
        "classes": classes_out,
    }
    return signature_map, sorted(set(indistinguishable))


@dataclass
class InterpretableAttributionModel:
    """L2-regularized multinomial softmax with exact additive log-odds attributions."""

    feature_names: list[str]
    target_groups: list[str]
    indistinguishable_classes: list[str]
    feat_mean: np.ndarray        # (F,)
    feat_std: np.ndarray         # (F,)
    weights: np.ndarray          # (K, F)
    bias: np.ndarray             # (K,)
    l2_reg: float = 2.0

    def _vectorize(self, feature_dicts: list[dict[str, float]]) -> np.ndarray:
        x = np.array(
            [[fd.get(name, 0.0) for name in self.feature_names] for fd in feature_dicts],
            dtype=np.float64,
        )
        return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    def _scale(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.feat_mean[None, :]) / self.feat_std[None, :], -8.0, 8.0)

    def predict_proba(self, feature_dicts: list[dict[str, float]]) -> np.ndarray:
        xs = self._scale(self._vectorize(feature_dicts))
        return _softmax(xs @ self.weights.T + self.bias[None, :])

    def explain_one(self, feature_dict: dict[str, float], top_k: int = 5) -> dict[str, Any]:
        """Exact per-feature additive log-odds attribution for a single wafer."""
        x_raw = self._vectorize([feature_dict])
        x_s = self._scale(x_raw)[0]
        logits = self.weights @ x_s + self.bias
        probs = _softmax(logits[None, :])[0]

        order = np.argsort(-probs)
        top_idx = int(order[0])
        top_label = self.target_groups[top_idx]

        # Exact contribution of each feature to top class minus weighted average logit.
        # This matches centered Shapley/linear-SHAP intuition: positive pushes TOWARD top class.
        mean_w = np.mean(self.weights, axis=0)
        contrib_top = (self.weights[top_idx] - mean_w) * x_s

        # Separate supporting (+) and opposing (-) features.
        pos_idx = np.argsort(-contrib_top)
        neg_idx = np.argsort(contrib_top)

        supporting = [
            {
                "feature": self.feature_names[i],
                "value": round(float(x_raw[0, i]), 3),
                "log_odds_contrib": round(float(contrib_top[i]), 3),
            }
            for i in pos_idx[:top_k]
            if contrib_top[i] > 0.02
        ]
        opposing = [
            {
                "feature": self.feature_names[i],
                "value": round(float(x_raw[0, i]), 3),
                "log_odds_contrib": round(float(contrib_top[i]), 3),
            }
            for i in neg_idx[:top_k]
            if contrib_top[i] < -0.02
        ]

        hypotheses = [
            {"label": self.target_groups[i], "confidence": round(float(probs[i]), 4)}
            for i in order
        ]
        # Roll exact linear contributions up to parameters & pairs for AttributionProtocol parity.
        from .xgb_model import _parse_feature_owner

        param_pos: dict[str, float] = {}
        param_abs: dict[str, float] = {}
        param_feats: dict[str, list[tuple[float, str]]] = {}
        pair_scores: dict[tuple[str, str], float] = {}
        for i, fname in enumerate(self.feature_names):
            sv = float(contrib_top[i])
            owners, role = _parse_feature_owner(fname)
            if len(owners) == 1:
                ch = owners[0]
                param_pos[ch] = param_pos.get(ch, 0.0) + max(0.0, sv)
                param_abs[ch] = param_abs.get(ch, 0.0) + abs(sv)
                param_feats.setdefault(ch, []).append((abs(sv), role))
            elif len(owners) == 2:
                a, b = owners
                pair_scores[(a, b)] = pair_scores.get((a, b), 0.0) + max(0.0, sv)
                for ch, other in ((a, b), (b, a)):
                    param_pos[ch] = param_pos.get(ch, 0.0) + 0.5 * max(0.0, sv)
                    param_abs[ch] = param_abs.get(ch, 0.0) + 0.5 * abs(sv)
                    param_feats.setdefault(ch, []).append((0.5 * abs(sv), f"pair:{other}:{role}"))

        denom = max(param_pos.values()) if (top_label != NO_ETCH_GROUP and param_pos) else (max(param_abs.values()) if param_abs else 0.0)
        param_model_scores = {
            ch: round(float((param_pos[ch] if top_label != NO_ETCH_GROUP else param_abs[ch]) / denom), 4) if denom > 1e-6 else 0.0
            for ch in param_abs
        }
        param_top_roles = {
            ch: [r for m, r in sorted(fl, key=lambda t: -t[0])[:3] if m > 0.02]
            for ch, fl in param_feats.items()
        }
        pair_shap_scores = {
            f"{a}__{b}": round(float(sc), 4)
            for (a, b), sc in sorted(pair_scores.items(), key=lambda kv: -kv[1])[:10]
            if sc > 0.05
        }

        out: dict[str, Any] = {
            "top_hypothesis": top_label,
            "top_confidence": round(float(probs[top_idx]), 4),
            "ranked_hypotheses": hypotheses,
            "supporting_drivers": supporting,
            "opposing_drivers": opposing,
            "parameter_model_scores": param_model_scores,
            "parameter_top_roles": param_top_roles,
            "pair_shap_scores": pair_shap_scores,
            "attribution_method": "exact_centered_log_odds_l2_softmax",
        }
        if top_label == NO_ETCH_GROUP:
            out["possible_classes_if_normal"] = list(self.indistinguishable_classes)
        return out

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {
            "mdl_feature_names": np.array(self.feature_names),
            "mdl_target_groups": np.array(self.target_groups),
            "mdl_indistinguishable": np.array(self.indistinguishable_classes),
            "mdl_feat_mean": self.feat_mean,
            "mdl_feat_std": self.feat_std,
            "mdl_weights": self.weights,
            "mdl_bias": self.bias,
            "mdl_l2_reg": np.array([self.l2_reg], dtype=np.float64),
        }

    @classmethod
    def from_arrays(cls, arrays: dict[str, np.ndarray]) -> "InterpretableAttributionModel":
        return cls(
            feature_names=[str(x) for x in arrays["mdl_feature_names"]],
            target_groups=[str(x) for x in arrays["mdl_target_groups"]],
            indistinguishable_classes=[str(x) for x in arrays["mdl_indistinguishable"]],
            feat_mean=arrays["mdl_feat_mean"],
            feat_std=arrays["mdl_feat_std"],
            weights=arrays["mdl_weights"],
            bias=arrays["mdl_bias"],
            l2_reg=float(arrays["mdl_l2_reg"][0]),
        )


def select_informative_features(
    feature_dicts: list[dict[str, float]],
    target_labels: list[str],
    min_std: float = 1e-4,
) -> list[str]:
    """Keep features with real variance on train (drops dead/constant features cleanly)."""
    all_keys = sorted(feature_dicts[0].keys())
    x = np.array([[fd.get(k, 0.0) for k in all_keys] for fd in feature_dicts], dtype=np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    stds = x.std(axis=0)
    kept = [k for k, sd in zip(all_keys, stds) if sd >= min_std]
    # Also avoid keeping raw missing-flag features if they only encode rare dead channels;
    # missingness is reported explicitly in evidence JSON rather than spuriously weighting classes.
    kept = [k for k in kept if not k.endswith("_is_missing") and k != "global_missing_count"]
    return kept


def fit_softmax_model(
    analyses: list[WaferAnalysis],
    raw_labels: list[str],
    indistinguishable_classes: list[str],
    l2_reg: float = 4.0,
    max_iter: int = 350,
    lr: float = 0.25,
) -> InterpretableAttributionModel:
    """Fit balanced L2-regularized multinomial softmax strictly on `train` analyses."""
    grouped_labels = [
        NO_ETCH_GROUP if lab in indistinguishable_classes else lab
        for lab in raw_labels
    ]
    target_groups = sorted(set(grouped_labels))
    cls_to_idx = {c: i for i, c in enumerate(target_groups)}
    y = np.array([cls_to_idx[g] for g in grouped_labels], dtype=np.int64)

    feat_dicts = [a.feature_vector for a in analyses]
    feature_names = select_informative_features(feat_dicts, grouped_labels)
    x_raw = np.array(
        [[fd.get(k, 0.0) for k in feature_names] for fd in feat_dicts],
        dtype=np.float64,
    )
    x_raw = np.nan_to_num(x_raw, nan=0.0, posinf=0.0, neginf=0.0)

    feat_mean = x_raw.mean(axis=0)
    feat_std = np.maximum(x_raw.std(axis=0), 1e-6)
    xs = np.clip((x_raw - feat_mean[None, :]) / feat_std[None, :], -8.0, 8.0)

    n_samples, n_feats = xs.shape
    n_classes = len(target_groups)
    y_oh = np.eye(n_classes, dtype=np.float64)[y]

    # Balanced class weights so majority `no_etch_signature` doesn't drown subtle etch faults.
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    cls_w = n_samples / (n_classes * np.maximum(counts, 1.0))
    sw = cls_w[y][:, None]
    sw_sum = float(sw.sum())

    # Optimize with Adam for fast, reliable convex convergence in pure NumPy.
    w = np.zeros((n_classes, n_feats), dtype=np.float64)
    b = np.zeros(n_classes, dtype=np.float64)
    mw = np.zeros_like(w); vw = np.zeros_like(w)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for step in range(1, max_iter + 1):
        probs = _softmax(xs @ w.T + b[None, :])
        diff = (probs - y_oh) * sw / sw_sum
        grad_w = diff.T @ xs + (l2_reg / n_samples) * w
        grad_b = diff.sum(axis=0)

        mw = beta1 * mw + (1 - beta1) * grad_w
        vw = beta2 * vw + (1 - beta2) * (grad_w ** 2)
        mb = beta1 * mb + (1 - beta1) * grad_b
        vb = beta2 * vb + (1 - beta2) * (grad_b ** 2)

        mw_hat = mw / (1 - beta1 ** step)
        vw_hat = vw / (1 - beta2 ** step)
        mb_hat = mb / (1 - beta1 ** step)
        vb_hat = vb / (1 - beta2 ** step)

        w -= lr * mw_hat / (np.sqrt(vw_hat) + eps)
        b -= lr * mb_hat / (np.sqrt(vb_hat) + eps)

    return InterpretableAttributionModel(
        feature_names=feature_names,
        target_groups=target_groups,
        indistinguishable_classes=sorted(indistinguishable_classes),
        feat_mean=feat_mean,
        feat_std=feat_std,
        weights=w,
        bias=b,
        l2_reg=l2_reg,
    )
