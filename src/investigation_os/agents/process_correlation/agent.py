"""Orchestrator for the train-only Process Correlation Agent.

STUDY GUIDE — WHAT THIS FILE ADDS & HOW IT TIES ALL 4 LAYERS TOGETHER:
- Motive: This is the main manager file (`ProcessCorrelationAgent`) that connects Layer 1
  (`signals.py`), Layer 2a (`analyzer.py`), Layer 2b (`xgb_model.py` / `model.py`), and
  Layer 3 (`evidence.py`) into three simple commands anyone can call:
    1. `ProcessCorrelationAgent.fit_from_npz(...)`: teaches the HealthyBaseline, discovers which
       defect classes leave an etch sensor signature, and trains the XGBoost (or Linear) model
       using ONLY `train.npz` (zero peeking at test sets!).
    2. `agent.analyze_wafer(sensors_run, wafer_id)`: runs all 4 layers on ONE new wafer's
       `(3000, 10)` sensor table in ~60 milliseconds and returns the finished 8-key JSON.
    3. `agent.save(out_dir)` & `ProcessCorrelationAgent.load(artifact_dir)`: saves and reloads
       the finished cloud model bundle (`xgb_model.ubj`, `baseline.npz`, `metadata.json`,
       `signature_map.json`) so production servers don't need to retrain from scratch.
- Also includes `stratified_train_cv`: splits `train.npz` into 5 equal sub-parts ("5-fold cross-
  validation", keeping the same mix of defects in each part) to sanity-check accuracy using
  training data alone before ever touching `val.npz` or `test_*.npz`.

Supports cloud-deployable XGBoost + exact TreeSHAP bundle:
  - `xgb_model.ubj`   (XGBoost Universal Binary JSON — safe, version-stable)
  - `baseline.npz`    (train-only healthy baseline arrays)
  - `metadata.json`   (feature names, classes, thresholds, version, backend)

Also stays pluggable for the legacy pure-NumPy L2-softmax model via `AttributionProtocol`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .analyzer import WaferAnalysis, analyze_wafer_telemetry
from .contracts import AttributionProtocol, TranslatorProtocol
from .evidence import build_evidence_json, translate_evidence_with_llm
from .model import (
    NO_ETCH_GROUP,
    InterpretableAttributionModel,
    discover_class_signatures,
    fit_softmax_model,
)
from .signals import HealthyBaseline, fit_healthy_baseline, inspect_missingness, reduce_to_cycles
from .xgb_model import XGBShapAttributionModel, fit_xgb_model

BUNDLE_VERSION = "2.0.0"


def _precompute_cycles(
    sensors: np.ndarray,
    channels: list[str],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    n = len(sensors)
    all_levels = np.empty((n, 100, len(channels)), dtype=np.float64)
    all_raws = np.empty((n, 100, len(channels)), dtype=np.float64)
    all_miss: list[dict[str, Any]] = []
    for i in range(n):
        all_miss.append(inspect_missingness(sensors[i], channels))
        lv, rw, _ = reduce_to_cycles(sensors[i], channels)
        all_levels[i] = lv
        all_raws[i] = rw
    return all_levels, all_raws, all_miss


class ProcessCorrelationAgent:
    """Learns strictly from `train.npz` and produces lean ranked telemetry findings."""

    def __init__(
        self,
        baseline: HealthyBaseline,
        model: AttributionProtocol,
        signature_map: dict[str, Any],
        translator: Optional[TranslatorProtocol] = None,
        backend: str = "xgb",
    ):
        self.baseline = baseline
        self.model = model
        self.signature_map = signature_map
        self.translator = translator
        self.backend = backend

    @classmethod
    def fit_from_arrays(
        cls,
        sensors: np.ndarray,
        channels: list[str],
        failure_types: np.ndarray,
        wafer_ids: Optional[np.ndarray] = None,
        backend: str = "xgb",
        l2_reg: float = 4.0,
        xgb_params: Optional[dict[str, Any]] = None,
        num_boost_round: int = 260,
        balanced_weights: bool = True,
        separability_threshold: float = 0.50,
        precomputed_cache: Optional[tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]] = None,
        val_sensors: Optional[np.ndarray] = None,
        val_failure_types: Optional[np.ndarray] = None,
    ) -> tuple["ProcessCorrelationAgent", list[WaferAnalysis]]:
        """Fit baseline, global signature map, and attribution model strictly on train."""
        labels = [str(x) for x in failure_types]
        wids = [f"TR{i:04d}" for i in range(len(sensors))] if wafer_ids is None else [str(x) for x in wafer_ids]

        if precomputed_cache is None:
            all_levels, all_raws, all_miss = _precompute_cycles(sensors, channels)
        else:
            all_levels, all_raws, all_miss = precomputed_cache

        healthy_mask = np.array([lab == "none" for lab in labels], dtype=bool)
        baseline, _, _ = fit_healthy_baseline(
            sensors[healthy_mask],
            channels,
            precomputed=(all_levels[healthy_mask], all_raws[healthy_mask]),
        )

        analyses = [
            analyze_wafer_telemetry(
                sensors[i],
                baseline,
                wafer_id=wids[i],
                precomputed=(all_levels[i], all_raws[i], all_miss[i]),
            )
            for i in range(len(sensors))
        ]
        signature_map, indistinguishable = discover_class_signatures(
            analyses,
            labels,
            channels,
            separability_threshold=separability_threshold,
        )

        if backend == "xgb":
            val_analyses = None
            val_labels = None
            if val_sensors is not None and val_failure_types is not None:
                v_lv, v_rw, v_ms = _precompute_cycles(val_sensors, channels)
                val_labels = [str(x) for x in val_failure_types]
                val_analyses = [
                    analyze_wafer_telemetry(
                        val_sensors[i],
                        baseline,
                        wafer_id=f"VA{i:04d}",
                        precomputed=(v_lv[i], v_rw[i], v_ms[i]),
                    )
                    for i in range(len(val_sensors))
                ]
            model: AttributionProtocol = fit_xgb_model(
                analyses,
                labels,
                indistinguishable_classes=indistinguishable,
                channels=channels,
                params=xgb_params,
                num_boost_round=num_boost_round,
                balanced_weights=balanced_weights,
                val_analyses=val_analyses,
                val_labels=val_labels,
            )
        elif backend == "linear":
            model = fit_softmax_model(
                analyses,
                labels,
                indistinguishable_classes=indistinguishable,
                l2_reg=l2_reg,
            )
        else:
            raise ValueError(f"Unknown backend: {backend}")

        return cls(
            baseline=baseline,
            model=model,
            signature_map=signature_map,
            backend=backend,
        ), analyses

    @classmethod
    def fit_from_npz(
        cls,
        train_npz_path: str | Path,
        backend: str = "xgb",
        val_npz_path: Optional[str | Path] = None,
        **kwargs: Any,
    ) -> tuple["ProcessCorrelationAgent", list[WaferAnalysis], list[str]]:
        """Load strictly `sensors`, `channels`, `failureType`, `wafer_id` from `.npz`."""
        d = np.load(train_npz_path, allow_pickle=True)
        sensors = d["sensors"]
        channels = [str(c) for c in d["channels"]]
        failure_types = d["failureType"]
        wafer_ids = d["wafer_id"] if "wafer_id" in d.files else None

        val_sensors = None
        val_ft = None
        if val_npz_path is not None:
            vd = np.load(val_npz_path, allow_pickle=True)
            val_sensors = vd["sensors"]
            val_ft = vd["failureType"]

        agent, analyses = cls.fit_from_arrays(
            sensors,
            channels,
            failure_types,
            wafer_ids=wafer_ids,
            backend=backend,
            val_sensors=val_sensors,
            val_failure_types=val_ft,
            **kwargs,
        )
        return agent, analyses, [str(x) for x in failure_types]

    def _model_features(self, analysis: WaferAnalysis) -> dict[str, float]:
        if isinstance(self.model, XGBShapAttributionModel):
            return analysis.ml_features
        return analysis.feature_vector

    def analyze_wafer(
        self,
        sensors_run: np.ndarray,
        wafer_id: str = "UNKNOWN",
        top_k: int = 5,
        with_narrative: bool = False,
        llm_client: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Analyze one `(3000, 10)` wafer run and return the lean 8-key JSON."""
        analysis = analyze_wafer_telemetry(sensors_run, self.baseline, wafer_id=wafer_id)
        attribution = self.model.explain_one(self._model_features(analysis), top_k=top_k)
        evidence = build_evidence_json(analysis, attribution, top_k=top_k)
        if with_narrative:
            if self.translator is not None and llm_client is None:
                evidence["narrative"] = self.translator(evidence)
            else:
                evidence["narrative"] = translate_evidence_with_llm(evidence, llm_client=llm_client)
        return evidence

    def save(self, out_dir: str | Path) -> None:
        """Save cloud-deployable bundle: (`xgb_model.ubj` + `baseline.npz` + `metadata.json`)."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        if isinstance(self.model, XGBShapAttributionModel):
            # Clean cloud-safe deployment bundle (NO pickle!).
            self.model.save_ubj(out / "xgb_model.ubj")
            np.savez_compressed(out / "baseline.npz", **self.baseline.to_arrays())
            metadata = {
                "version": BUNDLE_VERSION,
                "backend": "xgb",
                "model_file": "xgb_model.ubj",
                "baseline_file": "baseline.npz",
                "channels": list(self.baseline.channels),
                "feature_names": self.model.feature_names,
                "target_groups": self.model.target_groups,
                "indistinguishable_classes": self.model.indistinguishable_classes,
                "xgb_params": self.model.params,
                "channel_thresholds": self.baseline.channel_thresholds,
            }
            (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            (out / "signature_map.json").write_text(
                json.dumps(
                    {
                        "channel_thresholds": self.baseline.channel_thresholds,
                        "signature_map": self.signature_map,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        else:
            arrays = {}
            arrays.update(self.baseline.to_arrays())
            arrays.update(self.model.to_arrays())
            np.savez_compressed(out / "baseline_and_model.npz", **arrays)
            meta = {
                "version": "1.0.0",
                "backend": "linear",
                "channel_thresholds": self.baseline.channel_thresholds,
                "signature_map": self.signature_map,
            }
            (out / "signature_map.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, artifact_dir: str | Path) -> "ProcessCorrelationAgent":
        """Load cloud-deployable XGBoost bundle if present, else fallback to v1 linear bundle."""
        d = Path(artifact_dir)
        meta_path = d / "metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("backend") == "xgb" and (d / meta["model_file"]).exists():
                bl_raw = np.load(d / meta["baseline_file"], allow_pickle=True)
                bl_arrays = {k: bl_raw[k] for k in bl_raw.files}
                baseline = HealthyBaseline.from_arrays(bl_arrays, meta["channel_thresholds"])
                model = XGBShapAttributionModel.load_ubj(
                    d / meta["model_file"],
                    feature_names=meta["feature_names"],
                    target_groups=meta["target_groups"],
                    indistinguishable_classes=meta["indistinguishable_classes"],
                    channels=meta["channels"],
                    params=meta.get("xgb_params", {}),
                )
                sig_meta = json.loads((d / "signature_map.json").read_text(encoding="utf-8")) if (d / "signature_map.json").exists() else {"signature_map": {}}
                return cls(baseline=baseline, model=model, signature_map=sig_meta["signature_map"], backend="xgb")

        # Legacy v1 bundle compatibility.
        raw = np.load(d / "baseline_and_model.npz", allow_pickle=True)
        arrays = {k: raw[k] for k in raw.files}
        sig_meta = json.loads((d / "signature_map.json").read_text(encoding="utf-8"))
        baseline = HealthyBaseline.from_arrays(arrays, sig_meta["channel_thresholds"])
        model = InterpretableAttributionModel.from_arrays(arrays)
        return cls(baseline=baseline, model=model, signature_map=sig_meta["signature_map"], backend="linear")


def stratified_train_cv(
    sensors: np.ndarray,
    channels: list[str],
    failure_types: np.ndarray,
    n_folds: int = 5,
    seed: int = 42,
    backend: str = "xgb",
    l2_reg: float = 4.0,
) -> dict[str, Any]:
    """Run honest k-fold CV strictly INSIDE `train.npz` (never touches val/test!)."""
    labels = [str(x) for x in failure_types]
    rng = np.random.default_rng(seed)

    folds = np.zeros(len(labels), dtype=int)
    for cls in sorted(set(labels)):
        idx = np.where(np.array(labels) == cls)[0]
        rng.shuffle(idx)
        for pos, row_idx in enumerate(idx):
            folds[row_idx] = pos % n_folds

    y_true_group: list[str] = []
    y_pred_group: list[str] = []
    all_levels, all_raws, all_miss = _precompute_cycles(sensors, channels)

    for fold in range(n_folds):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]
        agent, _ = ProcessCorrelationAgent.fit_from_arrays(
            sensors[tr_idx],
            channels,
            failure_types[tr_idx],
            backend=backend,
            l2_reg=l2_reg,
            precomputed_cache=(
                all_levels[tr_idx],
                all_raws[tr_idx],
                [all_miss[i] for i in tr_idx],
            ),
        )
        indist = set(agent.model.indistinguishable_classes)
        for i in va_idx:
            an = analyze_wafer_telemetry(
                sensors[i],
                agent.baseline,
                wafer_id=f"CV{i}",
                precomputed=(all_levels[i], all_raws[i], all_miss[i]),
            )
            pred = agent.model.explain_one(agent._model_features(an))["top_hypothesis"]
            raw = labels[i]
            y_true_group.append(NO_ETCH_GROUP if raw in indist else raw)
            y_pred_group.append(pred)
        print(f"      CV fold {fold + 1}/{n_folds} done.", flush=True)

    groups = sorted(set(y_true_group) | set(y_pred_group))
    per_group: dict[str, dict[str, float]] = {}
    f1s = []
    for g in groups:
        tp = sum(t == g and p == g for t, p in zip(y_true_group, y_pred_group))
        fp = sum(t != g and p == g for t, p in zip(y_true_group, y_pred_group))
        fn = sum(t == g and p != g for t, p in zip(y_true_group, y_pred_group))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12) if (prec + rec) > 0 else 0.0
        sup = sum(t == g for t in y_true_group)
        per_group[g] = {
            "precision": round(prec, 3),
            "recall": round(rec, 3),
            "f1": round(f1, 3),
            "support": sup,
        }
        f1s.append(f1)

    acc = sum(t == p for t, p in zip(y_true_group, y_pred_group)) / max(len(y_true_group), 1)
    return {
        "backend": backend,
        "n_folds": n_folds,
        "overall_group_accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_group": per_group,
    }
