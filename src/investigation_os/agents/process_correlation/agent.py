"""Orchestrator for the train-only Process Correlation Agent."""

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


class ProcessCorrelationAgent:
    """Learns strictly from `train.npz` and explains every wafer's telemetry."""

    def __init__(
        self,
        baseline: HealthyBaseline,
        model: AttributionProtocol,
        signature_map: dict[str, Any],
        translator: Optional[TranslatorProtocol] = None,
    ):
        self.baseline = baseline
        self.model = model
        self.signature_map = signature_map
        self.translator = translator

    @classmethod
    def fit_from_arrays(
        cls,
        sensors: np.ndarray,
        channels: list[str],
        failure_types: np.ndarray,
        wafer_ids: Optional[np.ndarray] = None,
        l2_reg: float = 4.0,
        separability_threshold: float = 0.50,
        precomputed_cache: Optional[tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]] = None,
    ) -> tuple["ProcessCorrelationAgent", list[WaferAnalysis]]:
        """Fit baseline, global signature map, and interpretable attribution model.

        Strict boundary: accepts ONLY `sensors`, `channels`, and `failure_types` target.
        """
        labels = [str(x) for x in failure_types]
        if wafer_ids is None:
            wids = [f"TR{i:04d}" for i in range(len(sensors))]
        else:
            wids = [str(x) for x in wafer_ids]

        if precomputed_cache is None:
            all_levels = np.empty((len(sensors), 100, len(channels)), dtype=np.float64)
            all_raws = np.empty((len(sensors), 100, len(channels)), dtype=np.float64)
            all_miss: list[dict[str, Any]] = []
            for i in range(len(sensors)):
                all_miss.append(inspect_missingness(sensors[i], channels))
                lv, rw, _ = reduce_to_cycles(sensors[i], channels)
                all_levels[i] = lv
                all_raws[i] = rw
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
        model = fit_softmax_model(
            analyses,
            labels,
            indistinguishable_classes=indistinguishable,
            l2_reg=l2_reg,
        )
        return cls(baseline=baseline, model=model, signature_map=signature_map), analyses

    @classmethod
    def fit_from_npz(
        cls,
        train_npz_path: str | Path,
        l2_reg: float = 4.0,
        separability_threshold: float = 0.50,
    ) -> tuple["ProcessCorrelationAgent", list[WaferAnalysis], list[str]]:
        """Load strictly `sensors`, `channels`, `failureType`, `wafer_id` from `train.npz`."""
        d = np.load(train_npz_path, allow_pickle=True)
        # Intentionally NEVER touches location_coordinates, masks, controls, or CSVs!
        sensors = d["sensors"]
        channels = [str(c) for c in d["channels"]]
        failure_types = d["failureType"]
        wafer_ids = d["wafer_id"] if "wafer_id" in d.files else None
        agent, analyses = cls.fit_from_arrays(
            sensors,
            channels,
            failure_types,
            wafer_ids=wafer_ids,
            l2_reg=l2_reg,
            separability_threshold=separability_threshold,
        )
        return agent, analyses, [str(x) for x in failure_types]

    def analyze_wafer(
        self,
        sensors_run: np.ndarray,
        wafer_id: str = "UNKNOWN",
        with_narrative: bool = True,
        llm_client: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Analyze one `(3000, 10)` wafer and return structured Evidence JSON (+ optional NLP)."""
        analysis = analyze_wafer_telemetry(sensors_run, self.baseline, wafer_id=wafer_id)
        attribution = self.model.explain_one(analysis.feature_vector)
        evidence = build_evidence_json(analysis, attribution)
        if with_narrative:
            if self.translator is not None and llm_client is None:
                evidence["narrative"] = self.translator(evidence)
            else:
                evidence["narrative"] = translate_evidence_with_llm(evidence, llm_client=llm_client)
        return evidence

    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        arrays = {}
        arrays.update(self.baseline.to_arrays())
        arrays.update(self.model.to_arrays())
        np.savez_compressed(out / "baseline_and_model.npz", **arrays)
        meta = {
            "channel_thresholds": self.baseline.channel_thresholds,
            "signature_map": self.signature_map,
        }
        (out / "signature_map.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, artifact_dir: str | Path) -> "ProcessCorrelationAgent":
        d = Path(artifact_dir)
        raw = np.load(d / "baseline_and_model.npz", allow_pickle=True)
        arrays = {k: raw[k] for k in raw.files}
        meta = json.loads((d / "signature_map.json").read_text(encoding="utf-8"))
        baseline = HealthyBaseline.from_arrays(arrays, meta["channel_thresholds"])
        model = InterpretableAttributionModel.from_arrays(arrays)
        return cls(baseline=baseline, model=model, signature_map=meta["signature_map"])


def stratified_train_cv(
    sensors: np.ndarray,
    channels: list[str],
    failure_types: np.ndarray,
    n_folds: int = 5,
    seed: int = 42,
    l2_reg: float = 4.0,
) -> dict[str, Any]:
    """Run honest k-fold CV strictly INSIDE `train.npz` (never touches val/test!)."""
    labels = [str(x) for x in failure_types]
    rng = np.random.default_rng(seed)

    # Stratified fold assignment across raw classes.
    folds = np.zeros(len(labels), dtype=int)
    for cls in sorted(set(labels)):
        idx = np.where(np.array(labels) == cls)[0]
        rng.shuffle(idx)
        for pos, row_idx in enumerate(idx):
            folds[row_idx] = pos % n_folds

    y_true_group: list[str] = []
    y_pred_group: list[str] = []
    abn_by_raw: dict[str, list[bool]] = {c: [] for c in sorted(set(labels))}

    # Pre-reduce each wafer independently ONCE (zero cross-wafer leakage).
    all_levels = np.empty((len(sensors), 100, len(channels)), dtype=np.float64)
    all_raws = np.empty((len(sensors), 100, len(channels)), dtype=np.float64)
    all_miss: list[dict[str, Any]] = []
    for i in range(len(sensors)):
        all_miss.append(inspect_missingness(sensors[i], channels))
        lv, rw, _ = reduce_to_cycles(sensors[i], channels)
        all_levels[i] = lv
        all_raws[i] = rw

    for fold in range(n_folds):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]
        agent, _ = ProcessCorrelationAgent.fit_from_arrays(
            sensors[tr_idx],
            channels,
            failure_types[tr_idx],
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
            pred = agent.model.explain_one(an.feature_vector)["top_hypothesis"]
            raw = labels[i]
            true_g = NO_ETCH_GROUP if raw in indist else raw
            y_true_group.append(true_g)
            y_pred_group.append(pred)
            abn_by_raw[raw].append(bool(an.abnormal_sensors) or an.multivariate_anomaly_flag)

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
        "n_folds": n_folds,
        "overall_group_accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_group": per_group,
        "anomaly_flag_rate_by_raw_class": {
            c: round(float(np.mean(v)), 3) for c, v in abn_by_raw.items()
        },
    }
