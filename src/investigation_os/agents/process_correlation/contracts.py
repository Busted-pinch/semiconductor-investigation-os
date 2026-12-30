"""Modular contracts and configuration for the Process Correlation Agent.

Defines pluggable interfaces so any teammate can swap components (e.g. compare
XGBoost+TreeSHAP against L2-softmax, or swap the live LLM via `llm_client.py`)
without modifying the orchestrator, tool layer, or downstream agents.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class AnalysisConfig:
    """Centralized, reproducible settings for signal analysis & attribution."""

    cycles: int = 100
    samples_per_cycle: int = 30
    hz: int = 5
    startup_end_cycle: int = 10       # exclude first 60 s startup transient
    steady_end_cycle: int = 99        # exclude final 6 s recipe shutdown ramp-down
    envelope_quantile: float = 99.0   # healthy per-channel envelope percentile
    envelope_margin: float = 1.15     # multiplier above healthy envelope to flag abnormal
    separability_cohen_d: float = 0.50
    top_k_ranking: int = 5            # default entries returned in `ranking_list`
    l2_reg: float = 4.0


class AttributionProtocol(Protocol):
    """Any interpretable attribution model returning class predictions & SHAP/driver scores."""

    target_groups: list[str]
    indistinguishable_classes: list[str]

    def explain_one(self, feature_dict: dict[str, float], top_k: int = 5) -> dict[str, Any]:
        ...


class TranslatorProtocol(Protocol):
    """Any translator converting structured Evidence JSON into plain-English fields."""

    def __call__(self, evidence: dict[str, Any]) -> dict[str, str]:
        ...
