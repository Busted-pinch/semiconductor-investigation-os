"""Modular contracts and configuration for the Process Correlation Agent.

Defines pluggable interfaces so any teammate can swap components (e.g. replace
the pure-NumPy L2-softmax attribution model with XGBoost+SHAP, or swap the
offline summary renderer for a live LLM via `llm_client.py`) without modifying
the orchestrator or downstream agents.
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
    l2_reg: float = 4.0


class AttributionProtocol(Protocol):
    """Any interpretable attribution model returning ranked hypotheses & drivers."""

    target_groups: list[str]
    indistinguishable_classes: list[str]

    def explain_one(self, feature_dict: dict[str, float], top_k: int = 5) -> dict[str, Any]:
        ...

    def to_arrays(self) -> dict[str, Any]:
        ...


class TranslatorProtocol(Protocol):
    """Any translator converting structured Evidence JSON into plain-English fields."""

    def __call__(self, evidence: dict[str, Any]) -> dict[str, str]:
        ...
