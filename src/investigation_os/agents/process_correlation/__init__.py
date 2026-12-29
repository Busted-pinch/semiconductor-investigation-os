"""Process Correlation Agent package.

Strict scope:
- Uses ONLY synthetic `.npz` telemetry (`sensors`, `channels`, and `failureType` as training target).
- Never uses BOSCH `.nc` files, SECOM, raw WM-811K, `location`, `location_coordinates`,
  `masks`, `controls`, or injected CSV answer-key columns as model inputs.
- Fits strictly on `train.npz` only.
"""

from .agent import ProcessCorrelationAgent
from .contracts import AnalysisConfig, AttributionProtocol, TranslatorProtocol
from .evidence import build_evidence_json, render_deterministic_summary, to_networkx_graph

__all__ = [
    "AnalysisConfig",
    "AttributionProtocol",
    "ProcessCorrelationAgent",
    "TranslatorProtocol",
    "build_evidence_json",
    "render_deterministic_summary",
    "to_networkx_graph",
]
