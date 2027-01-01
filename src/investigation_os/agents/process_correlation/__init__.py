"""Process Correlation Agent package.

STUDY GUIDE — WHAT THIS FILE ADDS & WHY IT IS NEEDED:
- Motive: In Python, `__init__.py` marks a folder as an importable software package and lists
  the main public classes/functions (`__all__`) that outside scripts or other agents are
  supposed to use. That way, other files can simply write:
      `from investigation_os.agents.process_correlation import ProcessCorrelationAgent`
  without needing to remember which internal sub-file each piece lives in.

Strict scope:
- Uses ONLY synthetic `.npz` telemetry (`sensors`, `channels`, and `failureType` as training target).
- Never uses BOSCH `.nc` files, SECOM, raw WM-811K, `location`, `location_coordinates`,
  `masks`, `controls`, or injected CSV answer-key columns as model inputs.
- Saves a cloud-deployable bundle: `xgb_model.ubj`, `baseline.npz`, `metadata.json`.
"""

from .agent import ProcessCorrelationAgent
from .contracts import AnalysisConfig, AttributionProtocol, TranslatorProtocol
from .evidence import build_evidence_json, to_kg_triples, to_networkx_graph
from .tools import ProcessCorrelationToolbox, get_tool_specs

__all__ = [
    "AnalysisConfig",
    "AttributionProtocol",
    "ProcessCorrelationAgent",
    "ProcessCorrelationToolbox",
    "TranslatorProtocol",
    "build_evidence_json",
    "get_tool_specs",
    "to_kg_triples",
    "to_networkx_graph",
]
