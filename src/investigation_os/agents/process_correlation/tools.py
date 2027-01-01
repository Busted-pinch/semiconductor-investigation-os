"""Tool-calling layer for LLM agents (compatible with `llm_client.ToolSpec`).

STUDY GUIDE — WHAT THIS FILE ADDS & WHY IT IS NEEDED:
- Motive: One wafer has 30,000 raw sensor numbers (`3,000 time rows x 10 sensors`). Paste
  30,000 numbers into a language model prompt and three bad things happen: it costs a lot of
  money, fills up the model's text limit, and the LLM makes arithmetic mistakes.
- Solution: Instead of dumping raw numbers into chat, we give the Coordinator / LLM two
  structured callable functions ("tools") managed by `ProcessCorrelationToolbox`:
    1. `analyze_process_run(wafer_id)` -> runs our fast Python + XGBoost agent behind the
       scenes and hands back ONLY the tiny 8-key JSON summary!
    2. `get_parameter_trace(wafer_id, parameter, start_s, end_s)` -> if the LLM wants to double-
       check one sensor around a specific spike (say `Pressure` from `90s` to `100s`), this fetches
       the exact 0.2-second readings, capped at 60 seconds (300 numbers max) so it stays tiny.

Exposes two lean, deterministic tools so an LLM or Coordinator Agent never reads
30,000 raw sensor numbers into its context window:
  1. `analyze_process_run(wafer_id)`
     Runs the cloud-deployable ML model on the wafer's full 10-minute (3000 x 10)
     telemetry and returns the compact 8-key JSON (`predicted_defect_class`,
     `ranking_list`, `correlations`, `normal_parameters`, `missing_parameters`).
  2. `get_parameter_trace(wafer_id, parameter, start_s, end_s)`
     Fetches exact 0.2 s raw readings for a short time window (capped at 60 s = 300
     points) when an agent wants to inspect a specific spike or transition up close.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .agent import ProcessCorrelationAgent
from .signals import HZ


def get_tool_specs() -> list[Any]:
    """Return `llm_client.ToolSpec` objects if `llm_client` is importable, else plain dicts."""
    specs = [
        {
            "name": "analyze_process_run",
            "description": (
                "Run the trained Process Correlation ML model on a wafer's full 10-minute "
                "(3000 x 10) sensor telemetry and return the compact ranked findings JSON."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "wafer_id": {"type": "string", "description": "Wafer ID, e.g. TB0042 or TR0008."},
                },
                "required": ["wafer_id"],
            },
        },
        {
            "name": "get_parameter_trace",
            "description": (
                "Fetch exact 0.2-second raw sensor readings for one parameter over a short "
                "time window (max 60 seconds) to verify a specific anomaly timestamp."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "wafer_id": {"type": "string"},
                    "parameter": {"type": "string", "description": "Exact channel name, e.g. Pressure."},
                    "start_s": {"type": "number", "description": "Start time in seconds (0 to 600)."},
                    "end_s": {"type": "number", "description": "End time in seconds (max 60s window)."},
                },
                "required": ["wafer_id", "parameter", "start_s", "end_s"],
            },
        },
    ]
    try:
        from investigation_os.llm_client import ToolSpec
        return [ToolSpec(**s) for s in specs]
    except Exception:
        return specs


class ProcessCorrelationToolbox:
    """In-memory or `.npz`-backed tool dispatcher for `analyze_process_run` & `get_parameter_trace`."""

    def __init__(
        self,
        agent: ProcessCorrelationAgent,
        npz_paths: list[str | Path],
    ):
        self.agent = agent
        self._index: dict[str, tuple[Path, int]] = {}
        self._channels: list[str] = list(agent.baseline.channels)
        self._cache: dict[Path, np.ndarray] = {}
        for p in npz_paths:
            path = Path(p)
            if not path.exists():
                continue
            with np.load(path, allow_pickle=True) as d:
                wids = [str(x) for x in d["wafer_id"]]
                for row_idx, wid in enumerate(wids):
                    self._index[wid] = (path, row_idx)

    def _get_run(self, wafer_id: str) -> np.ndarray:
        if wafer_id not in self._index:
            raise KeyError(f"Unknown wafer_id: {wafer_id}")
        path, row_idx = self._index[wafer_id]
        if path not in self._cache:
            with np.load(path, allow_pickle=True) as d:
                self._cache[path] = d["sensors"]
        return self._cache[path][row_idx]

    def analyze_process_run(self, wafer_id: str, top_k: int = 5) -> dict[str, Any]:
        run = self._get_run(wafer_id)
        return self.agent.analyze_wafer(run, wafer_id=wafer_id, top_k=top_k)

    def get_parameter_trace(
        self,
        wafer_id: str,
        parameter: str,
        start_s: float,
        end_s: float,
        max_window_s: float = 60.0,
    ) -> dict[str, Any]:
        if parameter not in self._channels:
            raise ValueError(f"Unknown parameter '{parameter}'. Valid: {self._channels}")
        start_s = max(0.0, float(start_s))
        end_s = min(600.0, float(end_s))
        if end_s <= start_s:
            raise ValueError("end_s must be greater than start_s.")
        if (end_s - start_s) > max_window_s:
            end_s = start_s + max_window_s

        run = self._get_run(wafer_id)
        ch_idx = self._channels.index(parameter)
        a = int(round(start_s * HZ))
        b = min(len(run), int(round(end_s * HZ)) + 1)
        col = run[a:b, ch_idx]
        points = [
            {"t_s": round((a + k) / HZ, 1), "value": None if np.isnan(v) else round(float(v), 4)}
            for k, v in enumerate(col)
        ]
        return {
            "wafer_id": wafer_id,
            "parameter": parameter,
            "start_s": round(a / HZ, 1),
            "end_s": round((b - 1) / HZ, 1),
            "sample_count": len(points),
            "points": points,
        }

    def dispatch(self, name: str, arguments: dict[str, Any]) -> str:
        """Execute a tool call by name and return JSON string for `ToolResult.content`."""
        if name == "analyze_process_run":
            return json.dumps(self.analyze_process_run(**arguments))
        if name == "get_parameter_trace":
            return json.dumps(self.get_parameter_trace(**arguments))
        raise ValueError(f"Unknown tool: {name}")
