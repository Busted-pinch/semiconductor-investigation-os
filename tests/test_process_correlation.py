"""Contract, schema, cloud-bundle, and tool-calling tests (stdlib unittest)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from investigation_os.agents.process_correlation import (
    ProcessCorrelationAgent,
    ProcessCorrelationToolbox,
    get_tool_specs,
    to_kg_triples,
    to_networkx_graph,
)
from investigation_os.agents.process_correlation.evidence import translate_evidence_with_llm
from investigation_os.paths import PC_ARTIFACTS_DIR, PC_EXPORTS_DIR, SYNTHETIC_DIR


class TestProcessCorrelationAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.agent = ProcessCorrelationAgent.load(PC_ARTIFACTS_DIR)
        data = np.load(SYNTHETIC_DIR / "sample50.npz", allow_pickle=True)
        cls.sensors = data["sensors"]
        cls.wafer_ids = [str(w) for w in data["wafer_id"]]

    def test_lean_8_key_schema_and_no_leakage(self) -> None:
        ev = self.agent.analyze_wafer(self.sensors[0], wafer_id=self.wafer_ids[0], top_k=5)
        expected = {
            "wafer_id",
            "status",
            "predicted_defect_class",
            "confidence",
            "ranking_list",
            "correlations",
            "normal_parameters",
            "missing_parameters",
        }
        self.assertEqual(set(ev.keys()), expected)
        self.assertIn(ev["status"], ("normal", "anomalous", "possible_blip"))
        self.assertGreaterEqual(len(ev["ranking_list"]), 5)
        for item in ev["ranking_list"]:
            self.assertEqual(
                set(item.keys()),
                {"rank", "parameter", "value", "confidence", "reasoning", "evidence"},
            )
            self.assertIsInstance(item["reasoning"], str)
            self.assertIsInstance(item["evidence"], str)

    def test_exact_value_matches_raw_dataset_or_null_for_dead(self) -> None:
        # Find a wafer with a dead channel in sample50 if any, else test live reading bounds.
        ev = self.agent.analyze_wafer(self.sensors[0], wafer_id=self.wafer_ids[0], top_k=5)
        missing = set(ev["missing_parameters"])
        channels = list(self.agent.baseline.channels)
        for item in ev["ranking_list"]:
            ch = item["parameter"]
            if ch in missing:
                self.assertIsNone(item["value"])
                self.assertIsNone(item["confidence"])
            else:
                col = self.sensors[0, :, channels.index(ch)]
                fin = col[np.isfinite(col)]
                # Rounded to 4 decimals must match an actual observed finite reading!
                self.assertTrue(np.any(np.isclose(fin, item["value"], atol=1e-3)))

    def test_kg_triples_and_graph_from_lean_schema(self) -> None:
        evs = [
            self.agent.analyze_wafer(self.sensors[i], wafer_id=self.wafer_ids[i], top_k=5)
            for i in range(5)
        ]
        triples = to_kg_triples(evs[0])
        self.assertTrue(len(triples) > 0)
        kg = to_networkx_graph(evs)
        self.assertGreater(kg.number_of_nodes(), 0)
        self.assertGreater(kg.number_of_edges(), 0)

    def test_tool_calling_layer(self) -> None:
        specs = get_tool_specs()
        self.assertEqual(len(specs), 2)
        toolbox = ProcessCorrelationToolbox(self.agent, [SYNTHETIC_DIR / "sample50.npz"])
        res_json = toolbox.dispatch("analyze_process_run", {"wafer_id": self.wafer_ids[0]})
        parsed = json.loads(res_json)
        self.assertEqual(parsed["wafer_id"], self.wafer_ids[0])
        self.assertIn("ranking_list", parsed)

        trace_json = toolbox.dispatch(
            "get_parameter_trace",
            {"wafer_id": self.wafer_ids[0], "parameter": "Pressure", "start_s": 90, "end_s": 100},
        )
        trace = json.loads(trace_json)
        self.assertEqual(trace["parameter"], "Pressure")
        self.assertEqual(trace["sample_count"], 51)  # 10s @ 5Hz inclusive

    def test_llm_translator_fails_loudly_without_client(self) -> None:
        ev = self.agent.analyze_wafer(self.sensors[0], wafer_id=self.wafer_ids[0])
        with self.assertRaises(ValueError):
            translate_evidence_with_llm(ev, llm_client=None)

    def test_exports_use_lean_schema_without_narrative(self) -> None:
        sample_export = PC_EXPORTS_DIR / "sample50_evidence.jsonl"
        self.assertTrue(sample_export.exists())
        with sample_export.open(encoding="utf-8") as fh:
            first = json.loads(fh.readline())
        self.assertIn("predicted_defect_class", first)
        self.assertIn("ranking_list", first)
        self.assertNotIn("narrative", first)
        self.assertNotIn("location_coordinates", first)


if __name__ == "__main__":
    unittest.main()
