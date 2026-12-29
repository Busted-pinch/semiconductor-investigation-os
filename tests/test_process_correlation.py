"""Smoke & contract tests for the Process Correlation Agent (stdlib unittest)."""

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

    def test_single_wafer_schema_and_no_leakage(self) -> None:
        ev = self.agent.analyze_wafer(self.sensors[0], wafer_id=self.wafer_ids[0], with_narrative=False)
        for key in (
            "wafer_id",
            "overall_status",
            "data_quality",
            "multivariate_anomaly_score",
            "multivariate_anomaly_flag",
            "abnormal_sensors",
            "normal_sensors",
            "missing_sensors",
            "sensor_relationships",
            "attribution",
            "kg_triples",
        ):
            self.assertIn(key, ev)
        self.assertNotIn("narrative", ev)
        self.assertNotIn("location", ev)
        self.assertNotIn("location_coordinates", ev)
        self.assertNotIn("masks", ev)
        total_ch = len(ev["abnormal_sensors"]) + len(ev["normal_sensors"]) + len(ev["missing_sensors"])
        self.assertEqual(total_ch, 10)

    def test_kg_graph_builds_from_evidence(self) -> None:
        evs = [
            self.agent.analyze_wafer(self.sensors[i], wafer_id=self.wafer_ids[i], with_narrative=False)
            for i in range(5)
        ]
        kg = to_networkx_graph(evs)
        self.assertGreater(kg.number_of_nodes(), 0)
        self.assertGreater(kg.number_of_edges(), 0)

    def test_llm_translator_fails_loudly_without_client(self) -> None:
        ev = self.agent.analyze_wafer(self.sensors[0], wafer_id=self.wafer_ids[0], with_narrative=False)
        with self.assertRaises(ValueError):
            translate_evidence_with_llm(ev, llm_client=None)

    def test_exports_are_pure_json_without_narrative(self) -> None:
        sample_export = PC_EXPORTS_DIR / "sample50_evidence.jsonl"
        self.assertTrue(sample_export.exists())
        with sample_export.open(encoding="utf-8") as fh:
            first = json.loads(fh.readline())
        self.assertNotIn("narrative", first)
        self.assertNotIn("location_coordinates", first)
        self.assertTrue((PC_EXPORTS_DIR / "global_prompt_for_llm.txt").exists())


if __name__ == "__main__":
    unittest.main()
