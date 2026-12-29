"""Fit the Process Correlation Agent strictly on `train.npz` ONLY.

Never reads `val.npz`, `test_balanced.npz`, `test_realistic.npz`, BOSCH `.nc` files,
location fields, controls, masks, or CSV answer-key columns during fitting.

Usage:
    python scripts/fit_process_correlation.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from investigation_os.agents.process_correlation import (
    ProcessCorrelationAgent,
    to_networkx_graph,
)
from investigation_os.agents.process_correlation.agent import stratified_train_cv
from investigation_os.paths import PC_ARTIFACTS_DIR, SYNTHETIC_DIR


def main() -> None:
    train_npz = SYNTHETIC_DIR / "train.npz"
    out_dir = PC_ARTIFACTS_DIR

    t0 = time.perf_counter()
    print(f"[1/4] Loading & fitting strictly on {train_npz.name} ...")
    agent, analyses, labels = ProcessCorrelationAgent.fit_from_npz(train_npz)
    agent.save(out_dir)
    print(f"      Done in {time.perf_counter() - t0:.1f}s -> saved artifacts to {out_dir}")

    sig = agent.signature_map
    print("\n[2/4] Discovered Telemetry-to-Defect Signature Map (TRAIN ONLY):")
    print("      Separable etch classes     :", sig["separable_etch_classes"])
    print("      Indistinguishable from none:", sig["indistinguishable_from_none"])
    for cls, info in sig["classes"].items():
        abn_txt = ", ".join(
            f"{c['channel']}({int(c['anomaly_rate']*100)}%)"
            for c in info["enriched_abnormal_channels"][:3]
        ) or "none"
        norm_cnt = len(info["reliably_normal_channels"])
        rel_txt = info["top_sensor_relationships"][0]["relationship"] if info["top_sensor_relationships"] else "none"
        print(
            f"      - {cls:10s} (n={info['train_count']:3d}, d={info['max_effect_size_vs_none']:.2f}): "
            f"abn=[{abn_txt}] | norm={norm_cnt}ch | top_rel={rel_txt}"
        )

    print("\n[3/4] Honest 5-fold CV strictly INSIDE train.npz ...")
    d = np.load(train_npz, allow_pickle=True)
    cv = stratified_train_cv(d["sensors"], [str(c) for c in d["channels"]], d["failureType"])
    (out_dir / "train_cv_report.json").write_text(json.dumps(cv, indent=2), encoding="utf-8")
    print(f"      Group accuracy: {cv['overall_group_accuracy']:.3f} | Macro F1: {cv['macro_f1']:.3f}")
    for g, m in cv["per_group"].items():
        print(
            f"      - {g:18s} P={m['precision']:.3f} R={m['recall']:.3f} "
            f"F1={m['f1']:.3f} (n={m['support']})"
        )
    print("      Anomaly flag rate by raw class:", cv["anomaly_flag_rate_by_raw_class"])

    print("\n[4/4] Example per-wafer Evidence JSON + Narrative (from train.npz, zero leakage check):")
    # Reload fresh from artifacts to prove millisecond standalone inference works.
    loaded = ProcessCorrelationAgent.load(out_dir)
    sensors = d["sensors"]
    wids = d["wafer_id"]
    samples = []
    seen = set()
    for i, lab in enumerate(labels):
        if lab in ("Center", "Edge-Ring", "Edge-Loc", "Loc", "Random", "Donut", "none") and lab not in seen:
            seen.add(lab)
            ev = loaded.analyze_wafer(sensors[i], wafer_id=str(wids[i]), with_narrative=True)
            samples.append(ev)
            print(f"\n--- {ev['wafer_id']} (true_class={lab}) ---")
            print("  Summary  :", ev["narrative"]["executive_summary"])
            print("  Abnormal :", ev["narrative"]["abnormal_findings"])
            print("  Normal   :", ev["narrative"]["normal_ruling_out_evidence"])
            print("  Relations:", ev["narrative"]["sensor_relationships"])
            print("  Missing  :", ev["narrative"]["missing_data_caveat"])
            print("  Hypoth.  :", ev["narrative"]["supported_hypothesis"])
            if len(seen) == 7:
                break

    (out_dir / "sample_evidence_train.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
    kg = to_networkx_graph(samples)
    print(f"\nBuilt NetworkX KG preview: {kg.number_of_nodes()} nodes, {kg.number_of_edges()} edges.")
    print("Done. (val.npz, test_balanced.npz, and test_realistic.npz were NOT touched.)")


if __name__ == "__main__":
    main()
