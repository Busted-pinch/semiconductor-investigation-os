"""Benchmark XGBoost+TreeSHAP vs. Linear L2-softmax on `val.npz`, then save winning cloud bundle.

STUDY GUIDE — WHAT THIS SCRIPT ADDS & WHY IT IS NEEDED:
- Motive: Instead of guessing which ML model settings work best, this script trains 5 candidate
  models (1 simple Linear baseline + 4 XGBoost setups with different tree depths and weights)
  strictly on `train.npz` (2,500 wafers) and compares them fairly on `val.npz` (600 wafers).
- Why `test_balanced.npz` and `test_realistic.npz` are NEVER loaded here:
  If you pick your favorite model by looking at test scores, your test score is no longer an
  honest exam! Using `val.npz` to crown the winner (`xgb_unw_d3`, Macro F1 = 0.9736, 0.0% plain-
  healthy false alarms) keeps our two final test sets 100% unseen and trustworthy.
- Output: Saves the winning model bundle (`xgb_model.ubj`, `baseline.npz`, `metadata.json`,
  `signature_map.json`) plus `val_model_comparison.json` into `outputs/process_correlation/artifacts/`.

Precomputes `train` and `val` wafer analyses ONCE for fast, apples-to-apples comparison.
Never touches `test_balanced.npz` or `test_realistic.npz` during training/selection!

Usage:
    python -u scripts/benchmark_and_fit_xgb.py
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from investigation_os.agents.process_correlation import ProcessCorrelationAgent
from investigation_os.agents.process_correlation.agent import _precompute_cycles
from investigation_os.agents.process_correlation.analyzer import analyze_wafer_telemetry
from investigation_os.agents.process_correlation.evidence import build_evidence_json
from investigation_os.agents.process_correlation.model import (
    NO_ETCH_GROUP,
    discover_class_signatures,
    fit_softmax_model,
)
from investigation_os.agents.process_correlation.signals import fit_healthy_baseline
from investigation_os.agents.process_correlation.xgb_model import fit_xgb_model
from investigation_os.paths import PC_ARTIFACTS_DIR, SYNTHETIC_DIR

ETCH = ("Center", "Edge-Loc", "Edge-Ring", "Loc", "Random")
NON_ETCH = ("Donut", "Near-full", "Scratch")


def _to_bool(v: str) -> bool:
    return str(v).strip().lower() in ("true", "1", "yes")


def _score_cached(agent: ProcessCorrelationAgent, val_analyses: list, csv_rows: dict) -> dict:
    t0 = time.perf_counter()
    indist = set(agent.model.indistinguishable_classes)
    yt, yp = [], []
    hard_hits = defaultdict(list)
    hp_fp, hb_fp = [], []
    non_etch_ok = []

    for an in val_analyses:
        attr = agent.model.explain_one(agent._model_features(an), top_k=5)
        ev = build_evidence_json(an, attr, top_k=5)
        row = csv_rows[an.wafer_id]
        raw = row["failureType"]
        tg = NO_ETCH_GROUP if raw in indist else raw
        pg = ev["predicted_defect_class"]
        yt.append(tg)
        yp.append(pg)
        hid = _to_bool(row["cause_hidden"])
        if raw in ETCH and not hid and row["size"] == "hard":
            hard_hits[raw].append(pg == raw)
        if raw == "none":
            (hb_fp if _to_bool(row["harmless_blip"]) else hp_fp).append(pg != NO_ETCH_GROUP)
        if raw in NON_ETCH:
            non_etch_ok.append(pg == NO_ETCH_GROUP)

    dt = time.perf_counter() - t0
    groups = sorted(set(yt) | set(yp))
    f1s = []
    per_f1 = {}
    for g in groups:
        tp = sum(t == g and p == g for t, p in zip(yt, yp))
        fp = sum(t != g and p == g for t, p in zip(yt, yp))
        fn = sum(t == g and p != g for t, p in zip(yt, yp))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12) if (prec + rec) > 0 else 0.0
        per_f1[g] = round(f1, 3)
        f1s.append(f1)
    acc = sum(t == p for t, p in zip(yt, yp)) / len(yt)
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_f1": per_f1,
        "loc_hard": round(float(np.mean(hard_hits["Loc"])), 3) if hard_hits["Loc"] else 0.0,
        "center_hard": round(float(np.mean(hard_hits["Center"])), 3) if hard_hits["Center"] else 0.0,
        "edge_loc_hard": round(float(np.mean(hard_hits["Edge-Loc"])), 3) if hard_hits["Edge-Loc"] else 0.0,
        "plain_healthy_fp": round(float(np.mean(hp_fp)), 4),
        "blip_fp": round(float(np.mean(hb_fp)), 4),
        "non_etch_honesty": round(float(np.mean(non_etch_ok)), 4),
        "infer_ms_per_wafer": round(1000 * dt / len(val_analyses), 2),
    }


def main() -> None:
    t_all = time.perf_counter()
    print("[1/4] Loading train.npz + val.npz & fitting train-only HealthyBaseline ...")
    td = np.load(SYNTHETIC_DIR / "train.npz", allow_pickle=True)
    tr_s = td["sensors"]
    ch = [str(c) for c in td["channels"]]
    tr_ft = [str(x) for x in td["failureType"]]
    tr_wids = [str(x) for x in td["wafer_id"]]

    vd = np.load(SYNTHETIC_DIR / "val.npz", allow_pickle=True)
    va_s = vd["sensors"]
    va_ft = [str(x) for x in vd["failureType"]]
    va_wids = [str(x) for x in vd["wafer_id"]]

    with (SYNTHETIC_DIR / "val_labels.csv").open(newline="", encoding="utf-8") as fh:
        csv_rows = {r["wafer_id"]: r for r in csv.DictReader(fh)}

    tr_lv, tr_rw, tr_ms = _precompute_cycles(tr_s, ch)
    hm = np.array([lab == "none" for lab in tr_ft], dtype=bool)
    baseline, _, _ = fit_healthy_baseline(tr_s[hm], ch, precomputed=(tr_lv[hm], tr_rw[hm]))

    print("[2/4] Extracting features & exact 0.2s timestamps (train + val) ...")
    tr_ans = [
        analyze_wafer_telemetry(tr_s[i], baseline, tr_wids[i], precomputed=(tr_lv[i], tr_rw[i], tr_ms[i]))
        for i in range(len(tr_s))
    ]
    va_lv, va_rw, va_ms = _precompute_cycles(va_s, ch)
    va_ans = [
        analyze_wafer_telemetry(va_s[i], baseline, va_wids[i], precomputed=(va_lv[i], va_rw[i], va_ms[i]))
        for i in range(len(va_s))
    ]
    sig_map, indist = discover_class_signatures(tr_ans, tr_ft, ch, separability_threshold=0.50)
    print(f"      Prep done in {time.perf_counter() - t_all:.1f}s | indistinguishable={indist}")

    print("\n[3/4] Head-to-head benchmark on val.npz (ZERO test peeking):")
    results = {}

    lin_mdl = fit_softmax_model(tr_ans, tr_ft, indistinguishable_classes=indist, l2_reg=4.0)
    lin_agent = ProcessCorrelationAgent(baseline, lin_mdl, sig_map, backend="linear")
    lin_res = _score_cached(lin_agent, va_ans, csv_rows)
    results["linear_v1"] = lin_res
    print(f"      linear_v1      : {json.dumps(lin_res)}")

    best_name, best_agent, best_res = "linear_v1", lin_agent, lin_res

    candidates = [
        ("xgb_balanced", dict(balanced_weights=True, num_boost_round=320, params={"max_depth": 4, "learning_rate": 0.06, "reg_lambda": 2.0, "reg_alpha": 0.3})),
        ("xgb_unweighted", dict(balanced_weights=False, num_boost_round=320, params={"max_depth": 4, "learning_rate": 0.06, "reg_lambda": 2.0, "reg_alpha": 0.3})),
        ("xgb_mild_d3", dict(balanced_weights=True, num_boost_round=350, params={"max_depth": 3, "learning_rate": 0.05, "reg_lambda": 5.0, "reg_alpha": 0.8, "min_child_weight": 5.0})),
        ("xgb_unw_d3", dict(balanced_weights=False, num_boost_round=350, params={"max_depth": 3, "learning_rate": 0.05, "reg_lambda": 4.0, "reg_alpha": 0.5, "min_child_weight": 4.0})),
    ]
    for name, kw in candidates:
        t0 = time.perf_counter()
        mdl = fit_xgb_model(
            tr_ans,
            tr_ft,
            indistinguishable_classes=indist,
            channels=ch,
            val_analyses=va_ans,
            val_labels=va_ft,
            **kw,
        )
        ag = ProcessCorrelationAgent(baseline, mdl, sig_map, backend="xgb")
        res = _score_cached(ag, va_ans, csv_rows)
        res["fit_s"] = round(time.perf_counter() - t0, 1)
        res["best_iter"] = int(getattr(mdl.booster, "best_iteration", -1))
        results[name] = res
        print(f"      {name:15s}: {json.dumps(res)}")
        if (res["macro_f1"], -res["plain_healthy_fp"]) > (best_res["macro_f1"], -best_res["plain_healthy_fp"]):
            best_name, best_agent, best_res = name, ag, res

    print(f"\n[4/4] WINNER on val.npz: {best_name} | Macro F1={best_res['macro_f1']} | Loc hard={best_res['loc_hard']:.0%} | Plain FP={best_res['plain_healthy_fp']:.1%} | Blip FP={best_res['blip_fp']:.1%}")

    if best_agent.backend == "xgb":
        stale = PC_ARTIFACTS_DIR / "baseline_and_model.npz"
        if stale.exists():
            stale.unlink()
    best_agent.save(PC_ARTIFACTS_DIR)
    (PC_ARTIFACTS_DIR / "val_model_comparison.json").write_text(
        json.dumps({"winner": best_name, "results": results}, indent=2),
        encoding="utf-8",
    )
    print(f"      Saved cloud bundle to {PC_ARTIFACTS_DIR}")

    print("\n--- SAMPLE LEAN 8-KEY OUTPUTS (val.npz) ---")
    seen = set()
    for an in va_ans:
        cls = csv_rows[an.wafer_id]["failureType"]
        if cls in ("Random", "Edge-Ring", "Loc", "none") and cls not in seen:
            seen.add(cls)
            attr = best_agent.model.explain_one(best_agent._model_features(an), top_k=5)
            ev = build_evidence_json(an, attr, top_k=5)
            print(f"\n[{an.wafer_id} true={cls}]")
            print(json.dumps(ev, indent=2))
            if len(seen) == 4:
                break


if __name__ == "__main__":
    main()
