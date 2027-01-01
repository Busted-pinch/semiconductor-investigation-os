"""Read-only evaluation script for the train-only Process Correlation Agent.

STUDY GUIDE — WHAT THIS SCRIPT ADDS & HOW IT GRADES THE AI FAIRLY:
- Motive: Loads the frozen trained model from `outputs/process_correlation/artifacts/` (without
  changing a single weight) and grades its predictions on `val`, `test_balanced` (800 wafers),
  or `test_realistic` (1,500 wafers, 6.6% defect rate).
- What metrics it computes (in plain English):
  1. Accuracy: out of all wafers tested, what percentage got the exact right group label?
  2. Precision (per class): when the AI cried "Edge-Ring!", what percentage were truly Edge-Ring?
  3. Recall (per class): out of all true Edge-Ring wafers, what percentage did the AI catch?
  4. F1 & Macro F1: F1 combines Precision and Recall into one score (`0.0` to `1.0`) so a model
     cannot cheat by never predicting rare defects or crying wolf on everything. **Macro F1**
     averages the F1 scores of all 6 groups equally, so rare defects count just as much as the
     huge pile of healthy wafers!
  5. Separate breakdowns for `observable` wafers vs. `cause_hidden` wafers (where the exact
     faulty sensor happened to be dead offline), false-alarm rates on plain healthy vs.
     `harmless_blip` wafers, `non_etch_honesty` on `Donut`/`Near-full`/`Scratch`, and true
     faulty sensor localization (`channel_localization`).

Loads the saved artifact bundle (fit strictly on `train.npz`) and evaluates on the
requested split (`val`, `test_balanced`, or `test_realistic`).

Strict anti-leakage guarantee:
- The agent receives ONLY `sensors` (3000, 10) and `wafer_id`.
- `*_labels.csv` is read ONLY AFTER inference finishes, solely to grade outputs
  by fault size, harmless blip, dead/hidden cause, and true changed channel.
- Never uses `location`, `location_coordinates`, `masks`, or `controls`.

Usage:
    python -u scripts/evaluate_process_correlation.py val
    python -u scripts/evaluate_process_correlation.py test_balanced
    python -u scripts/evaluate_process_correlation.py test_realistic
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from investigation_os.agents.process_correlation import ProcessCorrelationAgent
from investigation_os.agents.process_correlation.model import NO_ETCH_GROUP
from investigation_os.paths import PC_ARTIFACTS_DIR, SYNTHETIC_DIR

ETCH_CLASSES = ("Center", "Edge-Loc", "Edge-Ring", "Loc", "Random")
NON_ETCH_CLASSES = ("Donut", "Near-full", "Scratch")
SIZES = ("hard", "small", "medium", "large")


def _to_bool(val: str) -> bool:
    return str(val).strip().lower() in ("true", "1", "yes")


def evaluate_split(split: str) -> dict:
    syn_dir = SYNTHETIC_DIR
    art_dir = PC_ARTIFACTS_DIR

    npz_path = syn_dir / f"{split}.npz"
    csv_path = syn_dir / f"{split}_labels.csv"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing split: {npz_path}")

    agent = ProcessCorrelationAgent.load(art_dir)
    indist = set(agent.model.indistinguishable_classes)

    print(f"[1/3] Loading {npz_path.name} (read-only inference) ...")
    t0 = time.perf_counter()
    d = np.load(npz_path, allow_pickle=True)
    sensors = d["sensors"]
    wids = [str(x) for x in d["wafer_id"]]
    # Note: NEVER reads location_coordinates, masks, controls, or failureType for inference.

    records = []
    for i in range(len(sensors)):
        ev = agent.analyze_wafer(sensors[i], wafer_id=wids[i], with_narrative=False)
        records.append(ev)
    infer_s = time.perf_counter() - t0
    print(f"      Analyzed {len(records)} wafers in {infer_s:.1f}s ({1000*infer_s/len(records):.1f} ms/wafer)")

    # Load answer-key CSV strictly AFTER inference for grading only.
    with open(csv_path, newline="", encoding="utf-8") as fh:
        csv_rows = {r["wafer_id"]: r for r in csv.DictReader(fh)}

    # Separate observable vs cause_hidden wafers.
    y_true, y_pred = [], []
    y_true_vis, y_pred_vis = [], []
    y_true_hid, y_pred_hid = [], []

    by_defect_size = defaultdict(list)         # (defect, size) -> [model_detected, raw_flagged, exact_class]
    healthy_plain = []                         # [model_fp, raw_fp]
    healthy_blip = []                          # [model_fp, raw_fp]
    non_etch_ok = defaultdict(list)            # defect -> [pred == NO_ETCH_GROUP]
    ch_recall_hits = []                        # etch visible wafers: fraction of true changed ch flagged
    ch_any_hit = []                            # at least 1 true changed ch flagged
    ch_exact_set = []                          # predicted abnormal == true changed set (ignoring linked)

    confusion = defaultdict(Counter)

    for ev in records:
        wid = ev["wafer_id"]
        row = csv_rows[wid]
        raw_defect = row["failureType"]  # WM-811K spelling ('none' for healthy)
        true_group = NO_ETCH_GROUP if raw_defect in indist else raw_defect
        pred_group = ev["predicted_defect_class"]
        is_hidden = _to_bool(row["cause_hidden"])
        is_blip = _to_bool(row["harmless_blip"])
        size = row["size"]
        normal_set = set(ev["normal_parameters"])
        missing_set = set(ev["missing_parameters"])
        pred_abn_chs = {
            item["parameter"]
            for item in ev["ranking_list"]
            if item["parameter"] not in normal_set and item["parameter"] not in missing_set
        }
        raw_flag = ev["status"] != "normal"
        model_flag = pred_group != NO_ETCH_GROUP
        true_chs = {s for s in row["signals"].split(";") if s}

        y_true.append(true_group)
        y_pred.append(pred_group)
        confusion[true_group][pred_group] += 1

        if is_hidden:
            y_true_hid.append(true_group)
            y_pred_hid.append(pred_group)
        else:
            y_true_vis.append(true_group)
            y_pred_vis.append(pred_group)

        if raw_defect in ETCH_CLASSES and not is_hidden:
            by_defect_size[(raw_defect, size)].append((model_flag, raw_flag, pred_group == raw_defect))
            if true_chs:
                hits = len(pred_abn_chs & true_chs)
                ch_recall_hits.append(hits / len(true_chs))
                ch_any_hit.append(hits >= 1)
                ch_exact_set.append(pred_abn_chs == true_chs)
        elif raw_defect in NON_ETCH_CLASSES:
            non_etch_ok[raw_defect].append((pred_group == NO_ETCH_GROUP, raw_flag))
        elif raw_defect == "none":
            if is_blip:
                healthy_blip.append((model_flag, raw_flag))
            else:
                healthy_plain.append((model_flag, raw_flag))

    def _metrics(yt, yp):
        groups = sorted(set(yt) | set(yp))
        per_g = {}
        f1s = []
        for g in groups:
            tp = sum(t == g and p == g for t, p in zip(yt, yp))
            fp = sum(t != g and p == g for t, p in zip(yt, yp))
            fn = sum(t == g and p != g for t, p in zip(yt, yp))
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-12) if (prec + rec) > 0 else 0.0
            sup = sum(t == g for t in yt)
            per_g[g] = {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3), "support": sup}
            if sup > 0:
                f1s.append(f1)
        acc = sum(t == p for t, p in zip(yt, yp)) / max(len(yt), 1)
        return round(acc, 4), round(float(np.mean(f1s)), 4), per_g

    acc_all, f1_all, per_all = _metrics(y_true, y_pred)
    acc_vis, f1_vis, per_vis = _metrics(y_true_vis, y_pred_vis)
    acc_hid = sum(t == p for t, p in zip(y_true_hid, y_pred_hid)) / max(len(y_true_hid), 1)

    print(f"\n[2/3] {split.upper()} Results (ALL wafers, n={len(y_true)}):")
    print(f"      Overall Group Accuracy: {acc_all:.4f} | Macro F1: {f1_all:.4f}")
    print(f"      Observable only (n={len(y_true_vis)}): Acc={acc_vis:.4f} | Macro F1={f1_vis:.4f}")
    print(f"      cause_hidden=True (n={len(y_true_hid)}): Acc={acc_hid:.4f}")
    for g, m in per_all.items():
        print(f"      - {g:18s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} (n={m['support']})")

    print("\n      Etch Detection Rate (Model alarm / Raw flag / Exact class) by defect x size [observable]:")
    size_table = {}
    for dname in ETCH_CLASSES:
        row_str = f"      {dname:10s}"
        size_table[dname] = {}
        for sz in SIZES:
            vals = by_defect_size[(dname, sz)]
            if vals:
                md = np.mean([v[0] for v in vals])
                rf = np.mean([v[1] for v in vals])
                ex = np.mean([v[2] for v in vals])
                size_table[dname][sz] = {"n": len(vals), "model_detect": round(float(md), 3),
                                         "raw_flag": round(float(rf), 3), "exact_class": round(float(ex), 3)}
                row_str += f"  {sz}:{ex:4.0%}(det {md:4.0%}/raw {rf:4.0%})"
        print(row_str)

    hp_m = float(np.mean([v[0] for v in healthy_plain])) if healthy_plain else 0.0
    hp_r = float(np.mean([v[1] for v in healthy_plain])) if healthy_plain else 0.0
    hb_m = float(np.mean([v[0] for v in healthy_blip])) if healthy_blip else 0.0
    hb_r = float(np.mean([v[1] for v in healthy_blip])) if healthy_blip else 0.0

    print(f"\n      False alarms on plain healthy `none` (n={len(healthy_plain)}): model={hp_m:.1%}, raw={hp_r:.1%}")
    print(f"      False alarms on harmless-blip `none` (n={len(healthy_blip)}): model={hb_m:.1%}, raw={hb_r:.1%}")

    print("\n      Non-etch honesty check (should output `no_etch_signature`):")
    non_etch_summary = {}
    for dname in NON_ETCH_CLASSES:
        vals = non_etch_ok[dname]
        ok = float(np.mean([v[0] for v in vals])) if vals else 0.0
        rf = float(np.mean([v[1] for v in vals])) if vals else 0.0
        non_etch_summary[dname] = {"n": len(vals), "pred_no_etch_rate": round(ok, 3), "raw_flag_rate": round(rf, 3)}
        print(f"      - {dname:10s} (n={len(vals):2d}): no_etch_signature={ok:.1%}, raw_flag={rf:.1%}")

    print("\n      Channel Localization on Observable Etch Wafers (grading only, never fed to model):")
    loc_any = float(np.mean(ch_any_hit)) if ch_any_hit else 0.0
    loc_rec = float(np.mean(ch_recall_hits)) if ch_recall_hits else 0.0
    loc_ex = float(np.mean(ch_exact_set)) if ch_exact_set else 0.0
    print(f"      - >=1 true faulty channel flagged : {loc_any:.1%}")
    print(f"      - mean true-channel recall        : {loc_rec:.1%}")
    print(f"      - exact faulty-channel set match  : {loc_ex:.1%}")

    report = {
        "split": split,
        "n_total": len(y_true),
        "infer_seconds": round(infer_s, 2),
        "ms_per_wafer": round(1000 * infer_s / len(records), 2),
        "overall_all": {"accuracy": acc_all, "macro_f1": f1_all, "per_group": per_all},
        "overall_observable_only": {"n": len(y_true_vis), "accuracy": acc_vis, "macro_f1": f1_vis, "per_group": per_vis},
        "cause_hidden": {"n": len(y_true_hid), "accuracy": round(acc_hid, 4)},
        "by_defect_and_size": size_table,
        "false_alarms": {
            "plain_healthy": {"n": len(healthy_plain), "model_fp": round(hp_m, 4), "raw_fp": round(hp_r, 4)},
            "harmless_blip": {"n": len(healthy_blip), "model_fp": round(hb_m, 4), "raw_fp": round(hb_r, 4)},
        },
        "non_etch_honesty": non_etch_summary,
        "channel_localization": {
            "n_observable_etch": len(ch_any_hit),
            "at_least_one_true_channel": round(loc_any, 4),
            "mean_true_channel_recall": round(loc_rec, 4),
            "exact_channel_set_match": round(loc_ex, 4),
        },
        "confusion_matrix": {k: dict(v) for k, v in sorted(confusion.items())},
    }

    out_path = art_dir / f"eval_{split}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[3/3] Saved full report -> {out_path}")
    return report


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "val"
    evaluate_split(target)
