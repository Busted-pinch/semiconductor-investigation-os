"""Translate Process Correlation JSON exports into natural language using a live LLM.

STUDY GUIDE — WHAT THIS SCRIPT ADDS & WHY IT IS SEPARATE FROM `export_per_wafer_evidence.py`:
- Motive: Keeping math (`export_per_wafer_evidence.py`) separate from English narration
  (`translate_evidence_with_llm.py`) means our core sensor detection runs 100% offline, fast,
  and free, while teams with an API key (`claude`, `grok`) or local server (`selfhosted`) can
  generate human-friendly executive paragraphs whenever needed.
- Resume-safe design (`done_ids`): When translating hundreds of wafers in `per-wafer` mode, if
  your internet disconnects after wafer #40, re-running the script automatically skips the 40
  already-finished wafers so you never pay twice for the same LLM call!

NO offline fallback: requires a configured live model in `llm_client.py` (plus
`opentelemetry-api` and the chosen provider SDK, e.g. `openai` or `anthropic`).

Modes:
  1) global    -- One single LLM call translating `artifacts/signature_map.json` into
                  a generalized natural-language Knowledge Base file:
                  `exports/global_knowledge_nl.json`
  2) per-wafer -- Translates rows of `exports/<split>_evidence.jsonl` (resume-safe)
                  into `exports/<split>_evidence_nl.jsonl`

Usage:
    python -u scripts/translate_evidence_with_llm.py global --model claude
    python -u scripts/translate_evidence_with_llm.py per-wafer --split val --model claude --limit 25
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from investigation_os.agents.process_correlation.evidence import (
    GLOBAL_LLM_RESPONSE_SCHEMA,
    GLOBAL_LLM_SYSTEM_PROMPT,
    translate_evidence_with_llm,
)
from investigation_os.paths import PC_ARTIFACTS_DIR, PC_EXPORTS_DIR


def _make_client(model_name: str):
    from investigation_os.llm_client import LLMClient
    return LLMClient(model_name)


def run_global(model_name: str) -> None:
    art_dir = PC_ARTIFACTS_DIR
    out_dir = PC_EXPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    sig_meta = json.loads((art_dir / "signature_map.json").read_text(encoding="utf-8"))
    client = _make_client(model_name)
    client.conversation.system = GLOBAL_LLM_SYSTEM_PROMPT
    prompt = (
        "Generalize the following empirical train-only Process Correlation signature map "
        "into natural language matching the required schema:\n\n"
        + json.dumps(sig_meta["signature_map"], indent=2)
    )
    resp = client.chat(text=prompt, response_schema=GLOBAL_LLM_RESPONSE_SCHEMA, temperature=0.0)
    parsed = json.loads(resp.text)
    out_path = out_dir / "global_knowledge_nl.json"
    out_path.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
    print(f"[OK] Saved generalized KB natural-language summary -> {out_path} (cost=${resp.cost_usd or 0:.4f})")


def run_per_wafer(model_name: str, split: str, limit: int | None) -> None:
    out_dir = PC_EXPORTS_DIR
    in_path = out_dir / f"{split}_evidence.jsonl"
    out_path = out_dir / f"{split}_evidence_nl.jsonl"
    if not in_path.exists():
        raise FileNotFoundError(f"Missing {in_path}. Run scripts/export_per_wafer_evidence.py first.")

    done_ids: set[str] = set()
    if out_path.exists():
        with out_path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    done_ids.add(json.loads(line)["wafer_id"])

    client = _make_client(model_name)
    processed = 0
    with in_path.open(encoding="utf-8") as fin, out_path.open("a", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev["wafer_id"] in done_ids:
                continue
            if limit is not None and processed >= limit:
                break
            nl = translate_evidence_with_llm(ev, client)
            record = {
                "wafer_id": ev["wafer_id"],
                "status": ev["status"],
                "predicted_defect_class": ev["predicted_defect_class"],
                "confidence": ev["confidence"],
                "llm_narrative": nl,
            }
            fout.write(json.dumps(record) + "\n")
            fout.flush()
            processed += 1
            if processed % 10 == 0:
                print(f"  ... translated {processed} wafers (cost=${client.total_cost_usd:.4f})")

    print(f"[OK] Translated {processed} new wafers -> {out_path} (total cost=${client.total_cost_usd:.4f})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Translate Process Correlation exports with a live LLM (no fallback).")
    sub = ap.add_subparsers(dest="mode", required=True)

    p_g = sub.add_parser("global", help="One-shot global Knowledge Base generalization")
    p_g.add_argument("--model", required=True, help="Configured model name in llm_client.MODELS (e.g. claude, grok, selfhosted)")

    p_w = sub.add_parser("per-wafer", help="Batch per-wafer translation (resume-safe)")
    p_w.add_argument("--model", required=True)
    p_w.add_argument("--split", default="sample50", choices=("sample50", "train", "val", "test_balanced", "test_realistic"))
    p_w.add_argument("--limit", type=int, default=None)

    args = ap.parse_args()
    if args.mode == "global":
        run_global(args.model)
    else:
        run_per_wafer(args.model, args.split, args.limit)


if __name__ == "__main__":
    main()
