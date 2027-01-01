"""Export per-wafer LLM-ready Process Correlation Evidence JSONL files.

STUDY GUIDE — WHAT THIS SCRIPT ADDS & WHY IT IS NEEDED:
- Motive: Runs our saved `ProcessCorrelationAgent` across all 5,450 wafers (`sample50`, `train`,
  `val`, `test_balanced`, `test_realistic`) and writes one finished 8-key JSON report per line
  into `.jsonl` ("JSON Lines") files in `outputs/process_correlation/exports/`.
- Why `.jsonl`? Because downstream agents (like the Coordinator, Knowledge Graph loader, or batch
  LLM translator) can stream one wafer line at a time instantly without waiting 3 minutes to
  re-run 5,450 wafer analyses!
- Also writes `global_prompt_for_llm.txt` and `llm_prompt_spec.json` so anyone can translate the
  learned `signature_map.json` into a plain-English Knowledge Base summary in one LLM call.

Produces one compact JSON object per line (one wafer per line) for every split
in `src/investigation_os/synthetic/` — ready to feed directly into an LLM (e.g.
via `llm_client.py`) or ingest into a Knowledge Graph / downstream agent.

Strict cleanliness guarantee:
- Uses ONLY the frozen `train.npz`-trained artifact bundle.
- Feeds ONLY `sensors` (3000, 10) and `wafer_id`.
- Contains NO location fields, NO raw arrays, NO controls, NO CSV answer keys.

Usage:
    python -u scripts/export_per_wafer_evidence.py
    python -u scripts/export_per_wafer_evidence.py val test_balanced
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from investigation_os.agents.process_correlation import ProcessCorrelationAgent
from investigation_os.agents.process_correlation.evidence import (
    GLOBAL_LLM_RESPONSE_SCHEMA,
    GLOBAL_LLM_SYSTEM_PROMPT,
    LLM_RESPONSE_SCHEMA,
    LLM_SYSTEM_PROMPT,
)
from investigation_os.paths import PC_ARTIFACTS_DIR, PC_EXPORTS_DIR, SYNTHETIC_DIR

DEFAULT_SPLITS = ("sample50", "train", "val", "test_balanced", "test_realistic")


def main() -> None:
    splits = tuple(sys.argv[1:]) if len(sys.argv) > 1 else DEFAULT_SPLITS
    syn_dir = SYNTHETIC_DIR
    art_dir = PC_ARTIFACTS_DIR
    out_dir = PC_EXPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    agent = ProcessCorrelationAgent.load(art_dir)

    # Save reusable LLM prompts + schemas (both per-wafer and one-shot global generalization).
    prompt_spec = {
        "description": (
            "Pure structured Process Correlation inputs for LLM translation (no canned offline "
            "narrative included). Supports both one-shot global Knowledge Base generalization "
            "and per-wafer translation."
        ),
        "per_wafer": {
            "system_prompt": LLM_SYSTEM_PROMPT,
            "response_schema": LLM_RESPONSE_SCHEMA,
        },
        "global_generalization": {
            "system_prompt": GLOBAL_LLM_SYSTEM_PROMPT,
            "response_schema": GLOBAL_LLM_RESPONSE_SCHEMA,
            "input_file": str((art_dir / "signature_map.json").name),
        },
        "usage_note": (
            "Contains ONLY `sensors`+`channels`-derived metrics. No location fields, "
            "no raw sensor arrays, no ground-truth CSV labels, no offline fallback text."
        ),
    }
    (out_dir / "llm_prompt_spec.json").write_text(json.dumps(prompt_spec, indent=2), encoding="utf-8")

    # Ready-to-copy one-shot manual prompt containing the distilled train-only signature map.
    sig_meta = json.loads((art_dir / "signature_map.json").read_text(encoding="utf-8"))
    global_prompt_text = (
        "SYSTEM INSTRUCTIONS:\n"
        + GLOBAL_LLM_SYSTEM_PROMPT
        + "\n\nREQUIRED JSON RESPONSE SCHEMA:\n"
        + json.dumps(GLOBAL_LLM_RESPONSE_SCHEMA, indent=2)
        + "\n\nINPUT (TRAIN-ONLY EMPIRICAL SIGNATURE MAP):\n"
        + json.dumps(sig_meta["signature_map"], indent=2)
        + "\n"
    )
    (out_dir / "global_prompt_for_llm.txt").write_text(global_prompt_text, encoding="utf-8")

    total_wafers = 0
    for split in splits:
        npz_path = syn_dir / f"{split}.npz"
        if not npz_path.exists():
            print(f"[SKIP] {npz_path} not found")
            continue
        t0 = time.perf_counter()
        d = np.load(npz_path, allow_pickle=True)
        sensors = d["sensors"]
        wids = [str(x) for x in d["wafer_id"]]
        out_path = out_dir / f"{split}_evidence.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for i in range(len(sensors)):
                # Pure structured correlation metrics ONLY — no offline narrative text.
                ev = agent.analyze_wafer(sensors[i], wafer_id=wids[i], with_narrative=False)
                fh.write(json.dumps(ev) + "\n")
        dt = time.perf_counter() - t0
        mb = out_path.stat().st_size / 1e6
        total_wafers += len(sensors)
        print(f"[OK] {split:15s}: {len(sensors):4d} wafers -> {out_path.name:28s} ({mb:5.2f} MB, {dt:5.1f}s)")

    print(f"\nExported {total_wafers} pure-JSON wafers + global_prompt_for_llm.txt to {out_dir}")


if __name__ == "__main__":
    main()
