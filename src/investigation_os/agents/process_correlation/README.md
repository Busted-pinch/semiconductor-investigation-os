# Process Correlation Agent

Modular, train-only telemetry analyzer that inspects each wafer's `(3000, 10)` process readings and produces pure structured evidence, cross-sensor relationships, exact feature drivers, and Knowledge Graph triples.

## Modules
- `contracts.py` — `AnalysisConfig` and pluggable interfaces (`AttributionProtocol`, `TranslatorProtocol`).
- `signals.py` — Missingness handling, 100-cycle reduction (`10..98` steady window), and `HealthyBaseline`.
- `analyzer.py` — Per-wafer abnormal, normal (ruling-out), and missing sensor extraction plus pairwise relationship states.
- `model.py` — Global signature map discovery (`d = 0.50` separability cutoff) and pure-NumPy L2-softmax attribution model.
- `evidence.py` — Pure Evidence JSON builder, Knowledge Graph triple generator (`to_networkx_graph`), LLM prompts/schemas, and live-LLM translator (no silent offline fallback).
- `agent.py` — `ProcessCorrelationAgent` orchestrator and 5-fold in-train cross-validation.

## Outputs
Stored outside `src/` under `outputs/process_correlation/`:
- `artifacts/` — saved model bundle, `signature_map.json`, CV and evaluation reports.
- `exports/` — pure `*_evidence.jsonl` files, `llm_prompt_spec.json`, `global_prompt_for_llm.txt`.

## Commands
```powershell
python -u scripts/fit_process_correlation.py
python -u scripts/evaluate_process_correlation.py val
python -u scripts/export_per_wafer_evidence.py
python -u scripts/translate_evidence_with_llm.py global --model claude
```
