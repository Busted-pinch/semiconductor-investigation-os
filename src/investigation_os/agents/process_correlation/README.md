# Process Correlation Agent

Modular, train-only telemetry analyzer that runs a cloud-deployable **XGBoost + exact TreeSHAP** model on each wafer's full 10-minute `(3000, 10)` process readings and produces a lean, zero-jargon 8-key JSON.

## Cloud-Deployable Model Bundle (`outputs/process_correlation/artifacts/`)
- `xgb_model.ubj` — XGBoost Universal Binary JSON (safe, no pickle code execution, fast across cloud containers).
- `baseline.npz` — Train-only healthy cycle baseline arrays.
- `metadata.json` — Feature names, class names, hyperparameters, version, and thresholds.
- `signature_map.json` — Train-only empirical defect-to-sensor signature map.

## Output Schema (8 lean keys per wafer)
`wafer_id`, `status`, `predicted_defect_class`, `confidence`, `ranking_list` (top 5: `rank`, `parameter`, `value`, `confidence`, `reasoning`, `evidence` with exact `0.2 s` peak readings & all event windows), `correlations` (pattern-agnostic: shifted + top-SHAP pairs), `normal_parameters`, `missing_parameters`.

## Modules
- `contracts.py` — `AnalysisConfig` and pluggable interfaces (`AttributionProtocol`, `TranslatorProtocol`).
- `signals.py` — Missingness check, gap interpolation, 100-cycle reduction (`10..98` steady window), and `HealthyBaseline`.
- `analyzer.py` — Continuous pattern-agnostic ML features (`NaN`-native for dead sensors), exact `0.2 s` peak readings, all event windows, and all-45-pair correlation math.
- `xgb_model.py` — Multi-class XGBoost with exact native TreeSHAP (`pred_contribs=True`).
- `model.py` — Global signature map discovery + legacy pure-NumPy L2-softmax baseline (swappable via `contracts.py`).
- `evidence.py` — Lean 8-key JSON builder, on-the-fly Knowledge Graph triples (`to_kg_triples`, `to_networkx_graph`), and live-LLM translator.
- `tools.py` — Tool-calling layer (`analyze_process_run`, `get_parameter_trace`) compatible with `llm_client.ToolSpec`.
- `agent.py` — `ProcessCorrelationAgent` orchestrator (`xgb` / `linear`).

## Commands
```powershell
python -u scripts/benchmark_and_fit_xgb.py
python -u scripts/evaluate_process_correlation.py val
python -u scripts/evaluate_process_correlation.py test_balanced
python -u scripts/evaluate_process_correlation.py test_realistic
python -u scripts/export_per_wafer_evidence.py
```
