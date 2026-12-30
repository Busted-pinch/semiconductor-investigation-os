"""Layer 3: Lean, zero-jargon Evidence JSON, Knowledge Graph triples, and tool/LLM helpers.

Output schema (8 top-level keys, compact & cloud-friendly):
  - wafer_id               : str
  - status                 : "normal" | "anomalous" | "possible_blip"
  - predicted_defect_class : str (e.g. "Edge-Ring", "Random", "no_etch_signature")
  - confidence             : float (0.00 - 1.00)
  - ranking_list           : list of top-K dicts:
                             {rank, parameter, value, confidence, reasoning, evidence}
  - correlations           : list[str] (pattern-agnostic; includes shifted + top-SHAP pairs)
  - normal_parameters      : list[str] (ruling-out evidence)
  - missing_parameters     : list[str] (dead / NaN channels — never reported as normal)

Every number, timestamp, value, and relationship string is computed deterministically by
Python from the raw `(3000, 10)` readings + trained ML model + exact TreeSHAP attributions.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from .analyzer import WaferAnalysis
from .model import NO_ETCH_GROUP

# Plain-English phrases for familiar shapes; anything else falls back safely to neutral wording.
_CO_MOVE_PHRASES: dict[str, str] = {
    "drift": "drifted together",
    "bump": "rose and fell together",
    "spike": "spiked together",
    "multi_spike": "spiked together",
    "step": "stepped together",
}

_ROLE_WORDS: dict[str, str] = {
    "max_abs_z": "peak deviation",
    "p95_abs_z": "sustained deviation",
    "p75_abs_z": "broad deviation",
    "p50_abs_z": "median shift",
    "mean_z": "average shift",
    "signed_mean_z": "average shift",
    "std_z": "higher variability",
    "iqr_z": "spread change",
    "abs_drift_z": "steady drift",
    "drift_r2": "smooth trend",
    "step_z": "step shift",
    "bump_z": "smooth bump",
    "bump_3_z": "short bump",
    "max_spike_z": "sharp spike",
    "p90_spike_z": "repeated spikes",
    "spike_count": "multiple spike bursts",
    "spike_count_hi": "repeated fluctuations",
    "early_late_diff_z": "start-to-end shift",
    "var_ratio": "variance change",
    "peak_abs_delta": "large magnitude change",
    "max_cycle_jump_z": "abrupt jump",
    "max_signed_z": "high excursion",
    "min_signed_z": "low excursion",
    "corr_shift": "changed sensor link",
    "corr_shift_z": "unusual sensor link",
    "corr_shift_signed": "shifted correlation",
    "corr_full": "correlated movement",
    "spike_corr": "synchronized spikes",
    "overlap": "overlapping timing",
}

LLM_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "key_findings": {"type": "string"},
        "ruling_out_notes": {"type": "string"},
        "relationship_notes": {"type": "string"},
        "missing_data_caveat": {"type": "string"},
    },
    "required": [
        "summary",
        "key_findings",
        "ruling_out_notes",
        "relationship_notes",
        "missing_data_caveat",
    ],
}

LLM_SYSTEM_PROMPT = (
    "You are the Process Correlation Agent translator in a semiconductor RCA system. "
    "Translate ONLY the facts, values, timestamps, and rankings in the provided JSON into "
    "concise, clear engineering prose for the Coordinator Agent and human engineer. "
    "Rules: "
    "(1) Never invent sensor readings, timestamps, or physical mechanisms not in the JSON. "
    "(2) Phrase `predicted_defect_class` and correlations as model-supported hypotheses, NOT proven causation. "
    "(3) Mention both top-ranked suspect parameters AND normal ruling-out parameters. "
    "(4) Explicitly flag any `missing_parameters` as unobservable — never call them normal. "
    "(5) Do not reference wafer location or coordinates."
)

GLOBAL_LLM_SYSTEM_PROMPT = (
    "You are a semiconductor process engineer building a Knowledge Base from empirical "
    "plasma-etch telemetry statistics (learned strictly from `train.npz`). "
    "Generalize ONLY the patterns present in the provided signature map JSON into clear, "
    "accurate natural language for a Knowledge Graph and downstream RCA agents. "
    "Rules: "
    "(1) Never invent sensor values, physics, or mechanisms not supported by the JSON. "
    "(2) Phrase links as empirical correlations/associations, NOT proven physical causation. "
    "(3) Highlight BOTH abnormal signatures AND reliably normal (ruling-out) sensors for each class. "
    "(4) Clearly state which classes are indistinguishable from healthy (`no_etch_signature`). "
    "(5) Do not reference wafer location or coordinates."
)

GLOBAL_LLM_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "overview": {"type": "string"},
        "per_class_summaries": {
            "type": "object",
            "additionalProperties": {"type": "string"},
        },
        "key_cross_sensor_relationships": {"type": "string"},
        "non_etch_ambiguity_guidance": {"type": "string"},
        "knowledge_graph_notes": {"type": "string"},
    },
    "required": [
        "overview",
        "per_class_summaries",
        "key_cross_sensor_relationships",
        "non_etch_ambiguity_guidance",
        "knowledge_graph_notes",
    ],
}


def _fmt_num(val: float | None, decimals: int = 4) -> str:
    if val is None or not np.isfinite(val):
        return "N/A"
    if abs(val) >= 100:
        return f"{val:.1f}"
    if abs(val) >= 1:
        return f"{val:.2f}"
    return f"{val:.{decimals}f}"


def _fmt_events(events: list[dict[str, float]], limit: int = 8) -> str:
    if not events:
        return "none"
    parts = [f"{e['start_s']:.0f}-{e['end_s']:.0f}s" for e in events[:limit]]
    suffix = f", +{len(events) - limit} more" if len(events) > limit else ""
    return "[" + ", ".join(parts) + suffix + "]"


def _human_role(role: str) -> str:
    if role.startswith("pair:"):
        parts = role.split(":")
        other = parts[1] if len(parts) > 1 else "another sensor"
        metric = parts[2] if len(parts) > 2 else "corr_shift"
        return f"{_ROLE_WORDS.get(metric, 'link change')} with {other}"
    return _ROLE_WORDS.get(role, role.replace("_", " "))


def _deviation_score(rec: dict[str, Any]) -> float:
    """Smooth 0..1 score measuring how far a live parameter departed from healthy range."""
    if rec["status"] == "missing":
        return 0.0
    ratio = float(rec.get("envelope_ratio", 0.0))
    if ratio <= 0.6:
        return round(0.05 * (ratio / 0.6), 4)
    if ratio < 1.15:
        return round(0.05 + 0.35 * ((ratio - 0.6) / 0.55), 4)
    # Above healthy envelope margin: climbs smoothly toward 1.0.
    return round(min(1.0, 0.40 + 0.60 * (1.0 - np.exp(-0.9 * (ratio - 1.15)))), 4)


def _format_correlation_line(entry: dict[str, Any]) -> str:
    """Format one pair relationship without ever dropping unknown/non-standard patterns."""
    a, b = entry["pair"]
    state = entry["relation_state"]
    h = entry["healthy_corr_mean"]
    wc = entry["wafer_corr_window"]
    wf = entry["wafer_corr_full"]
    ov = entry["temporal_overlap"]
    sc = entry.get("spike_corr", 0.0)
    pi = entry.get("pattern_i", "none")
    pj = entry.get("pattern_j", "none")

    if state == "abnormal_co_movement":
        if pi == pj and pi in _CO_MOVE_PHRASES:
            phrase = _CO_MOVE_PHRASES[pi]
        else:
            phrase = "deviated together"
        return (
            f"{a} and {b} {phrase} "
            f"(healthy corr {h:+.2f} -> wafer corr {wc:+.2f}, {int(round(ov * 100))}% overlap)"
        )
    if state == "broken_normal_coupling":
        return (
            f"{a} and {b} diverged from their normal link "
            f"(healthy corr {h:+.2f} -> window corr {wc:+.2f})"
        )
    if state == "emergent_coupling":
        return (
            f"{a} and {b} moved strongly together "
            f"(healthy corr {h:+.2f} -> wafer corr {wf:+.2f})"
        )
    if state == "shifted_relationship":
        return (
            f"{a} and {b} changed relationship "
            f"(healthy corr {h:+.2f} -> window corr {wc:+.2f}, shift {entry['corr_shift']:+.2f})"
        )
    # Fallback for SHAP-highlighted pairs that didn't cross a fixed rule threshold:
    if abs(sc) >= 0.45:
        return (
            f"{a} and {b} showed synchronized short fluctuations "
            f"(spike corr {sc:+.2f}, healthy corr {h:+.2f})"
        )
    return (
        f"{a} and {b} flagged by model "
        f"(healthy corr {h:+.2f} -> wafer corr {wc:+.2f}, shift {entry['corr_shift']:+.2f})"
    )


def _build_ranking_entry_text(
    rec: dict[str, Any],
    rank: int,
    predicted_class: str,
    top_roles: list[str],
    pair_hint: str | None,
) -> tuple[str, str]:
    """Deterministic plain-English (reasoning, evidence) built purely from real numbers."""
    status = rec["status"]
    pattern = rec["pattern"]
    direction = rec["direction"]
    unit = rec["unit"]
    base = rec["baseline_value"]
    peak = rec["peak_value"]
    peak_s = rec["peak_s"]
    steady = rec["steady_value"]
    delta = rec["peak_delta"]
    events = rec["events"]

    if status == "missing":
        return (
            "Sensor offline (all readings blank); cannot rule in or out.",
            "All 3000 readings are NaN.",
        )

    role_phrase = ", ".join(_human_role(r) for r in top_roles[:2]) if top_roles else ""

    if status == "abnormal":
        dir_word = "upward" if direction == "up" else ("downward" if direction == "down" else "mixed")
        shape_phrase = {
            "drift": f"Sustained {dir_word} drift",
            "bump": f"Smooth {dir_word} bump",
            "step": f"Sudden {dir_word} step",
            "spike": f"Brief {dir_word} spike",
            "multi_spike": f"Repeated {dir_word} spikes ({len(events)} events)",
            "deviation": f"Unusual {dir_word} deviation",
        }.get(pattern, f"Unusual {dir_word} deviation")

        if predicted_class == NO_ETCH_GROUP:
            reasoning = f"{shape_phrase} noted, but overall pattern still fits within normal variation."
        elif role_phrase:
            reasoning = f"{shape_phrase} ({role_phrase}) supported the {predicted_class} prediction."
        else:
            reasoning = f"{shape_phrase} supported the {predicted_class} prediction."

        # Keep displayed delta self-consistent with `baseline_value -> peak_value`!
        if base is not None and peak is not None and np.isfinite(base) and np.isfinite(peak):
            if unit == "%":
                calc_delta = (peak - base) / max(abs(base), 1e-6) * 100.0
                delta_txt = f"{calc_delta:+.2f}%"
            else:
                calc_delta = peak - base
                delta_txt = f"{calc_delta:+.2f} {unit}"
        else:
            delta_txt = f"{delta:+.3g}{unit}" if unit == "%" else f"{delta:+.2f} {unit}"
        ev_parts = [
            f"Normal ~{_fmt_num(base)} -> peak {_fmt_num(peak)} ({delta_txt}) at {peak_s:.1f}s",
            f"events: {_fmt_events(events)}",
        ]
        if pair_hint:
            ev_parts.append(pair_hint)
        evidence = "; ".join(ev_parts) + "."
        return reasoning, evidence

    # Normal channel (ruling-out evidence) — note if model still weighed it subtly!
    if role_phrase and predicted_class != NO_ETCH_GROUP and rank <= 2:
        reasoning = f"Within normal envelope, though model noted subtle {role_phrase}."
    elif predicted_class == NO_ETCH_GROUP:
        reasoning = "Stayed within normal range."
    else:
        reasoning = "Stayed within normal range; reduces support for faults on this parameter."

    ev_parts = [f"Remained near baseline ~{_fmt_num(base)} (typical {_fmt_num(steady)}) during steady run (60-594s)"]
    if pair_hint:
        ev_parts.append(pair_hint)
    evidence = "; ".join(ev_parts) + "."
    return reasoning, evidence


def build_evidence_json(
    analysis: WaferAnalysis,
    attribution: dict[str, Any],
    top_k: int = 5,
    max_correlations: int = 6,
) -> dict[str, Any]:
    """Build the lean, zero-jargon 8-key Process Correlation output for one wafer."""
    pred_class = str(attribution["top_hypothesis"])
    pred_conf = round(float(attribution["top_confidence"]), 4)
    param_model_scores: dict[str, float] = attribution.get("parameter_model_scores", {})
    param_top_roles: dict[str, list[str]] = attribution.get("parameter_top_roles", {})
    pair_shap_scores: dict[str, float] = attribution.get("pair_shap_scores", {})

    n_abn = len(analysis.abnormal_sensors)
    if pred_class == NO_ETCH_GROUP:
        if n_abn == 0 and not analysis.multivariate_anomaly_flag:
            status = "normal"
        else:
            status = "possible_blip"
    else:
        status = "anomalous"

    # Build pattern-agnostic correlations: ALWAYS include rule-flagged shifted pairs
    # PLUS any pair that the ML model/TreeSHAP gave meaningful weight to!
    seen_pairs: set[tuple[str, str]] = set()
    corr_lines: list[str] = []
    pair_hint_by_ch: dict[str, str] = {}

    for entry in analysis.relationships:
        key = (entry["pair"][0], entry["pair"][1])
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        line = _format_correlation_line(entry)
        corr_lines.append(line)
        a, b = key
        pair_hint_by_ch.setdefault(a, f"corr with {b} {entry['healthy_corr_mean']:+.2f}->{entry['wafer_corr_window']:+.2f}")
        pair_hint_by_ch.setdefault(b, f"corr with {a} {entry['healthy_corr_mean']:+.2f}->{entry['wafer_corr_window']:+.2f}")
        if len(corr_lines) >= max_correlations:
            break

    if len(corr_lines) < max_correlations:
        for pair_key, shap_sc in sorted(pair_shap_scores.items(), key=lambda kv: -kv[1]):
            if "__" not in pair_key or shap_sc < 0.15:
                continue
            a, b = pair_key.split("__", 1)
            key = (a, b) if (a, b) in analysis.pair_lookup else (b, a)
            if key in seen_pairs or key not in analysis.pair_lookup:
                continue
            entry = analysis.pair_lookup[key]
            # Only add if there's an actual shift/fluctuation worth noting (or strong SHAP).
            if abs(entry["corr_shift"]) < 0.15 and abs(entry["spike_corr"]) < 0.35 and shap_sc < 0.40:
                continue
            seen_pairs.add(key)
            corr_lines.append(_format_correlation_line(entry))
            pair_hint_by_ch.setdefault(key[0], f"corr with {key[1]} {entry['healthy_corr_mean']:+.2f}->{entry['wafer_corr_window']:+.2f}")
            pair_hint_by_ch.setdefault(key[1], f"corr with {key[0]} {entry['healthy_corr_mean']:+.2f}->{entry['wafer_corr_window']:+.2f}")
            if len(corr_lines) >= max_correlations:
                break

    # Score & rank ALL 10 parameters using blended (deviation strength + ML/SHAP attribution).
    scored_rows: list[tuple[int, float, dict[str, Any]]] = []
    for rec in analysis.channel_records:
        ch = rec["channel"]
        if rec["status"] == "missing":
            # Dead channels always sort after live ones with `value: null, confidence: null`.
            scored_rows.append((1, -1.0, {
                "parameter": ch,
                "value": None,
                "confidence": None,
                "rec": rec,
                "top_roles": [],
            }))
            continue

        dev_sc = _deviation_score(rec)
        mdl_sc = float(param_model_scores.get(ch, 0.0))
        if pred_class == NO_ETCH_GROUP:
            # On normal/non-etch wafers keep per-parameter confidence visibly low & honest.
            comb = min(0.25, 0.35 * dev_sc + 0.15 * mdl_sc)
        elif rec["status"] == "normal":
            comb = min(0.45, 0.35 * dev_sc + 0.45 * mdl_sc)
        else:
            comb = 0.45 * dev_sc + 0.55 * mdl_sc
        comb = round(float(np.clip(comb, 0.0, 0.99)), 2)
        val = rec["peak_value"] if rec["status"] == "abnormal" else rec["steady_value"]
        scored_rows.append((0, comb, {
            "parameter": ch,
            "value": val,
            "confidence": comb,
            "rec": rec,
            "top_roles": param_top_roles.get(ch, []),
        }))

    scored_rows.sort(key=lambda t: (t[0], -t[1]))

    # Always include ALL abnormal sensors even if > top_k, plus remaining up to top_k.
    chosen = scored_rows[:top_k]
    chosen_names = {item[2]["parameter"] for item in chosen}
    for row in scored_rows[top_k:]:
        if row[2]["rec"]["status"] == "abnormal" and row[2]["parameter"] not in chosen_names:
            chosen.append(row)
            chosen_names.add(row[2]["parameter"])

    ranking_list: list[dict[str, Any]] = []
    for rank, (_, _, info) in enumerate(chosen, start=1):
        ch = info["parameter"]
        reasoning, evidence_txt = _build_ranking_entry_text(
            info["rec"],
            rank=rank,
            predicted_class=pred_class,
            top_roles=info["top_roles"],
            pair_hint=pair_hint_by_ch.get(ch),
        )
        ranking_list.append({
            "rank": rank,
            "parameter": ch,
            "value": info["value"],
            "confidence": info["confidence"],
            "reasoning": reasoning,
            "evidence": evidence_txt,
        })

    normal_params = [r["channel"] for r in analysis.normal_sensors]
    missing_params = list(analysis.missing_sensors)

    return {
        "wafer_id": analysis.wafer_id,
        "status": status,
        "predicted_defect_class": pred_class,
        "confidence": pred_conf,
        "ranking_list": ranking_list,
        "correlations": corr_lines,
        "normal_parameters": normal_params,
        "missing_parameters": missing_params,
    }


def to_kg_triples(evidence: dict[str, Any]) -> list[list[str]]:
    """Derive deterministic Knowledge Graph triples on-the-fly from the lean 8-key JSON."""
    wid = f"Wafer:{evidence['wafer_id']}"
    triples: list[list[str]] = [
        [wid, "PREDICTED_DEFECT_CLASS", evidence["predicted_defect_class"]],
    ]
    normal_set = set(evidence.get("normal_parameters", []))
    missing_set = set(evidence.get("missing_parameters", []))
    for item in evidence.get("ranking_list", []):
        p = item["parameter"]
        if p in missing_set:
            continue
        if p not in normal_set:
            triples.append([wid, "SUSPECT_PARAMETER", f"{p}:rank{item['rank']}"])
    for ch in evidence.get("normal_parameters", []):
        triples.append([wid, "STAYED_NORMAL", ch])
    for ch in evidence.get("missing_parameters", []):
        triples.append([wid, "UNOBSERVABLE_CHANNEL", ch])
    for line in evidence.get("correlations", []):
        if " and " in line:
            head = line.split(" ", 3)
            if len(head) >= 3:
                triples.append([f"{wid}:{head[0]}", "CORRELATED_WITH", head[2]])
    return triples


def to_networkx_graph(evidence_list: list[dict[str, Any]]):
    """Build a directed MultiDiGraph from one or more wafers' lean Evidence JSONs."""
    import networkx as nx

    g = nx.MultiDiGraph()
    for ev in evidence_list:
        for subj, pred, obj in to_kg_triples(ev):
            g.add_edge(subj, obj, relation=pred, wafer_id=ev["wafer_id"])
    return g


def translate_evidence_with_llm(
    evidence: dict[str, Any],
    llm_client: Any,
) -> dict[str, str]:
    """Translate lean Evidence JSON into natural language via a live `llm_client`.

    No silent offline fallback: raises loudly if `llm_client` is missing, errors, or
    returns output that does not match `LLM_RESPONSE_SCHEMA`.
    """
    if llm_client is None:
        raise ValueError("A live `llm_client` is required (offline fallback is disabled).")

    prompt = (
        "Translate the following wafer Process Correlation JSON into the required "
        "concise engineering summary:\n\n"
        + json.dumps(evidence, indent=2)
    )
    old_system = getattr(getattr(llm_client, "conversation", None), "system", None)
    if getattr(llm_client, "conversation", None) is not None:
        llm_client.conversation.system = LLM_SYSTEM_PROMPT
    try:
        resp = llm_client.chat(
            text=prompt,
            response_schema=LLM_RESPONSE_SCHEMA,
            temperature=0.0,
        )
        parsed = json.loads(resp.text)
        missing = [k for k in LLM_RESPONSE_SCHEMA["required"] if k not in parsed]
        if missing:
            raise ValueError(f"LLM response missing required keys: {missing}")
        return {k: str(parsed[k]) for k in LLM_RESPONSE_SCHEMA["required"]}
    finally:
        if getattr(llm_client, "conversation", None) is not None:
            llm_client.conversation.system = old_system
