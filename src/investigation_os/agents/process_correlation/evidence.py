"""Layer 3: Structured Evidence JSON, Knowledge Graph triples, and LLM translation.

The JSON keeps BOTH abnormal AND normal (ruling-out) signals plus missing/unobservable
channels and cross-sensor relationship states — with ZERO raw arrays and ZERO location fields.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from .analyzer import WaferAnalysis
from .model import NO_ETCH_GROUP

LLM_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "executive_summary": {"type": "string"},
        "abnormal_findings": {"type": "string"},
        "normal_ruling_out_evidence": {"type": "string"},
        "sensor_relationships": {"type": "string"},
        "missing_data_caveat": {"type": "string"},
        "supported_hypothesis": {"type": "string"},
    },
    "required": [
        "executive_summary",
        "abnormal_findings",
        "normal_ruling_out_evidence",
        "sensor_relationships",
        "missing_data_caveat",
        "supported_hypothesis",
    ],
}

LLM_SYSTEM_PROMPT = (
    "You are the Process Correlation Agent translator in a semiconductor RCA system. "
    "Translate ONLY the facts and numbers present in the provided Evidence JSON into concise, "
    "clear engineering prose for the Coordinator Agent, Counterfactual Agent, and Knowledge Base. "
    "Rules: "
    "(1) Never invent sensor values, timestamps, or physical mechanisms not in the JSON. "
    "(2) Phrase conclusions as supported correlations/hypotheses, NOT proven causation. "
    "(3) Explicitly summarize BOTH what deviated AND what remained normal (negative/ruling-out evidence). "
    "(4) Explicitly flag any missing/dead channels as unobservable—never claim they were normal. "
    "(5) Do not reference wafer location or coordinates."
)


def _build_kg_triples(
    wafer_id: str,
    abnormal_sensors: list[dict[str, Any]],
    normal_sensors: list[dict[str, Any]],
    missing_sensors: list[str],
    relationships: list[dict[str, Any]],
    preserved_couplings: list[dict[str, Any]],
    attribution: dict[str, Any],
) -> list[list[str]]:
    """Build deterministic Knowledge Graph triples (subject, predicate, object)."""
    wid = f"Wafer:{wafer_id}"
    triples: list[list[str]] = []

    for rec in abnormal_sensors:
        ch = rec["channel"]
        triples.append([wid, "EXHIBITS_ANOMALY", f"{ch}:{rec['pattern']}:{rec['direction']}"])
    for rec in normal_sensors:
        triples.append([wid, "STAYED_NORMAL", rec["channel"]])
    for ch in missing_sensors:
        triples.append([wid, "UNOBSERVABLE_CHANNEL", ch])

    for rel in relationships[:8]:
        a, b = rel["pair"]
        pred = rel["relation_state"].upper()
        triples.append([f"{wid}:{a}", pred, b])
    for rel in preserved_couplings[:6]:
        a, b = rel["pair"]
        triples.append([f"{wid}:{a}", "NORMAL_COUPLING_PRESERVED", b])

    top = attribution.get("top_hypothesis")
    if top:
        triples.append([wid, "SUPPORTED_HYPOTHESIS", top])
    return triples


def build_evidence_json(
    analysis: WaferAnalysis,
    attribution: dict[str, Any],
    max_relationships: int = 10,
    max_preserved: int = 8,
) -> dict[str, Any]:
    """Produce compact, LLM-ready Evidence JSON with zero raw arrays and zero location data."""
    n_abn = len(analysis.abnormal_sensors)
    top_label = attribution.get("top_hypothesis", "")
    if n_abn == 0 and not analysis.multivariate_anomaly_flag:
        overall_status = "no_etch_anomaly_detected"
    elif top_label == NO_ETCH_GROUP and n_abn >= 1:
        if n_abn == 1 and analysis.abnormal_sensors[0]["pattern"] == "spike":
            overall_status = "possible_minor_transient_or_blip"
        else:
            overall_status = "minor_variation_within_normal_signature"
    elif n_abn > 0 or analysis.multivariate_anomaly_flag:
        overall_status = "anomalous_process_signature"
    else:
        overall_status = "indeterminate"

    # Keep abnormal records clean & human-legible for LLM consumption.
    abn_clean = [
        {
            "channel": r["channel"],
            "pattern": r["pattern"],
            "direction": r["direction"],
            "start_s": r["start_s"],
            "end_s": r["end_s"],
            "duration_s": r["duration_s"],
            "event_count": r["event_count"],
            "peak_delta": r["peak_delta"],
            "unit": r["unit"],
            "max_abs_z": r["max_abs_z"],
            "envelope_ratio": r["envelope_ratio"],
        }
        for r in sorted(analysis.abnormal_sensors, key=lambda x: -x["envelope_ratio"])
    ]

    norm_clean = [
        {
            "channel": r["channel"],
            "max_abs_z": r["max_abs_z"],
            "drift_delta": r["drift_delta"],
            "unit": r["unit"],
            "note": r["note"],
        }
        for r in analysis.normal_sensors
    ]

    rels_clean = analysis.relationships[:max_relationships]
    pres_clean = analysis.preserved_normal_couplings[:max_preserved]
    kg_triples = _build_kg_triples(
        analysis.wafer_id,
        abn_clean,
        norm_clean,
        analysis.missing_sensors,
        rels_clean,
        pres_clean,
        attribution,
    )

    return {
        "wafer_id": analysis.wafer_id,
        "overall_status": overall_status,
        "data_quality": {
            "live_channels": analysis.missing_info["live_channel_count"],
            "total_channels": analysis.missing_info["total_channels"],
            "overall_gap_pct": analysis.missing_info["overall_gap_pct"],
            "missing_channels": analysis.missing_sensors,
            "partial_gap_channels": analysis.missing_info["partial_gap_channels"],
            "unobservable_pairs_count": analysis.unobservable_pairs_count,
        },
        "multivariate_anomaly_score": analysis.multivariate_anomaly_score,
        "multivariate_anomaly_flag": analysis.multivariate_anomaly_flag,
        "abnormal_sensors": abn_clean,
        "normal_sensors": norm_clean,
        "missing_sensors": analysis.missing_sensors,
        "sensor_relationships": {
            "abnormal_or_shifted": rels_clean,
            "preserved_normal_couplings": pres_clean,
        },
        "attribution": attribution,
        "kg_triples": kg_triples,
    }


def render_deterministic_summary(evidence: dict[str, Any]) -> dict[str, str]:
    """Deterministic, zero-hallucination natural language summary (also used as offline fallback)."""
    wid = evidence["wafer_id"]
    status = evidence["overall_status"]
    abn = evidence["abnormal_sensors"]
    norm = evidence["normal_sensors"]
    miss = evidence["missing_sensors"]
    rels = evidence["sensor_relationships"]["abnormal_or_shifted"]
    pres = evidence["sensor_relationships"]["preserved_normal_couplings"]
    attr = evidence["attribution"]
    top = attr["top_hypothesis"]
    conf = attr["top_confidence"]

    if abn:
        abn_parts = []
        for r in abn:
            t_txt = f" starting near {r['start_s']}s" if r["start_s"] is not None else ""
            d_txt = f" ({r['duration_s']}s)" if r["duration_s"] else ""
            cnt_txt = f", {r['event_count']} events" if r["pattern"] == "multi_spike" else ""
            abn_parts.append(
                f"{r['channel']} showed a {r['direction']} {r['pattern']}{t_txt}{d_txt}"
                f" (delta {r['peak_delta']:+g} {r['unit']}, max |z|={r['max_abs_z']}{cnt_txt})"
            )
        abn_text = "; ".join(abn_parts) + "."
    else:
        abn_text = "No individual live sensor exceeded its healthy baseline envelope."

    if norm:
        names = ", ".join(r["channel"] for r in norm)
        norm_text = (
            f"{len(norm)} live sensor(s) remained within normal baseline bounds ({names}), "
            "providing ruling-out evidence against faults primarily driven by those channels."
        )
    else:
        norm_text = "No live sensors remained within normal bounds."

    rel_parts = []
    if rels:
        for r in rels[:4]:
            rel_parts.append(f"{r['pair'][0]} & {r['pair'][1]}: {r['relation_state']} ({r['note']})")
    if pres:
        p_names = ", ".join(f"{r['pair'][0]}-{r['pair'][1]}" for r in pres[:4])
        rel_parts.append(f"Preserved normal coupling observed for: {p_names}")
    rel_text = "; ".join(rel_parts) + "." if rel_parts else "No notable abnormal cross-sensor shifts detected."

    if miss:
        miss_text = (
            f"Unobservable (100% NaN) channel(s): {', '.join(miss)}. "
            "Faults exclusively affecting these channel(s) cannot be ruled in or out."
        )
    else:
        miss_text = "All 10 sensor channels were observable (partial random gaps interpolated)."

    if top == NO_ETCH_GROUP:
        poss = ", ".join(attr.get("possible_classes_if_normal", []))
        hyp_text = (
            f"Supported hypothesis: {top} (confidence {conf:.2f}). "
            f"Etch telemetry alone cannot distinguish among [{poss}]; "
            "defer to Vision Agent and Coordinator for final classification."
        )
    else:
        drivers = ", ".join(f"{d['feature']} ({d['log_odds_contrib']:+.2f})" for d in attr["supporting_drivers"][:3])
        hyp_text = (
            f"Supported hypothesis: {top} (confidence {conf:.2f}, correlation-based, not proven causation). "
            f"Top supporting drivers: {drivers or 'aggregate residual pattern'}."
        )

    exec_summary = (
        f"Wafer {wid} status={status} (multivariate score={evidence['multivariate_anomaly_score']:.2f}). "
        f"{len(abn)} abnormal, {len(norm)} normal, {len(miss)} missing channel(s). "
        f"Top supported hypothesis: {top} ({conf:.2f})."
    )
    return {
        "executive_summary": exec_summary,
        "abnormal_findings": abn_text,
        "normal_ruling_out_evidence": norm_text,
        "sensor_relationships": rel_text,
        "missing_data_caveat": miss_text,
        "supported_hypothesis": hyp_text,
    }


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


def translate_evidence_with_llm(
    evidence: dict[str, Any],
    llm_client: Any,
) -> dict[str, str]:
    """Translate structured Evidence JSON into natural language via a live `llm_client`.

    No silent offline fallback: raises loudly if `llm_client` is missing, errors, or
    returns output that does not match `LLM_RESPONSE_SCHEMA`.
    """
    if llm_client is None:
        raise ValueError("A live `llm_client` is required (offline fallback is disabled).")

    clean_ev = {k: v for k, v in evidence.items() if k != "narrative"}
    prompt = (
        "Translate the following wafer Process Correlation Evidence JSON into the required "
        "structured engineering summary:\n\n"
        + json.dumps(clean_ev, indent=2)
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


def to_networkx_graph(evidence_list: list[dict[str, Any]]):
    """Build a directed MultiDiGraph from one or more wafers' `kg_triples`."""
    import networkx as nx

    g = nx.MultiDiGraph()
    for ev in evidence_list:
        for subj, pred, obj in ev.get("kg_triples", []):
            g.add_edge(subj, obj, relation=pred, wafer_id=ev["wafer_id"])
    return g
