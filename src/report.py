"""Task 7 - Template-based report generation (no LLM, no paid API).

Every factual sentence in the report is copied from a retrieved knowledge-base
passage and tagged with its record id, so the report cannot contain claims
that are not supported by the evidence.

Main report variants:
* grounded     confident prediction + sufficient evidence
* uncertain    confidence below the threshold -> no facts are presented as
               reliable, the top candidates are listed instead
* no_evidence  confident prediction but the KB did not return enough
               relevant passages
(plus error variants if classification or the knowledge-base search failed)
"""

from datetime import datetime

# Report section -> KB topic keys that feed it (in order of preference).
SECTIONS = [
    ("General description", ["identification"]),
    ("Habitat", ["habitat"]),
    ("Diet", ["diet"]),
    ("Behavior", ["behavior"]),
    ("Interesting facts", ["ecology", "life_cycle"]),
]


def _strip_label(text: str, label: str) -> str:
    """KB passages start with '<Animal>. ' - drop that prefix for readability."""
    prefix = f"{label}. "
    return text[len(prefix):] if text.startswith(prefix) else text


def _identification_block(state) -> list[str]:
    lines = ["## Animal Identification", ""]
    if state.get("prediction"):
        if state.get("classification_status") == "human_confirmed":
            lines += [f"- **Animal (confirmed by a human reviewer):** {state['prediction']}",
                      f"- **Model prediction:** {state.get('model_prediction')}"]
        else:
            lines.append(f"- **Predicted animal:** {state['prediction']}")
        lines.append(f"- **Classification confidence:** {state['confidence']:.1%} "
                     f"(threshold {state['confidence_threshold']:.0%})")
        if state.get("top_k"):
            cands = ", ".join(f"{c['label']} ({c['confidence']:.1%})" for c in state["top_k"])
            lines.append(f"- **Top candidates:** {cands}")
    else:
        lines.append("- **Predicted animal:** unavailable")
    return lines + [""]


def _information_block(state) -> list[str]:
    label = state["prediction"]
    docs = [d for d in state.get("relevant_docs", [])]
    by_topic = {}
    for d in docs:
        by_topic.setdefault(d["topic_key"], []).append(d)

    lines = ["## Retrieved Animal Information", ""]
    for title, keys in SECTIONS:
        lines.append(f"### {title}")
        found = [d for k in keys for d in by_topic.get(k, [])]
        if found:
            for d in found:
                lines.append(f"{_strip_label(d['text'], label)} [{d['record_id']}]")
                lines.append("")
        else:
            lines += ["_No passage about this topic was retrieved._", ""]
    return lines


def _evidence_block(state) -> list[str]:
    docs = state.get("retrieved_docs", [])
    lines = ["## Evidence", ""]
    if not docs:
        return lines + ["_No knowledge-base passages were retrieved._", ""]
    lines += ["| Record | Animal | Topic | Similarity | Used | Sources |",
              "|---|---|---|---|---|---|"]
    used = {d["record_id"] for d in state.get("relevant_docs", [])}
    for d in docs:
        lines.append(f"| {d['record_id']} | {d['animal_label']} | {d['topic']} | "
                     f"{d['similarity']:.3f} | {'yes' if d['record_id'] in used else 'no'} | "
                     f"{d.get('sources', '')} |")
    lines += ["", f"Retrieval query: _{state.get('retrieval_query', '')}_", ""]
    return lines


def _system_block(state) -> list[str]:
    lines = ["## System Information", "",
             f"- **Classification status:** {state.get('classification_status', 'n/a')}",
             f"- **Retrieval status:** {state.get('evidence_status', 'not run')}"
             f" (attempts: {state.get('retrieval_attempts', 0)},"
             f" mode: {state.get('retrieval_mode', 'n/a')})",
             f"- **Workflow path:** {' -> '.join(state.get('node_path', []) + ['generate_report', 'finish'])}"]
    warnings = state.get("warnings", [])
    errors = state.get("errors", [])
    lines.append("- **Warnings:** " + ("none" if not warnings else ""))
    lines += [f"  - {w}" for w in warnings]
    if errors:
        lines.append("- **Errors:**")
        lines += [f"  - {e}" for e in errors]
    lines += [f"- **Image:** `{state.get('image_path', '')}`",
              f"- **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ""]
    return lines


def report_type(state) -> str:
    if state.get("classification_status") == "error":
        return "error"
    if state.get("classification_status") == "uncertain":
        return "uncertain"
    if state.get("evidence_status") == "error":
        return "retrieval_error"
    if state.get("evidence_status") != "sufficient":
        return "no_evidence"
    return "grounded"


def generate_report(state) -> str:
    kind = report_type(state)
    title = state.get("prediction") or "Unknown animal"
    lines = [f"# Animal Explorer Report: {title}", ""]

    if kind == "grounded":
        lines += _identification_block(state) + _information_block(state)
    elif kind == "uncertain":
        lines += [f"> **Uncertain classification.** The model's confidence "
                  f"({state['confidence']:.1%}) is below the threshold "
                  f"({state['confidence_threshold']:.0%}). The animal could not be identified "
                  f"reliably, so no animal facts are presented. Please verify the image "
                  f"or provide a clearer photo.", ""]
        lines += _identification_block(state)
    elif kind == "retrieval_error":
        lines += [f"> **Retrieval failed.** The image was classified as "
                  f"**{state['prediction']}**, but the knowledge base could not be searched. "
                  f"This is a technical problem, not missing knowledge; see the errors below.", ""]
        lines += _identification_block(state)
    elif kind == "no_evidence":
        lines += [f"> **Insufficient evidence.** The image was classified as "
                  f"**{state['prediction']}**, but the knowledge base did not return enough "
                  f"relevant passages about this animal. No facts are reported to avoid "
                  f"unsupported claims.", ""]
        lines += _identification_block(state)
    else:
        lines += ["> **Classification failed.** See the errors below.", ""]

    lines += _evidence_block(state) + _system_block(state)
    return "\n".join(lines)
