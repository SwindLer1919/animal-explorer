"""Bonus - Gradio web interface for the Animal Explorer agent.

    python src/app.py            # then open http://127.0.0.1:7860

Upload a photo -> the LangGraph agent classifies it, retrieves knowledge-base
passages and shows the report. Every run is saved by a SQLite checkpointer
(checkpoints/agent_checkpoints.sqlite) under its own thread_id.

Human-in-the-loop: if "Ask me when the model is unsure" is ticked and the
confidence is below the threshold, the graph pauses in the `human_review` node
(LangGraph interrupt). The UI then shows the top candidates; the user confirms
or corrects the label (the run resumes and retrieves facts for that label) or
rejects it (the run resumes and writes the uncertain report).
"""

import uuid

from dotenv import load_dotenv

load_dotenv()  # LangSmith tracing also works for UI runs if .env is configured

import gradio as gr  # noqa: E402
from langgraph.types import Command  # noqa: E402

from agent import compile_app, initial_state, load_threshold, make_sqlite_checkpointer  # noqa: E402
from config import CLASS_NAMES, DATA_DIR  # noqa: E402

CHECKPOINTER = make_sqlite_checkpointer()
GRAPHS = {True: compile_app(CHECKPOINTER, hitl=True),
          False: compile_app(CHECKPOINTER, hitl=False)}

EXAMPLES = [DATA_DIR / "agent_eval_images" / n for n in
            ("Elephant_13049.png", "Dog_7992.png", "Dog_12397.png", "Butterfly_1109.png")]
EXAMPLES = [[str(p)] for p in EXAMPLES if p.exists()]

STATUS_TEXT = {
    "success": "✅ Grounded report: confident prediction, enough evidence in the knowledge base.",
    "completed_uncertain": "⚠️ Uncertain: confidence below the threshold, no facts reported.",
    "completed_no_evidence": "⚠️ No evidence: the knowledge base had too little about this animal.",
    "failed": "❌ Classification failed (see the report).",
}


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id},
            "run_name": "animal-explorer-ui", "tags": ["gradio"]}


def _top_k(values: dict) -> dict:
    return {c["label"]: c["confidence"] for c in values.get("top_k", [])}


def _trace(values: dict, thread_id: str) -> str:
    lines = [f"**Thread id (checkpoint):** `{thread_id}`", "",
             "**Workflow path:** " + " → ".join(values.get("node_path", [])), "",
             "**Decisions:**"]
    lines += [f"- {d}" for d in values.get("decisions", [])] or ["- none"]
    if values.get("warnings"):
        lines += ["", "**Warnings:**"] + [f"- {w}" for w in values["warnings"]]
    if values.get("errors"):
        lines += ["", "**Errors:**"] + [f"- {e}" for e in values["errors"]]
    return "\n".join(lines)


def _render(result, thread_id: str):
    """Turn a graph result (finished or paused) into UI updates."""
    values = result.value
    if result.interrupts:  # paused in human_review
        ask = result.interrupts[0].value
        status = (f"⏸️ **Waiting for you.** The model says **{ask['prediction']}** with only "
                  f"{ask['confidence']:.1%} confidence. Pick the correct animal below and "
                  f"press *Confirm*, or press *Reject* to keep the uncertain report.")
        return (_top_k(values), status, "", _trace(values, thread_id), thread_id,
                gr.update(visible=True),
                gr.update(value=ask["prediction"], choices=ask["options"]))
    if values.get("classification_status") == "human_confirmed" and values.get("status") == "success":
        status = (f"✅ Grounded report for **{values['prediction']}**, the label you confirmed "
                  f"(model said {values.get('model_prediction')}).")
    else:
        status = STATUS_TEXT.get(values.get("status"), values.get("status", ""))
    return (_top_k(values), status, values.get("report", ""), _trace(values, thread_id),
            thread_id, gr.update(visible=False), gr.update())


def analyze(image_path, threshold, ask_human):
    if not image_path:
        raise gr.Error("Please upload an image first.")
    thread_id = str(uuid.uuid4())
    graph = GRAPHS[bool(ask_human)]
    result = graph.invoke(initial_state(image_path=image_path, threshold=threshold),
                          config=_config(thread_id), version="v2")
    return _render(result, thread_id)


def resume(thread_id, label):
    if not thread_id:
        raise gr.Error("Nothing to resume.")
    result = GRAPHS[True].invoke(Command(resume={"label": label}),
                                 config=_config(thread_id), version="v2")
    return _render(result, thread_id)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Animal Explorer") as demo:
        gr.Markdown("# 🐾 Animal Explorer\nUpload an animal photo. A ResNet18 classifier "
                    "identifies it, ChromaDB retrieves facts from the knowledge base and a "
                    "LangGraph agent writes a grounded report.")
        thread = gr.State("")
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(type="filepath", label="Animal photo", height=320)
                threshold = gr.Slider(0.30, 0.99, value=load_threshold(), step=0.01,
                                      label="Confidence threshold")
                ask_human = gr.Checkbox(value=True, label="Ask me when the model is unsure "
                                                          "(human-in-the-loop)")
                run_btn = gr.Button("Analyze", variant="primary")
                if EXAMPLES:
                    gr.Examples(EXAMPLES, inputs=image, label="Test-set examples")
            with gr.Column(scale=1):
                top_k = gr.Label(num_top_classes=3, label="Top-3 predictions")
                status = gr.Markdown()
                with gr.Group(visible=False) as review:
                    label = gr.Dropdown(CLASS_NAMES, label="Which animal is it?")
                    with gr.Row():
                        confirm_btn = gr.Button("Confirm", variant="primary")
                        reject_btn = gr.Button("Reject (keep uncertain report)")
        with gr.Tabs():
            with gr.Tab("Report"):
                report = gr.Markdown()
            with gr.Tab("Agent trace"):
                trace = gr.Markdown()

        outputs = [top_k, status, report, trace, thread, review, label]
        run_btn.click(analyze, [image, threshold, ask_human], outputs)
        confirm_btn.click(resume, [thread, label], outputs)
        reject_btn.click(lambda t: resume(t, None), [thread], outputs)
    return demo


if __name__ == "__main__":
    build_ui().launch(theme=gr.themes.Soft())
