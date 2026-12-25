"""Task 4/5 - LangGraph agent: classify -> check -> retrieve -> check -> report.

Graph (two conditional decisions, bounded fallback loop):

    START -> classify_image -> check_prediction
    check_prediction --confident--> retrieve_information
    check_prediction --uncertain / error--> generate_report
    retrieve_information -> check_evidence
    check_evidence --sufficient--> generate_report
    check_evidence --insufficient & attempts < MAX--> retrieve_information (fallback)
    check_evidence --insufficient & attempts == MAX--> generate_report
    generate_report -> finish -> END

The fallback loop is bounded by MAX_RETRIEVAL_ATTEMPTS, so the workflow can
never run forever.

Bonus - human-in-the-loop (build_graph(hitl=True)): the "uncertain" branch goes
to a `human_review` node instead of straight to the report. That node pauses
the graph with LangGraph's `interrupt()`; the state is saved by a checkpointer
(SQLite, see make_sqlite_checkpointer) under a thread_id, and the run continues
later with `Command(resume={"label": ...})`:

    check_prediction --uncertain--> human_review
    human_review --confirmed--> retrieve_information   (human picked a label)
    human_review --rejected--> generate_report         (uncertain report)

The default graph (hitl=False) is unchanged, so all Task 4-8 results still hold.

LangSmith tracing is switched on purely through environment variables
(LANGSMITH_TRACING / LANGSMITH_API_KEY / LANGSMITH_PROJECT, see .env.example):
every graph run, node and the @traceable tool calls below show up as a trace.
"""

import json
import operator
import time
from pathlib import Path
from typing import Annotated, Literal

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from langsmith import traceable
from typing_extensions import TypedDict

from config import (
    CHECKPOINT_DB, CHROMA_COLLECTION, CLASS_NAMES, DEFAULT_CONFIDENCE_THRESHOLD, EVIDENCE_BEST_SIMILARITY,
    EVIDENCE_MIN_DOCS, EVIDENCE_MIN_SIMILARITY, MAX_RETRIEVAL_ATTEMPTS,
    RESULTS_DIR, RETRIEVAL_TOP_K,
)
from report import generate_report as render_report
from report import report_type


# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------
class AgentState(TypedDict, total=False):
    # input
    image_path: str
    image: object                       # optional PIL image (used by evaluation)
    true_label: str | None              # only known in evaluation runs
    confidence_threshold: float
    collection: str                     # ChromaDB collection to query
    # classification
    prediction: str | None
    confidence: float
    top_k: list[dict]
    classification_status: Literal["confident", "uncertain", "error", "human_confirmed"]
    model_prediction: str | None        # model's own label if a human overrode it (HITL)
    human_review: dict                  # what the human answered (HITL)
    # retrieval
    retrieval_query: str
    retrieval_mode: str
    retrieval_attempts: int
    retrieval_failed: bool              # the last search raised an exception
    retrieved_docs: list[dict]
    relevant_docs: list[dict]
    evidence_status: Literal["sufficient", "insufficient", "error"]
    evidence_details: dict
    # output
    report: str
    report_type: str
    status: str
    # bookkeeping (lists are appended to, not overwritten, by each node)
    node_path: Annotated[list[str], operator.add]
    decisions: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
    start_time: float
    elapsed_s: float


# ---------------------------------------------------------------------------
# Heavy resources are loaded once and reused by every run
# ---------------------------------------------------------------------------
class Resources:
    _classifier = None
    _retrievers: dict = {}

    @classmethod
    def classifier(cls):
        if cls._classifier is None:
            from classify import AnimalClassifier
            cls._classifier = AnimalClassifier()
        return cls._classifier

    @classmethod
    def retriever(cls, collection: str):
        if collection not in cls._retrievers:
            from retrieve import AnimalRetriever
            shared = next(iter(cls._retrievers.values())).model if cls._retrievers else None
            cls._retrievers[collection] = AnimalRetriever(collection=collection, model=shared)
        return cls._retrievers[collection]


def load_threshold() -> float:
    path = RESULTS_DIR / "confidence_threshold.json"
    if path.exists():
        return float(json.loads(path.read_text())["threshold"])
    return DEFAULT_CONFIDENCE_THRESHOLD


# ---------------------------------------------------------------------------
# Traced tool calls (appear as child runs in LangSmith)
# ---------------------------------------------------------------------------
@traceable(run_type="tool", name="vision_classifier")
def run_classifier(image) -> dict:
    return Resources.classifier().predict(image, top_k=3)


@traceable(run_type="retriever", name="chromadb_retrieval")
def run_retrieval(label: str, k: int, mode: str, collection: str) -> list[dict]:
    return Resources.retriever(collection).retrieve_for_animal(label, k, mode)


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
def classify_image(state: AgentState) -> dict:
    """Predict the animal class and its softmax confidence."""
    try:
        image = state.get("image") or state["image_path"]
        if isinstance(image, str) and not Path(image).exists():
            raise FileNotFoundError(f"image not found: {image}")
        res = run_classifier(image)
        return {"prediction": res["label"], "confidence": res["confidence"],
                "top_k": res["top_k"], "node_path": ["classify_image"]}
    except Exception as exc:  # the agent reports the error instead of crashing
        return {"prediction": None, "confidence": 0.0, "top_k": [],
                "errors": [f"classification failed: {exc}"],
                "node_path": ["classify_image"]}


def check_prediction(state: AgentState) -> dict:
    """Decision 1: is the classification confident enough to be trusted?"""
    t = state["confidence_threshold"]
    if state.get("prediction") is None:
        status, msg = "error", "no prediction available -> error report"
    elif state["confidence"] >= t:
        status, msg = "confident", (f"confidence {state['confidence']:.3f} >= {t:.2f} "
                                    "-> retrieve information")
    else:
        status, msg = "uncertain", (f"confidence {state['confidence']:.3f} < {t:.2f} "
                                    "-> treated as uncertain")
    out = {"classification_status": status, "decisions": [f"check_prediction: {msg}"],
           "node_path": ["check_prediction"]}
    if status == "uncertain":
        out["warnings"] = [f"Low classification confidence ({state['confidence']:.1%}); "
                           f"the prediction '{state['prediction']}' is not reliable."]
    return out


def retrieve_information(state: AgentState) -> dict:
    """Query ChromaDB for the predicted animal.

    Attempt 1: animal query restricted to the predicted label (metadata filter).
    Attempt 2 (fallback): unfiltered semantic search with a larger k, in case
    the label metadata does not match; check_evidence then keeps only passages
    about the predicted animal.
    """
    attempt = state.get("retrieval_attempts", 0) + 1
    label = state["prediction"]
    if attempt == 1:
        mode, k = "filtered", RETRIEVAL_TOP_K
    else:
        mode, k = "semantic", RETRIEVAL_TOP_K + 4
    from retrieve import build_animal_query
    out = {"retrieval_attempts": attempt, "retrieval_mode": mode,
           "retrieval_query": build_animal_query(label),
           "node_path": ["retrieve_information"]}
    try:
        out["retrieved_docs"] = run_retrieval(label, k, mode, state["collection"])
        out["retrieval_failed"] = False
    except Exception as exc:
        out["retrieved_docs"] = []
        out["retrieval_failed"] = True
        out["errors"] = [f"retrieval attempt {attempt} failed: {exc}"]
    if attempt > 1:
        out["warnings"] = [f"Fallback retrieval used (attempt {attempt}, mode '{mode}')."]
    return out


def check_evidence(state: AgentState) -> dict:
    """Decision 2: did retrieval return enough relevant passages?"""
    docs = state.get("retrieved_docs", [])
    label = state["prediction"]
    relevant = [d for d in docs if d["animal_label"] == label
                and d["similarity"] >= EVIDENCE_MIN_SIMILARITY]
    best = max((d["similarity"] for d in relevant), default=0.0)
    ok = len(relevant) >= EVIDENCE_MIN_DOCS and best >= EVIDENCE_BEST_SIMILARITY
    details = {"num_retrieved": len(docs), "num_relevant": len(relevant),
               "best_similarity": round(best, 4),
               "topics_covered": sorted({d["topic_key"] for d in relevant}),
               "rule": f">= {EVIDENCE_MIN_DOCS} passages about '{label}' with similarity "
                       f">= {EVIDENCE_MIN_SIMILARITY} and best >= {EVIDENCE_BEST_SIMILARITY}"}
    attempts = state.get("retrieval_attempts", 0)
    # "error" = the search itself broke (e.g. no index), "insufficient" = nothing relevant found
    failed = state.get("retrieval_failed", False)
    status = "sufficient" if ok else "error" if failed else "insufficient"
    if ok:
        msg = f"{len(relevant)} relevant passages (best {best:.3f}) -> grounded report"
    elif failed and attempts >= MAX_RETRIEVAL_ATTEMPTS:
        msg = f"search failed after {attempts} attempts -> retrieval-error report"
    elif failed:
        msg = "search failed -> fallback retrieval"
    elif attempts < MAX_RETRIEVAL_ATTEMPTS:
        msg = f"only {len(relevant)} relevant passages -> fallback retrieval"
    else:
        msg = f"only {len(relevant)} relevant passages after {attempts} attempts -> no-evidence report"
    out = {"relevant_docs": relevant, "evidence_status": status,
           "evidence_details": details, "decisions": [f"check_evidence: {msg}"],
           "node_path": ["check_evidence"]}
    if not ok and attempts >= MAX_RETRIEVAL_ATTEMPTS:
        out["warnings"] = ["The knowledge base could not be searched (see errors)." if failed else
                           f"Insufficient evidence in the knowledge base for '{label}'."]
    return out


def human_review(state: AgentState) -> dict:
    """Bonus (HITL): pause and ask a person to confirm or correct an uncertain label.

    interrupt() stops the run and hands the payload to the caller (CLI / Gradio).
    On resume, the node runs again from the top and interrupt() returns the
    human's answer: {"label": "<class>"} to confirm/correct, or {"label": None}
    to reject. Everything above interrupt() must therefore be side-effect free.
    """
    answer = interrupt({
        "question": "The classifier is not confident. Which animal is in the image?",
        "prediction": state.get("prediction"),
        "confidence": state.get("confidence"),
        "top_k": state.get("top_k", []),
        "options": CLASS_NAMES,
    }) or {}
    label = answer.get("label")
    out = {"human_review": {"label": label, "model_prediction": state.get("prediction")},
           "node_path": ["human_review"]}
    if label in CLASS_NAMES:
        verb = "confirmed" if label == state.get("prediction") else "corrected to"
        out.update({
            "classification_status": "human_confirmed",
            "model_prediction": state.get("prediction"),
            "prediction": label,
            "decisions": [f"human_review: user {verb} '{label}' -> retrieve information"],
            "warnings": [f"Label '{label}' was {verb.split()[0]} by a human reviewer "
                         f"(model said '{state.get('prediction')}' at "
                         f"{state.get('confidence', 0):.1%})."],
        })
    else:
        out["decisions"] = ["human_review: user rejected the prediction -> uncertain report"]
    return out


def generate_report(state: AgentState) -> dict:
    return {"report": render_report(state), "report_type": report_type(state),
            "node_path": ["generate_report"]}


def finish(state: AgentState) -> dict:
    kind = state.get("report_type")
    status = {"grounded": "success", "uncertain": "completed_uncertain",
              "no_evidence": "completed_no_evidence", "retrieval_error": "failed",
              "error": "failed"}.get(kind, "unknown")
    # A human-reviewed run includes the time the person took to answer (and may
    # even finish in another process), so no execution time is reported for it.
    timed = state.get("start_time") and not state.get("human_review")
    elapsed = time.perf_counter() - state["start_time"] if timed else None
    return {"status": status, "elapsed_s": round(elapsed, 3) if elapsed else None,
            "node_path": ["finish"]}


# ---------------------------------------------------------------------------
# Routers (conditional edges)
# ---------------------------------------------------------------------------
# The returned strings are edge labels; build_graph maps them to nodes.
def route_after_prediction(state: AgentState) -> Literal["confident", "uncertain", "error"]:
    return state["classification_status"]


def route_after_review(state: AgentState) -> Literal["confirmed", "rejected"]:
    return "confirmed" if state.get("classification_status") == "human_confirmed" else "rejected"


def route_after_evidence(state: AgentState) -> Literal["sufficient", "fallback", "insufficient"]:
    if state["evidence_status"] == "sufficient":
        return "sufficient"
    if state.get("retrieval_attempts", 0) < MAX_RETRIEVAL_ATTEMPTS:
        return "fallback"
    return "insufficient"


# ---------------------------------------------------------------------------
# Graph construction + compilation (Task 5)
# ---------------------------------------------------------------------------
def build_graph(hitl: bool = False) -> StateGraph:
    """hitl=True adds the human_review step on the uncertain branch (bonus)."""
    g = StateGraph(AgentState)
    g.add_node("classify_image", classify_image)
    g.add_node("check_prediction", check_prediction)
    g.add_node("retrieve_information", retrieve_information)
    g.add_node("check_evidence", check_evidence)
    g.add_node("generate_report", generate_report)
    g.add_node("finish", finish)

    g.add_edge(START, "classify_image")
    g.add_edge("classify_image", "check_prediction")
    g.add_conditional_edges("check_prediction", route_after_prediction,
                            {"confident": "retrieve_information",
                             "uncertain": "human_review" if hitl else "generate_report",
                             "error": "generate_report"})
    if hitl:
        g.add_node("human_review", human_review)
        g.add_conditional_edges("human_review", route_after_review,
                                {"confirmed": "retrieve_information",
                                 "rejected": "generate_report"})
    g.add_edge("retrieve_information", "check_evidence")
    g.add_conditional_edges("check_evidence", route_after_evidence,
                            {"sufficient": "generate_report",
                             "fallback": "retrieve_information",
                             "insufficient": "generate_report"})
    g.add_edge("generate_report", "finish")
    g.add_edge("finish", END)
    return g


def compile_app(checkpointer=None, hitl: bool = False):
    """`checkpointer` is optional for the default graph but required with hitl=True,
    because interrupt() must save the paused state somewhere."""
    if hitl and checkpointer is None:
        raise ValueError("human-in-the-loop needs a checkpointer (see make_sqlite_checkpointer)")
    return build_graph(hitl).compile(checkpointer=checkpointer)


def make_sqlite_checkpointer(path: Path = CHECKPOINT_DB):
    """Bonus: persist every step's state in a local SQLite file.

    Each run is stored under its config["configurable"]["thread_id"], so a run
    paused for human review survives a restart of the app and can be resumed,
    and the full step-by-step history can be inspected with get_state_history().
    """
    import sqlite3
    from langgraph.checkpoint.sqlite import SqliteSaver

    path.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))


def initial_state(image_path: str = "", image=None, true_label=None,
                  threshold: float | None = None,
                  collection: str = CHROMA_COLLECTION) -> AgentState:
    state: AgentState = {
        "image_path": image_path, "true_label": true_label,
        "confidence_threshold": threshold if threshold is not None else load_threshold(),
        "collection": collection, "retrieval_attempts": 0,
        "node_path": [], "decisions": [], "warnings": [], "errors": [],
        "start_time": time.perf_counter(),
    }
    if image is not None:
        state["image"] = image
    return state


def _draw_graphviz(graph, path: Path, hitl: bool = False):
    """Render with Graphviz, keeping one labelled arrow per conditional branch."""
    import pygraphviz as pgv

    g = pgv.AGraph(directed=True, strict=False, rankdir="TB")
    g.node_attr.update(shape="box", style="rounded,filled", fillcolor="#f2f0ff",
                       fontname="Helvetica")
    for node in graph.nodes:
        if node in ("__start__", "__end__"):
            g.add_node(node, label=node.strip("_"), shape="oval", fillcolor="#bfb6fc")
        else:
            g.add_node(node)
    for e in graph.edges:
        if not e.conditional:
            g.add_edge(e.source, e.target)
    # Conditional edges: one dashed arrow per branch label, read from the builder.
    for source, branches in build_graph(hitl).branches.items():
        for branch in branches.values():
            for label, target in branch.ends.items():
                g.add_edge(source, target, label=f" {label}", style="dashed",
                           color="#5b4bc4", fontsize=10)
    g.draw(str(path), prog="dot")


def export_graph(app, out_dir: Path = RESULTS_DIR, name: str = "langgraph_workflow",
                 hitl: bool = False) -> list[Path]:
    """Save the workflow diagram as Mermaid text and, if possible, PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    graph = app.get_graph()
    mmd = out_dir / f"{name}.mmd"
    mmd.write_text(graph.draw_mermaid())
    saved = [mmd]
    png = out_dir / f"{name}.png"
    try:  # Mermaid rendering through the mermaid.ink web service
        png.write_bytes(graph.draw_mermaid_png())
        saved.append(png)
    except Exception:
        try:  # offline alternative: Graphviz (needs `pip install pygraphviz`)
            _draw_graphviz(graph, png, hitl)
            saved.append(png)
        except Exception as exc:
            print(f"PNG export skipped ({exc.__class__.__name__}); the .mmd file can be "
                  f"rendered at https://mermaid.live")
    return saved


app = compile_app()
