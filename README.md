# Animal Explorer – Vision Classification, RAG and LangGraph Agents

CSE 3123 Mathematical Methods in Artificial Intelligence – homework by Nazmi Emir Özer (230316070).

- **Technical report:** [`report.pdf`](report.pdf)
- **Trained model:** `models/best_model.pt` is included (ResNet18, 45 MB), so the agent and the UI run
  without retraining. To reproduce it, run Tasks 1–2 below (or `notebooks/colab_train.ipynb` on Colab).
- **Quick start:** `pip install -r requirements.txt`, `python src/build_vector_db.py`, then
  `python src/main.py --image <photo>` or `python src/app.py` for the web UI.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Task 1 – Dataset preparation
```bash
python src/prepare_data.py
```
Downloads `Rapidata/Animals-10` (23,554 images, 10 classes), creates a stratified
70/15/15 split with `random_state=42`, and saves:

- `data/splits/split_indices.json` – index lists for train / val / test
- `data/splits/split_assignments.csv` – one row per image with its split
- `results/split_distribution.csv` / `.png` – class distribution per split
- `results/environment_prepare_data.json` – hardware and library versions

Augmentation (random resized crop, flip, rotation, color jitter) is applied only to the
training subset (`src/data.py`). Validation is used for model selection, test only for the
final evaluation.

## Task 2 – Image classification
Recommended: open `notebooks/colab_train.ipynb` in Google Colab (T4 GPU) and run all cells; it clones this repo itself.
```bash
python src/train.py --arch resnet18 --epochs 10 --batch-size 64 --lr 3e-4
python src/evaluate.py --split test
python src/classify.py path/to/image.jpg
```
- `src/model.py` – ImageNet-pretrained ResNet18 (or MobileNetV3-Small / EfficientNet-B0) with a new 10-class head
- `src/train.py` – AdamW + cosine LR, cross-entropy, AMP on GPU, early stopping; best checkpoint chosen by
  **validation macro-F1** → `models/best_model.pt`, `results/training_curves.png`, `results/training_config.json`
- `src/evaluate.py` – test accuracy, macro precision/recall/F1, per-class report, confusion matrices,
  per-image predictions (`results/test_predictions.csv`)
- `src/classify.py` – `classify_image(image)` → `{label, confidence, top_k}`; applies the EXIF rotation tag, so
  portrait phone photos are read upright

Training, validation and test performance (best epoch, 9 of 10; loss curves in `results/training_curves.png`):

| Split | Loss | Accuracy | Macro-F1 |
|---|---|---|---|
| Train (with augmentation) | 0.008 | 0.998 | 0.998 |
| Validation | 0.075 | 0.980 | 0.978 |
| Test | – | 0.972 | 0.969 |

The gap between train and validation shows mild overfitting; `report.pdf` (section 2) discusses it.

## Task 3 – Knowledge base and vector database
```bash
python src/build_vector_db.py              # embeds the 60 JSONL passages into ./chroma_db (persistent)
python src/retrieve.py --animal Elephant --k 6
python src/retrieve.py --query "What do spiders eat?" --k 3
python src/evaluate_retrieval.py           # top-k experiments -> results/retrieval_eval/
```
- Source: `knowledge_base/animal_explorer_knowledge_base.jsonl` only (PDF/TXT are the same content and are not indexed, to avoid duplicates)
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (384-d, normalised), cosine distance
- Metadata per passage: `record_id`, `animal_label`, `topic`, `topic_key`, `classification`, `scope_note`, `sources`, `source_document`
- Retrieval modes: `semantic` (no filter), `filtered` (restricted to the predicted animal), `per_topic` (one targeted question per topic)

## Task 4/5 – LangGraph agent
`src/agent.py` builds a `StateGraph` with the six required nodes and compiles it (`app = build_graph().compile()`).

```mermaid
flowchart TD
    S([start]) --> C[classify_image]
    C --> P{check_prediction}
    P -- confident --> R[retrieve_information]
    P -- "uncertain / error" --> G[generate_report]
    R --> E{check_evidence}
    E -- sufficient --> G
    E -- "fallback (attempt 2)" --> R
    E -- insufficient --> G
    G --> F[finish] --> X([end])
```

PNG export: [`results/langgraph_workflow.png`](results/langgraph_workflow.png)

| Node | Responsibility |
|---|---|
| `classify_image` | ResNet18 prediction + softmax confidence (errors are caught and recorded) |
| `check_prediction` | **Decision 1:** confidence ≥ threshold → retrieve; otherwise uncertain report (or error report) |
| `retrieve_information` | Attempt 1: ChromaDB query filtered by the predicted animal (k=6). Attempt 2 (fallback): unfiltered semantic search (k=10) |
| `check_evidence` | **Decision 2:** ≥3 passages about the predicted animal with similarity ≥0.40 and best ≥0.50 → grounded report; else fallback once, then no-evidence report (or a retrieval-error report if the search itself failed) |
| `generate_report` | Template report (Task 7) |
| `finish` | Final status + execution time |

- The loop between `check_evidence` and `retrieve_information` is bounded by `MAX_RETRIEVAL_ATTEMPTS = 2`.
- Confidence threshold **0.75** was chosen on the **validation** split (`src/select_threshold.py`,
  smallest threshold whose accepted predictions are ≥99% accurate; see `results/threshold_sweep_val.png`).
- Shared state (`AgentState`): image path, prediction, confidence, top-k, classification status, retrieval
  query/mode/attempts, retrieved and relevant documents, evidence status, report, status, node path,
  routing decisions, warnings, errors, timing.
- The default graph has no checkpointer; the Gradio app compiles it with a SQLite checkpointer (see the bonus section below).

```bash
python src/main.py --image path/to/animal.jpg --save
python src/main.py --export-graph            # results/langgraph_workflow.mmd (+ .png)
```

## Task 6 – LangSmith tracing
1. Create a free account at https://smith.langchain.com and an API key.
2. `cp .env.example .env` and fill in `LANGSMITH_API_KEY` (the key is never stored in the code).
3. Build the second ChromaDB collection used for the missing-evidence example:
   `python src/build_vector_db.py --collection animal_explorer_kb_no_squirrel --exclude Squirrel`
4. `python src/trace_examples.py` → runs `trace-1-success`, `trace-2-uncertain`, `trace-2b-wrong-confident`,
   `trace-3-missing-evidence`, `trace-4-error` in the LangSmith project.

Every graph run, node, routing decision (`decisions` field), the `vision_classifier` tool call and the
`chromadb_retrieval` retriever call appear in the trace.

## Task 7 – Report generation
`src/report.py` fills a Markdown template only with sentences copied from retrieved passages, each tagged with
its record id (e.g. `[KB-06-03]`), so the report contains no unsupported claims. Variants: grounded, uncertain,
no-evidence, retrieval error, classification error. Examples: `results/sample_reports/01_…06_*.md`.

## Task 8 – End-to-end evaluation
```bash
python src/evaluate_agent.py   # -> results/agent_eval/, results/sample_reports/agent_eval/
```
36 held-out test images (3 random per class + 3 misclassified + 3 low-confidence) and a missing-evidence
ablation (3 Squirrel images against the collection without Squirrel passages).

## Bonus: Gradio UI, SQLite checkpointing and human-in-the-loop

```bash
pip install -r requirements.txt      # adds gradio + langgraph-checkpoint-sqlite
python src/app.py                    # open http://127.0.0.1:7860
```

- **Web interface (`src/app.py`)**: upload a photo (or click a test-set example) and see the
  top-3 predictions, the Markdown report and an "Agent trace" tab (workflow path, decisions,
  warnings). The confidence threshold can be changed with a slider.
- **Checkpointing**: every UI run is compiled with a LangGraph `SqliteSaver`
  (`checkpoints/agent_checkpoints.sqlite`, not committed) and stored under its own `thread_id`,
  so each step's state is saved and can be inspected with `get_state_history()`. A run that is
  waiting for a human survives an app restart and can still be resumed.
- **Human-in-the-loop**: `build_graph(hitl=True)` sends the *uncertain* branch to a
  `human_review` node that pauses the graph with `interrupt()`. The UI shows the candidates;
  **Confirm** resumes with `Command(resume={"label": ...})` and the agent retrieves facts for
  the confirmed label (report marks it as human-confirmed and keeps the model's original
  prediction); **Reject** resumes to the uncertain report. The default graph used for Tasks 4-8
  (`build_graph()`) is unchanged.

```mermaid
flowchart TD
    S([start]) --> C[classify_image]
    C --> P{check_prediction}
    P -- confident --> R[retrieve_information]
    P -- uncertain --> H[/"human_review (interrupt)"/]
    P -- error --> G[generate_report]
    H -- "confirmed label" --> R
    H -- rejected --> G
    R --> E{check_evidence}
    E -- sufficient --> G
    E -- "fallback (attempt 2)" --> R
    E -- insufficient --> G
    G --> F[finish] --> X([end])
```

PNG export: [`results/langgraph_workflow_hitl.png`](results/langgraph_workflow_hitl.png)

<p>
  <img src="results/ui/01_grounded.png" width="49%" alt="Grounded run">
  <img src="results/ui/02_hitl_paused.png" width="49%" alt="Paused for human review">
</p>

*Left: confident prediction with a grounded report. Right: the model is unsure (Horse 73%), the
graph is paused and asks the user. The full report after confirming "Dog" is in
[`results/ui/03_hitl_confirmed.png`](results/ui/03_hitl_confirmed.png).*

## Acknowledgements
- Dataset: Rapidata/Animals-10 (https://huggingface.co/datasets/Rapidata/Animals-10), GPL-2.0
- Knowledge base: Animal Explorer Knowledge Base v1.0 (provided with the course)
- Embedding model: sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0)
- Pretrained model: torchvision ResNet18, ImageNet-1K weights (He et al., 2016)

### LangSmith trace evidence
Screenshots in `results/langsmith/`:
- `trace-1-success.png`, `trace-1-retrieval.png` – confident Elephant prediction, filtered ChromaDB retrieval (k=6), grounded report
- `trace-2-uncertain.png`, `trace-2-uncertain-check_prediction.png` – Dog image predicted as Horse with confidence 0.731 < 0.75 → uncertain report, retrieval skipped
- `trace-3-missing-evidence.png`, `trace-3-retrieve_information*.png` – Squirrel against the collection without Squirrel passages → two retrieval attempts (filtered, then semantic fallback) → no-evidence report
