"""Task 6 - Produce the three required LangSmith example traces.

1. trace-1-success           confident, correct classification + grounded report
2. trace-2-uncertain         low-confidence classification -> uncertain report
   trace-2b-wrong-confident  confident but WRONG classification (Dog seen as Chicken)
3. trace-3-missing-evidence  Squirrel against the KB collection without Squirrel
                             passages -> fallback retrieval -> no-evidence report
(+ trace-4-error             missing image file -> error handling)

Requirements: a .env file with LANGSMITH_TRACING=true, LANGSMITH_API_KEY and
LANGSMITH_PROJECT (see .env.example), the trained checkpoint in models/, and
both ChromaDB collections (see README). Missing test images are extracted from
the dataset automatically.

Usage:
    python src/trace_examples.py
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from langsmith import Client  # noqa: E402

from main import run  # noqa: E402

IMG = "data/agent_eval_images"
EXAMPLES = [
    ("trace-1-success", f"{IMG}/Elephant_13049.png", "animal_explorer_kb", "Elephant"),
    ("trace-2-uncertain", f"{IMG}/Dog_7992.png", "animal_explorer_kb", "Dog"),
    ("trace-2b-wrong-confident", f"{IMG}/Dog_12397.png", "animal_explorer_kb", "Dog"),
    ("trace-3-missing-evidence", f"{IMG}/Squirrel_23336.png",
     "animal_explorer_kb_no_squirrel", "Squirrel"),
    ("trace-4-error", f"{IMG}/does_not_exist.png", "animal_explorer_kb", None),
]


def ensure_image(path: str):
    """Extract a test image (name = <Label>_<dataset_index>.png) if it is missing."""
    p = Path(path)
    if p.exists() or "does_not_exist" in p.name:
        return
    from data import load_hf_dataset
    p.parent.mkdir(parents=True, exist_ok=True)
    idx = int(p.stem.rsplit("_", 1)[1])
    load_hf_dataset()[idx]["image"].convert("RGB").save(p)


def main():
    tracing = os.getenv("LANGSMITH_TRACING", "").lower() == "true" and os.getenv("LANGSMITH_API_KEY")
    if not tracing:
        print("WARNING: LangSmith tracing is not enabled (check your .env); "
              "the runs will execute but no traces will be sent.")
    for name, path, collection, true_label in EXAMPLES:
        ensure_image(path)
        res = run(path, collection=collection, true_label=true_label,
                  run_name=name, tags=["task6", name])
        print(f"{name:<26} pred={res['prediction']} conf={res['confidence']:.3f} "
              f"status={res['status']}\n   path: {' -> '.join(res['node_path'])}")

    if not tracing:
        return
    Client().flush()  # make sure all traces are uploaded before exiting
    project = os.getenv("LANGSMITH_PROJECT", "default")
    print(f"\nOpen https://smith.langchain.com -> Projects -> '{project}' and "
          f"take screenshots of the runs named trace-1 ... trace-4.")


if __name__ == "__main__":
    main()
