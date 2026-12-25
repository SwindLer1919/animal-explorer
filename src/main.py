"""Entry point: run the compiled LangGraph agent on one animal image.

Usage:
    python src/main.py --image path/to/animal.jpg
    python src/main.py --image cat.jpg --threshold 0.9 --save
    python src/main.py --export-graph            # writes results/langgraph_workflow.mmd/.png
    python src/main.py --export-test-images 3    # saves 3 test-split images per class to data/test_images/

LangSmith tracing: copy .env.example to .env and fill in your key; it is read
automatically. Never put the key in the source code.
"""

import argparse
import json
import re
import sys

from dotenv import load_dotenv

load_dotenv()  # must run before LangGraph/LangSmith read the environment

from agent import app, export_graph, initial_state  # noqa: E402
from config import CHROMA_COLLECTION, CLASS_NAMES, DATA_DIR, SAMPLE_REPORTS_DIR, SEED  # noqa: E402


def run(image_path: str, threshold=None, collection=CHROMA_COLLECTION, true_label=None,
        run_name="animal-explorer", tags=None):
    state = initial_state(image_path=image_path, true_label=true_label,
                          threshold=threshold, collection=collection)
    config = {"run_name": run_name, "tags": tags or [],
              "metadata": {"image_path": image_path, "true_label": true_label,
                           "collection": collection}}
    return app.invoke(state, config=config)


def save_report(result: dict, name: str):
    safe = re.sub(r"[^A-Za-z0-9_./-]+", "_", name)  # "/" allows a sub-folder
    (SAMPLE_REPORTS_DIR / safe).parent.mkdir(parents=True, exist_ok=True)
    (SAMPLE_REPORTS_DIR / f"{safe}.md").write_text(result["report"])
    summary = {k: result.get(k) for k in [
        "image_path", "true_label", "prediction", "confidence", "top_k",
        "confidence_threshold", "classification_status", "retrieval_attempts",
        "retrieval_mode", "evidence_status", "evidence_details", "report_type", "status",
        "node_path", "decisions", "warnings", "errors", "elapsed_s", "collection"]}
    (SAMPLE_REPORTS_DIR / f"{safe}.json").write_text(json.dumps(summary, indent=2))
    return SAMPLE_REPORTS_DIR / f"{safe}.md"


def export_test_images(per_class: int):
    """Write a few held-out test images to disk so they can be used as inputs."""
    import numpy as np
    from data import load_hf_dataset, load_split

    ds, idx = load_hf_dataset(), np.array(load_split()["indices"]["test"])
    labels = np.array(ds["label"])[idx]
    rng = np.random.default_rng(SEED)
    out = DATA_DIR / "test_images"
    out.mkdir(parents=True, exist_ok=True)
    for c, name in enumerate(CLASS_NAMES):
        for i in rng.choice(idx[labels == c], per_class, replace=False):
            # PNG is lossless, so the pixels are exactly the dataset's pixels
            # (re-saving as JPEG would add compression noise and can change predictions).
            ds[int(i)]["image"].convert("RGB").save(out / f"{name}_{int(i)}.png")
    print(f"Saved {per_class * len(CLASS_NAMES)} images to {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image")
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--collection", default=CHROMA_COLLECTION)
    p.add_argument("--save", action="store_true", help="save report to results/sample_reports")
    p.add_argument("--export-graph", action="store_true")
    p.add_argument("--export-test-images", type=int, metavar="N")
    a = p.parse_args()

    if a.export_graph:
        for path in export_graph(app):
            print("Saved", path)
    if a.export_test_images:
        export_test_images(a.export_test_images)
    if a.image:
        result = run(a.image, a.threshold, a.collection)
        print(result["report"])
        print("\nPath:", " -> ".join(result["node_path"]))
        for d in result["decisions"]:
            print("Decision:", d)
        print(f"Status: {result['status']} ({result['elapsed_s']} s)")
        for e in result["errors"]:
            print("ERROR:", e, file=sys.stderr)
        if a.save:
            print("Saved", save_report(result, f"report_{a.image.rsplit('/', 1)[-1]}"))
        if result["status"] == "failed":
            sys.exit(1)
    if not (a.image or a.export_graph or a.export_test_images):
        p.print_help()


if __name__ == "__main__":
    main()
