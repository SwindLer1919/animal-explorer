"""Task 8 - End-to-end evaluation of the compiled LangGraph application.

Image selection (all from the held-out TEST split, seed 42):
* 3 random images per class                         -> 30 "random" images
* 3 misclassified images + 3 correct low-confidence -> 6 "hard" images
Scenarios:
* main        all 36 images against the full knowledge base
* ablation    the 3 random Squirrel images against a collection built
              WITHOUT Squirrel passages (simulates missing evidence)

For every run we record classification correctness, retrieval relevance,
report completeness, whether the workflow followed the expected path, and
the end-to-end time. Reports are written to results/sample_reports/agent_eval/.

Usage:
    python src/build_vector_db.py --collection animal_explorer_kb_no_squirrel --exclude Squirrel
    python src/evaluate_agent.py
"""

import json
import os
import re

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

from agent import load_threshold  # noqa: E402
from config import (  # noqa: E402
    CHROMA_COLLECTION, CLASS_NAMES, DATA_DIR, MAX_RETRIEVAL_ATTEMPTS, RESULTS_DIR,
    SAMPLE_REPORTS_DIR, SEED,
)
from main import run, save_report  # noqa: E402
from report import SECTIONS  # noqa: E402

ABLATION_COLLECTION = "animal_explorer_kb_no_squirrel"
ABLATED_ANIMAL = "Squirrel"
IMG_DIR = DATA_DIR / "agent_eval_images"
OUT_DIR = RESULTS_DIR / "agent_eval"


def select_images() -> pd.DataFrame:
    preds = pd.read_csv(RESULTS_DIR / "test_predictions.csv")
    rng = np.random.default_rng(SEED)
    rows = []
    for cls in CLASS_NAMES:
        pool = preds[preds["true"] == cls]["dataset_index"].to_numpy()
        for i in rng.choice(pool, 3, replace=False):
            rows.append({"dataset_index": int(i), "true": cls, "group": "random"})
    used = {r["dataset_index"] for r in rows}
    rest = preds[~preds["dataset_index"].isin(used)]
    wrong = rest[~rest["correct"]].sample(3, random_state=SEED)
    low = rest[rest["correct"] & (rest["confidence"] < load_threshold())].sample(3, random_state=SEED)
    for df, group in [(wrong, "hard_misclassified"), (low, "hard_low_confidence")]:
        rows += [{"dataset_index": int(r.dataset_index), "true": r.true, "group": group}
                 for r in df.itertuples()]
    return pd.DataFrame(rows)


def materialise(sel: pd.DataFrame) -> pd.DataFrame:
    """Save the selected images as lossless PNG files (the agent reads files)."""
    from data import load_hf_dataset
    ds = load_hf_dataset()
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for r in sel.itertuples():
        p = IMG_DIR / f"{r.true}_{r.dataset_index}.png"
        if not p.exists():
            ds[r.dataset_index]["image"].convert("RGB").save(p)
        paths.append(str(p.relative_to(DATA_DIR.parent)))
    return sel.assign(image_path=paths)


def check_runs(df: pd.DataFrame) -> None:
    """Stop before overwriting saved results if any run failed technically."""
    failed = df[df["status"] == "failed"]
    if len(failed):
        raise SystemExit(f"{len(failed)} of {len(df)} runs failed, so the evaluation files were not "
                         f"updated. First error: {failed.iloc[0]['errors']}")


def expected_path(conf, threshold, evidence_available: bool) -> list[str]:
    if conf < threshold:
        return ["classify_image", "check_prediction", "generate_report", "finish"]
    loop = ["retrieve_information", "check_evidence"]
    if evidence_available:
        return ["classify_image", "check_prediction", *loop, "generate_report", "finish"]
    return ["classify_image", "check_prediction", *(loop * MAX_RETRIEVAL_ATTEMPTS),
            "generate_report", "finish"]


def completeness(result) -> float:
    """Share of required report parts that are present and filled."""
    rep = result["report"]
    required = ["## Animal Identification", "## Evidence", "## System Information"]
    score = [h in rep for h in required]
    if result["report_type"] == "grounded":
        for title, _ in SECTIONS:
            block = rep.split(f"### {title}", 1)[-1].split("###", 1)[0]
            score.append(f"### {title}" in rep and "No passage" not in block)
    return float(np.mean(score))


def evaluate_run(row, scenario, collection, threshold):
    res = run(row.image_path, threshold, collection, true_label=row.true,
              run_name=f"eval-{scenario}-{row.true}-{row.dataset_index}",
              tags=["task8", scenario, row.group])
    docs = res.get("retrieved_docs") or []
    evidence_available = not (collection == ABLATION_COLLECTION
                              and res.get("prediction") == ABLATED_ANIMAL)
    exp = expected_path(res["confidence"], threshold, evidence_available)
    name = re.sub(r"[^A-Za-z0-9_]+", "_", f"{scenario}_{row.true}_{row.dataset_index}")
    return res, {
        "scenario": scenario, "group": row.group, "dataset_index": row.dataset_index,
        "image_path": row.image_path, "true": row.true, "pred": res["prediction"],
        "confidence": round(res["confidence"], 4),
        "correct": res["prediction"] == row.true,
        "classification_status": res["classification_status"],
        "evidence_status": res.get("evidence_status", "not_run"),
        "retrieval_attempts": res.get("retrieval_attempts", 0),
        "num_retrieved": len(docs),
        "num_relevant_used": len(res.get("relevant_docs") or []),
        # relevance w.r.t. the TRUE animal: shows how classifier errors propagate
        "retrieval_precision_true_label": (np.mean([d["animal_label"] == row.true for d in docs])
                                           if docs else np.nan),
        "report_type": res["report_type"], "status": res["status"],
        "report_completeness": completeness(res),
        "path": " > ".join(res["node_path"]),
        "path_as_expected": res["node_path"] == exp,
        "elapsed_s": res["elapsed_s"], "errors": "; ".join(res["errors"]),
        "report_file": f"results/sample_reports/agent_eval/{name}.md",
    }


def summarise(df: pd.DataFrame) -> dict:
    main = df[df["scenario"] == "main"]
    conf = main[main["classification_status"] == "confident"]
    unc = main[main["classification_status"] == "uncertain"]
    abl = df[df["scenario"] == "ablation"]
    return {
        "num_runs": len(df), "num_images_main": len(main),
        "classes_covered": int(main["true"].nunique()),
        "classification_accuracy": round(main["correct"].mean(), 4),
        "accuracy_random_30": round(main[main["group"] == "random"]["correct"].mean(), 4),
        "flagged_uncertain": int(len(unc)),
        "wrong_predictions": int((~main["correct"]).sum()),
        "wrong_predictions_flagged_uncertain": int((~unc["correct"]).sum()),
        "wrong_but_confident": int((~conf["correct"]).sum()),
        "grounded_reports": int((main["report_type"] == "grounded").sum()),
        "retrieval_precision_true_label_confident_correct":
            round(conf[conf["correct"]]["retrieval_precision_true_label"].mean(), 4),
        "retrieval_precision_true_label_confident_wrong":
            (round(conf[~conf["correct"]]["retrieval_precision_true_label"].mean(), 4)
             if (~conf["correct"]).any() else None),
        "mean_report_completeness_grounded":
            round(main[main["report_type"] == "grounded"]["report_completeness"].mean(), 4),
        "transitions_as_expected": f"{int(df['path_as_expected'].sum())}/{len(df)}",
        "ablation_no_evidence_reports": f"{int((abl['report_type'] == 'no_evidence').sum())}/{len(abl)}",
        "time_s_mean": round(df["elapsed_s"].mean(), 3),
        "time_s_median": round(df["elapsed_s"].median(), 3),
        "time_s_max": round(df["elapsed_s"].max(), 3),
        "time_s_mean_by_type": df.groupby("report_type")["elapsed_s"].mean().round(3).to_dict(),
    }


def main():
    os.chdir(DATA_DIR.parent)  # image paths are relative to the project root
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (SAMPLE_REPORTS_DIR / "agent_eval").mkdir(parents=True, exist_ok=True)
    threshold = load_threshold()
    sel = materialise(select_images())

    # Warm-up run so model loading time is not counted in the first measurement.
    run(sel.iloc[0].image_path, threshold, CHROMA_COLLECTION, tags=["warmup"])

    runs = [evaluate_run(r, "main", CHROMA_COLLECTION, threshold) for r in sel.itertuples()]
    abl = sel[(sel["true"] == ABLATED_ANIMAL) & (sel["group"] == "random")]
    runs += [evaluate_run(r, "ablation", ABLATION_COLLECTION, threshold) for r in abl.itertuples()]

    df = pd.DataFrame([row for _, row in runs])
    check_runs(df)
    df = df.drop(columns="errors")
    for res, row in runs:
        save_report(res, f"agent_eval/{row['report_file'].rsplit('/', 1)[-1][:-3]}")
    df.to_csv(OUT_DIR / "agent_eval_runs.csv", index=False)
    summary = {"threshold": threshold, **summarise(df)}
    (OUT_DIR / "agent_eval_summary.json").write_text(json.dumps(summary, indent=2))

    cols = ["scenario", "group", "true", "pred", "confidence", "classification_status",
            "evidence_status", "report_type", "path_as_expected", "elapsed_s"]
    print(df[cols].to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
