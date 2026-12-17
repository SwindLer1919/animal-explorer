"""Task 3 - Retrieval quality experiments with different top-k settings.

Experiments
-----------
1. Animal-level query (the query the agent sends for a predicted label),
   pure semantic search without filters, k in {3, 6, 10}:
     * precision@k       share of hits that belong to the queried animal
     * topic coverage    distinct topics of that animal among the hits (/6)
2. Same query with an animal metadata filter, k in {3, 6}: topic coverage.
3. 60 topic-specific questions (one per KB passage), unfiltered:
     Hit@1, Recall@3, Recall@5 and MRR of the exact target passage.
4. Similarity of the best hit for in-domain vs. out-of-domain animals,
   used to choose the evidence threshold of the agent.

Usage:
    python src/evaluate_retrieval.py
"""

import json

import pandas as pd

from config import CLASS_NAMES, RESULTS_DIR, TOPIC_KEYS
from build_vector_db import load_knowledge_base
from retrieve import TOPIC_QUESTIONS, AnimalRetriever, build_animal_query

OUT = RESULTS_DIR / "retrieval_eval"
OUT_OF_DOMAIN = ["Penguin", "Shark", "Giraffe", "Frog", "Octopus"]


def animal_level(r: AnimalRetriever, ks=(3, 6, 10)):
    rows = []
    for k in ks:
        for label in CLASS_NAMES:
            hits = r.search(build_animal_query(label), k)
            correct = [h for h in hits if h["animal_label"] == label]
            rows.append({
                "mode": "semantic", "k": k, "animal": label,
                "precision_at_k": len(correct) / k,
                "topic_coverage": len({h["topic_key"] for h in correct}) / 6,
                "mean_similarity": sum(h["similarity"] for h in hits) / k,
                "wrong_animals": ", ".join(sorted({h["animal_label"] for h in hits
                                                   if h["animal_label"] != label})),
            })
    for k in (3, 6):
        for label in CLASS_NAMES:
            hits = r.retrieve_for_animal(label, k, mode="filtered")
            rows.append({
                "mode": "filtered", "k": k, "animal": label, "precision_at_k": 1.0,
                "topic_coverage": len({h["topic_key"] for h in hits}) / 6,
                "mean_similarity": sum(h["similarity"] for h in hits) / k,
                "wrong_animals": "",
            })
    return pd.DataFrame(rows)


def topic_questions(r: AnimalRetriever):
    rows = []
    for rec in load_knowledge_base():
        key = TOPIC_KEYS[rec["topic"]]
        q = TOPIC_QUESTIONS[key].format(a=rec["animal_label"].lower())
        hits = r.search(q, 10)
        ids = [h["record_id"] for h in hits]
        rank = ids.index(rec["record_id"]) + 1 if rec["record_id"] in ids else None
        rows.append({
            "record_id": rec["record_id"], "animal": rec["animal_label"], "topic": key,
            "query": q, "rank_of_target": rank,
            "top1_record": ids[0], "top1_animal": hits[0]["animal_label"],
            "top1_similarity": hits[0]["similarity"],
        })
    df = pd.DataFrame(rows)
    rr = df["rank_of_target"].map(lambda x: 1 / x if x else 0.0)
    summary = {
        "num_queries": len(df),
        "hit_at_1": float((df["rank_of_target"] == 1).mean()),
        "recall_at_3": float((df["rank_of_target"] <= 3).mean()),
        "recall_at_5": float((df["rank_of_target"] <= 5).mean()),
        "mrr_at_10": float(rr.mean()),
        "top1_correct_animal": float((df["top1_animal"] == df["animal"]).mean()),
    }
    return df, summary


def domain_similarity(r: AnimalRetriever):
    rows = []
    for label, kind in [(a, "in_domain") for a in CLASS_NAMES] + \
                       [(a, "out_of_domain") for a in OUT_OF_DOMAIN]:
        top = r.search(build_animal_query(label), 1)[0]
        rows.append({"animal": label, "kind": kind, "top1_animal": top["animal_label"],
                     "top1_similarity": top["similarity"]})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    r = AnimalRetriever()

    al = animal_level(r)
    al.to_csv(OUT / "animal_level_per_class.csv", index=False)
    al_sum = (al.groupby(["mode", "k"])[["precision_at_k", "topic_coverage", "mean_similarity"]]
              .mean().round(4).reset_index())
    al_sum.to_csv(OUT / "animal_level_summary.csv", index=False)

    tq, tq_sum = topic_questions(r)
    tq.to_csv(OUT / "topic_questions.csv", index=False)

    dom = domain_similarity(r)
    dom.to_csv(OUT / "domain_similarity.csv", index=False)
    dom_sum = dom.groupby("kind")["top1_similarity"].agg(["min", "mean", "max"]).round(4)

    summary = {"animal_level": al_sum.to_dict(orient="records"),
               "topic_questions": tq_sum,
               "domain_similarity": dom_sum.reset_index().to_dict(orient="records")}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    print("== Animal-level query ==")
    print(al_sum.to_string(index=False))
    print("\n== Topic-specific questions (60) ==")
    print(json.dumps(tq_sum, indent=2))
    misses = tq[tq["rank_of_target"] != 1]
    if len(misses):
        print("\nNot ranked first:")
        print(misses[["record_id", "topic", "rank_of_target", "top1_record"]].to_string(index=False))
    print("\n== Best-hit similarity, in-domain vs out-of-domain ==")
    print(dom.to_string(index=False))
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
