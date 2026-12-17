"""Task 3 - Semantic search over the persistent ChromaDB collection.

The collection is loaded from disk (no re-indexing). Results carry the record
id, animal, topic, source references and the cosine distance / similarity.

Usage:
    python src/retrieve.py --animal Elephant --k 6
    python src/retrieve.py --query "What do spiders eat?" --k 3
"""

import argparse

import chromadb
from sentence_transformers import SentenceTransformer

from config import CHROMA_COLLECTION, CHROMA_DIR, EMBEDDING_MODEL

# One question per KB topic. Used for the per-topic retrieval mode, which
# guarantees that the report gets one passage for each section.
TOPIC_QUESTIONS = {
    "identification": "What does a {a} look like and how can it be identified?",
    "habitat": "Where does the {a} live? What is its habitat and distribution?",
    "diet": "What does the {a} eat? Describe its diet and feeding.",
    "behavior": "How does the {a} behave? Describe its behavior, adaptations and communication.",
    "life_cycle": "What is the life cycle and reproduction of the {a}?",
    "ecology": "What is the ecological role of the {a} and what are interesting facts about it?",
}


def build_animal_query(label: str) -> str:
    """Single query covering the information the report needs."""
    return (f"Information about the {label}: physical characteristics and "
            f"identification, habitat, diet, behavior, life cycle and ecological role.")


class AnimalRetriever:
    def __init__(self, persist_dir=CHROMA_DIR, collection=CHROMA_COLLECTION,
                 model_name=EMBEDDING_MODEL, model=None):
        if not (persist_dir / "chroma.sqlite3").exists():
            raise FileNotFoundError(
                f"No ChromaDB found at {persist_dir}. Run `python src/build_vector_db.py`.")
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.collection = self.client.get_collection(collection)
        # An already-loaded embedding model can be shared between retrievers.
        self.model = model or SentenceTransformer(model_name)
        self.labels = sorted({m["animal_label"] for m in
                              self.collection.get(include=["metadatas"])["metadatas"]})

    # ------------------------------------------------------------------
    def search(self, query: str, k: int = 5, animal: str | None = None,
               topic_key: str | None = None) -> list[dict]:
        """Top-k most similar passages, optionally filtered by metadata."""
        conditions = []
        if animal:
            conditions.append({"animal_label": animal})
        if topic_key:
            conditions.append({"topic_key": topic_key})
        where = None
        if len(conditions) == 1:
            where = conditions[0]
        elif conditions:
            where = {"$and": conditions}

        emb = self.model.encode([query], normalize_embeddings=True).tolist()
        res = self.collection.query(query_embeddings=emb, n_results=k, where=where,
                                    include=["documents", "metadatas", "distances"])
        hits = []
        for rank, (doc, meta, dist) in enumerate(zip(
                res["documents"][0], res["metadatas"][0], res["distances"][0]), 1):
            hits.append({
                "rank": rank,
                "record_id": meta["record_id"],
                "animal_label": meta["animal_label"],
                "topic": meta["topic"],
                "topic_key": meta["topic_key"],
                "text": doc,
                "sources": meta.get("sources", ""),
                "distance": round(float(dist), 4),
                "similarity": round(1.0 - float(dist), 4),
                "query": query,
            })
        return hits

    # ------------------------------------------------------------------
    def retrieve_for_animal(self, label: str, k: int = 6, mode: str = "filtered") -> list[dict]:
        """Retrieve evidence for a predicted animal label.

        mode = "semantic":  pure similarity search, no metadata filter
        mode = "filtered":  same query, restricted to passages of `label`
        mode = "per_topic": one targeted question per topic (top-1 each),
                            restricted to `label`; returns up to 6 passages
        """
        if mode == "semantic":
            return self.search(build_animal_query(label), k)
        if mode == "filtered":
            return self.search(build_animal_query(label), k, animal=label)
        if mode == "per_topic":
            hits = []
            for key, template in TOPIC_QUESTIONS.items():
                hits += self.search(template.format(a=label.lower()), 1,
                                    animal=label, topic_key=key)
            for i, h in enumerate(hits, 1):
                h["rank"] = i
            return hits[:k]
        raise ValueError(f"unknown mode {mode!r}")


def print_hits(hits):
    for h in hits:
        print(f"[{h['rank']}] {h['record_id']} | {h['animal_label']:<9} | "
              f"{h['topic']:<38} | dist={h['distance']:.3f} sim={h['similarity']:.3f}")
        print(f"     {h['text'][:140]}...")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--animal")
    g.add_argument("--query")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--mode", default="filtered", choices=["semantic", "filtered", "per_topic"])
    a = p.parse_args()
    r = AnimalRetriever()
    hits = r.retrieve_for_animal(a.animal, a.k, a.mode) if a.animal else r.search(a.query, a.k)
    print_hits(hits)
