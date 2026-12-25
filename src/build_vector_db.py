"""Task 3 - Build the persistent ChromaDB collection from the knowledge base.

Pipeline: JSONL file -> 60 passages -> sentence embeddings -> ChromaDB on disk.

Only the JSONL format is indexed (the PDF/TXT files contain the same passages
and would create duplicates). Every passage is short (44-61 words), well under
the 256-token limit of all-MiniLM-L6-v2, so each record is stored as one
document without further chunking.

Usage:
    python src/build_vector_db.py            # build (or reuse) the index
    python src/build_vector_db.py --rebuild  # delete and rebuild

Ablation used to test the agent's missing-evidence branch (Task 6/8):
    python src/build_vector_db.py --collection animal_explorer_kb_no_squirrel \
        --exclude Squirrel
"""

import argparse
import json
from collections import Counter
from datetime import datetime, timezone

import chromadb
from sentence_transformers import SentenceTransformer

from config import (
    CHROMA_COLLECTION, CHROMA_DIR, CLASS_NAMES, EMBEDDING_MODEL, KB_FILE,
    SEED, TOPIC_KEYS,
)
from utils import set_seed


def load_knowledge_base(path=KB_FILE):
    """Read the JSONL file and run basic sanity checks."""
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ids = [r["record_id"] for r in records]
    assert len(ids) == len(set(ids)), "duplicate record_id in knowledge base"
    unknown = {r["animal_label"] for r in records} - set(CLASS_NAMES)
    assert not unknown, f"KB labels not in the classifier classes: {unknown}"
    return records


def to_metadata(record):
    """Chroma metadata values must be str/int/float/bool, so lists are joined."""
    return {
        "record_id": record["record_id"],
        "animal_label": record["animal_label"],
        "topic": record["topic"],
        "topic_key": TOPIC_KEYS.get(record["topic"], "other"),
        "classification": record.get("classification", ""),
        "scope_note": record.get("scope_note", ""),
        "sources": "; ".join(record.get("sources", [])),
        "source_document": record.get("source_document", ""),
    }


def get_client():
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def build(rebuild: bool = False, name: str = CHROMA_COLLECTION, exclude=()):
    set_seed(SEED)
    client = get_client()
    if rebuild and name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)

    # Cosine distance: 0 = same direction (very similar), 1 = unrelated.
    metadata = {"embedding_model": EMBEDDING_MODEL, "source": KB_FILE.name,
                "excluded_animals": ",".join(exclude) or "none"}
    collection = client.get_or_create_collection(
        name,
        configuration={"hnsw": {"space": "cosine"}},
        metadata=metadata,
        embedding_function=None,  # we pass our own embeddings explicitly
    )

    records = [r for r in load_knowledge_base() if r["animal_label"] not in exclude]
    stored = collection.get(include=["documents"])
    wanted = {r["record_id"]: r["text"] for r in records}
    if dict(zip(stored["ids"], stored["documents"])) == wanted and not rebuild:
        print(f"Collection '{name}' already has {collection.count()} "
              f"documents at {CHROMA_DIR}; nothing to do (use --rebuild to force).")
        return collection

    print(f"Loaded {len(records)} passages from {KB_FILE.name}")
    print("  per animal:", dict(Counter(r["animal_label"] for r in records)))

    model = SentenceTransformer(EMBEDDING_MODEL)
    texts = [r["text"] for r in records]
    # normalize_embeddings=True -> unit vectors, so cosine similarity = dot product
    embeddings = model.encode(texts, normalize_embeddings=True,
                              show_progress_bar=False).tolist()

    stale = [i for i in stored["ids"] if i not in wanted]
    if stale:  # e.g. the collection was built before with a different --exclude
        collection.delete(ids=stale)
    collection.modify(metadata=metadata)
    collection.upsert(
        ids=[r["record_id"] for r in records],
        documents=texts,
        embeddings=embeddings,
        metadatas=[to_metadata(r) for r in records],
    )

    manifest = {
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "collection": name,
        "excluded_animals": list(exclude),
        "num_documents": collection.count(),
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dim": len(embeddings[0]),
        "distance": "cosine",
        "source_file": KB_FILE.name,
    }
    (CHROMA_DIR / f"manifest_{name}.json").write_text(json.dumps(manifest, indent=2))
    print(f"Stored {collection.count()} documents "
          f"(dim={manifest['embedding_dim']}) in {CHROMA_DIR}")
    return collection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--collection", default=CHROMA_COLLECTION)
    parser.add_argument("--exclude", nargs="*", default=[],
                        help="animal labels to leave out (ablation only)")
    a = parser.parse_args()
    build(a.rebuild, a.collection, tuple(a.exclude))
