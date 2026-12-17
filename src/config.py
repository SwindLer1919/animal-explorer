"""Central configuration for the Animal Explorer project.

Every script imports its constants from here so that the seed, the paths and
the class list are defined in exactly one place.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42  # The homework requires seed 42 for every random generator.

# ---------------------------------------------------------------------------
# Paths (all relative to the project root, so the repo can be moved freely)
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
HF_CACHE_DIR = DATA_DIR / "hf_cache"          # Hugging Face download cache
SPLITS_DIR = DATA_DIR / "splits"              # saved split information
KB_DIR = ROOT_DIR / "knowledge_base"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
CHROMA_DIR = ROOT_DIR / "chroma_db"

SPLIT_FILE = SPLITS_DIR / "split_indices.json"
SPLIT_CSV = SPLITS_DIR / "split_assignments.csv"

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
DATASET_NAME = "Rapidata/Animals-10"
# Order matches the ClassLabel feature of the dataset (label id -> name).
CLASS_NAMES = [
    "Butterfly", "Cat", "Chicken", "Cow", "Dog",
    "Elephant", "Horse", "Sheep", "Spider", "Squirrel",
]
NUM_CLASSES = len(CLASS_NAMES)

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ---------------------------------------------------------------------------
# Image preprocessing (ImageNet statistics, because the backbone was
# pretrained on ImageNet)
# ---------------------------------------------------------------------------
IMAGE_SIZE = 224
RESIZE_SIZE = 256
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# ---------------------------------------------------------------------------
# Knowledge base / vector database (Task 3)
# ---------------------------------------------------------------------------
KB_FILE = KB_DIR / "animal_explorer_knowledge_base.jsonl"
CHROMA_COLLECTION = "animal_explorer_kb"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# The KB uses two spellings for the behaviour topic; this maps every raw topic
# to one short key so that the agent can ask for "diet", "habitat", ...
TOPIC_KEYS = {
    "Identification": "identification",
    "Habitat and distribution": "habitat",
    "Diet and feeding": "diet",
    "Behavior and adaptations": "behavior",
    "Behavior and communication": "behavior",
    "Life cycle and reproduction": "life_cycle",
    "Ecological role and interesting facts": "ecology",
}

# ---------------------------------------------------------------------------
# Agent (Task 4-8)
# ---------------------------------------------------------------------------
# Default confidence threshold; overwritten by results/confidence_threshold.json
# when select_threshold.py has been run on the validation split.
DEFAULT_CONFIDENCE_THRESHOLD = 0.80
RETRIEVAL_TOP_K = 6                 # best setting from evaluate_retrieval.py
EVIDENCE_MIN_SIMILARITY = 0.40      # a passage counts as relevant above this
EVIDENCE_BEST_SIMILARITY = 0.50     # best passage must reach this (in-domain >= 0.58, OOD <= 0.41)
EVIDENCE_MIN_DOCS = 3               # at least this many relevant passages
MAX_RETRIEVAL_ATTEMPTS = 2          # 1 normal attempt + 1 fallback -> bounded loop
SAMPLE_REPORTS_DIR = RESULTS_DIR / "sample_reports"

# Bonus: LangGraph checkpoints (SQLite) for human-in-the-loop runs
CHECKPOINT_DB = ROOT_DIR / "checkpoints" / "agent_checkpoints.sqlite"
