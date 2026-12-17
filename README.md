# Animal Explorer – Vision Classification, RAG and LangGraph Agents

CSE 3123 homework. (README will be completed as the tasks progress.)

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
- `src/classify.py` – `classify_image(image)` → `{label, confidence, top_k}`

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

## Acknowledgements
- Dataset: Rapidata/Animals-10 (https://huggingface.co/datasets/Rapidata/Animals-10), GPL-2.0
- Knowledge base: Animal Explorer Knowledge Base v1.0 (provided with the course)
- Embedding model: sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0)
- Pretrained model: torchvision ResNet18, ImageNet-1K weights (He et al., 2016)
