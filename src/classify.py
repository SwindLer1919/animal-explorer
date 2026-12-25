"""Inference: image in -> predicted animal class + confidence.

Usage:
    python src/classify.py path/to/image.jpg
"""

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageOps

from config import MODELS_DIR
from data import build_transforms
from model import build_model
from utils import get_device


class AnimalClassifier:
    def __init__(self, checkpoint: Path = MODELS_DIR / "best_model.pt", device=None):
        self.device = device or get_device()
        ckpt = torch.load(checkpoint, map_location=self.device, weights_only=False)
        self.config = ckpt["config"]
        self.class_names = self.config["class_names"]
        self.model = build_model(self.config["arch"], len(self.class_names),
                                 pretrained=False)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(self.device).eval()
        self.transform = build_transforms(train=False)

    @torch.no_grad()
    def predict(self, image, top_k: int = 3) -> dict:
        """`image` may be a file path or a PIL image.

        Confidence is the softmax probability of the top class.
        """
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        # Phones store portrait photos sideways plus an EXIF rotation tag; apply it.
        image = ImageOps.exif_transpose(image)
        x = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(x), dim=1)[0].cpu()
        top_p, top_i = probs.topk(top_k)
        return {
            "label": self.class_names[top_i[0]],
            "confidence": float(top_p[0]),
            "top_k": [{"label": self.class_names[i], "confidence": float(p)}
                      for p, i in zip(top_p, top_i)],
        }


_default = None


def classify_image(image, top_k: int = 3) -> dict:
    """Convenience function that lazily loads the classifier once."""
    global _default
    if _default is None:
        _default = AnimalClassifier()
    return _default.predict(image, top_k)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--top-k", type=int, default=3)
    a = p.parse_args()
    res = classify_image(a.image, a.top_k)
    print(f"Prediction: {res['label']} ({res['confidence']:.1%})")
    for r in res["top_k"]:
        print(f"  {r['label']:<10} {r['confidence']:.4f}")
