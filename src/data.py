"""Dataset wrapper, transforms and DataLoaders built on the saved split.

Data augmentation is applied ONLY to the training subset; validation and
test images get a deterministic resize + center crop.
"""

import json

from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from config import (
    DATASET_NAME, HF_CACHE_DIR, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD,
    RESIZE_SIZE, SPLIT_FILE,
)
from utils import make_generator, seed_worker


def build_transforms(train: bool):
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            normalize,
        ])
    return transforms.Compose([
        transforms.Resize(RESIZE_SIZE),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        normalize,
    ])


def load_split():
    if not SPLIT_FILE.exists():
        raise FileNotFoundError(
            f"{SPLIT_FILE} not found. Run `python src/prepare_data.py` first."
        )
    return json.loads(SPLIT_FILE.read_text())


def load_hf_dataset():
    from datasets import load_dataset
    return load_dataset(DATASET_NAME, split="train", cache_dir=str(HF_CACHE_DIR))


class AnimalsSubset(Dataset):
    """A view of the Hugging Face dataset restricted to one split's indices."""

    def __init__(self, hf_dataset, indices, transform=None):
        self.ds = hf_dataset
        self.indices = list(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        item = self.ds[idx]
        image = item["image"].convert("RGB")  # some images are RGBA / greyscale
        if self.transform is not None:
            image = self.transform(image)
        return image, item["label"], idx


def get_datasets(hf_dataset=None):
    split = load_split()
    ds = hf_dataset if hf_dataset is not None else load_hf_dataset()
    return {
        "train": AnimalsSubset(ds, split["indices"]["train"], build_transforms(True)),
        "val": AnimalsSubset(ds, split["indices"]["val"], build_transforms(False)),
        "test": AnimalsSubset(ds, split["indices"]["test"], build_transforms(False)),
    }


def get_dataloaders(batch_size=64, num_workers=2, hf_dataset=None):
    datasets = get_datasets(hf_dataset)
    common = dict(batch_size=batch_size, num_workers=num_workers,
                  worker_init_fn=seed_worker, pin_memory=True)
    return {
        "train": DataLoader(datasets["train"], shuffle=True,
                            generator=make_generator(), **common),
        "val": DataLoader(datasets["val"], shuffle=False, **common),
        "test": DataLoader(datasets["test"], shuffle=False, **common),
    }
