"""Load the prepared CCSN cloud images for the Vision Transformer."""

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def load_splits(seed=42, validation_fraction=0.15):
    """Carve validation images out of the existing training split by class."""
    train_by_label = defaultdict(list)
    splits = {"train": [], "validation": [], "test": []}
    with (PROCESSED_DIR / "splits.csv").open(newline="", encoding="utf-8") as manifest:
        for row in csv.DictReader(manifest):
            if row["split"] == "test":
                splits["test"].append(row)
            else:
                train_by_label[int(row["label_index"])].append(row)

    rng = random.Random(seed)
    for label in sorted(train_by_label):
        rows = train_by_label[label]
        rng.shuffle(rows)
        validation_count = round(len(rows) * validation_fraction)
        splits["validation"].extend(rows[:validation_count])
        splits["train"].extend(rows[validation_count:])
    return splits


class CloudDataset(Dataset):
    def __init__(self, rows, image_size=128, horizontal_flip=False):
        self.rows = rows
        self.image_size = image_size
        self.horizontal_flip = horizontal_flip

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = PROJECT_ROOT / row["processed_path"]
        with Image.open(path) as image:
            image = image.convert("RGB").resize(
                (self.image_size, self.image_size), Image.Resampling.BILINEAR
            )
            if self.horizontal_flip and torch.rand(()).item() < 0.5:
                image = ImageOps.mirror(image)
            pixels = np.array(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(pixels).permute(2, 0, 1).contiguous()
        return tensor, int(row["label_index"])


def main():
    metadata = json.loads(
        (PROCESSED_DIR / "preprocessing_meta.json").read_text(encoding="utf-8")
    )
    labels = {index: label for label, index in metadata["label_to_index"].items()}
    splits = load_splits()
    for name, rows in splits.items():
        print(f"{name}: {len(rows)} images")

    loader = DataLoader(
        CloudDataset(splits["train"]),
        batch_size=32,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
    )
    images, targets = next(iter(loader))
    print(f"Images: {tuple(images.shape)}, {images.dtype}")
    print(f"Targets: {tuple(targets.shape)}, {targets.dtype}")
    print("First five labels:", [labels[index] for index in targets[:5].tolist()])


if __name__ == "__main__":
    main()
