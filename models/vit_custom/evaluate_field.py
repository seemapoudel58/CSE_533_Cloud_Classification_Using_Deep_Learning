"""Evaluate a saved Vision Transformer on annotated field photos."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from torch import nn
from torch.utils.data import DataLoader

from .data import PROCESSED_DIR, PROJECT_ROOT
from .model import VisionTransformer
from .train import run_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path,
        default=PROJECT_ROOT / "checkpoints" / "vit" / "vit_baseline_100ep_best.pt",
    )
    args = parser.parse_args()

    register_heif_opener()
    metadata = json.loads((PROCESSED_DIR / "preprocessing_meta.json").read_text())
    label_to_index = metadata["label_to_index"]
    annotations_path = PROJECT_ROOT / "data" / "annotations" / "annotations.csv"
    with annotations_path.open(newline="", encoding="utf-8") as annotations:
        rows = list(csv.DictReader(annotations))
    if not rows:
        parser.error(f"No labeled photos in {annotations_path}")

    samples = []
    for row in rows:
        path = PROJECT_ROOT / "data" / "raw" / "field_images" / row["filename"]
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image = image.resize((128, 128), Image.Resampling.BILINEAR)
            pixels = np.array(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(pixels).permute(2, 0, 1).contiguous()
        samples.append((tensor, label_to_index[row["classification"]]))

    device = torch.device("cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = VisionTransformer(**checkpoint.get("model_kwargs", {"num_classes": len(label_to_index)}))
    model.load_state_dict(checkpoint["model_state_dict"])
    loader = DataLoader(samples, batch_size=32)
    loss, accuracy, macro_f1 = run_epoch(
        model, loader, nn.CrossEntropyLoss(), device, len(label_to_index)
    )

    print(f"Checkpoint: {args.checkpoint} (epoch {checkpoint['epoch']})")
    print(f"Labels: {annotations_path}")
    print(f"Field photos: {len(samples)}")
    print(f"Correct predictions: {round(accuracy * len(samples))}/{len(samples)}")
    print(f"Accuracy: {accuracy:.1%}")
    print(f"Loss: {loss:.4f}")
    print(f"Macro-F1 across all {len(label_to_index)} model classes: {macro_f1:.4f}")


if __name__ == "__main__":
    main()
