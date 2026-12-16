import json
import random
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
VALIDATION_FRACTION = 0.20


@dataclass(frozen=True)
class TrainingData:
    train: DataLoader
    validation: DataLoader
    class_to_idx: dict[str, int]
    validation_images: list[str]
    seed: int


def stratified_split(targets, num_classes, seed):
    by_class = [[] for _ in range(num_classes)]
    for index, target in enumerate(targets):
        by_class[target].append(index)

    rng = random.Random(seed)
    train_indices, validation_indices = [], []
    for indices in by_class:
        if len(indices) < 2:
            raise ValueError("Each class needs at least two images for the train/validation split.")
        rng.shuffle(indices)
        count = min(len(indices) - 1, max(1, round(VALIDATION_FRACTION * len(indices))))
        validation_indices.extend(indices[:count])
        train_indices.extend(indices[count:])
    return sorted(train_indices), sorted(validation_indices)


def ccsn_transform(*, augment=False, full_frame=False):
    if augment:
        geometry = [
            transforms.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(),
        ]
    elif full_frame:
        geometry = [
            transforms.Lambda(lambda image: ImageOps.pad(
                image, (224, 224), method=Image.Resampling.BILINEAR, color=(124, 116, 104)
            )),
        ]
    else:
        geometry = [
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(224),
        ]
    return transforms.Compose([
        *geometry,
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def validation_paths(checkpoint):
    """Map validation paths from older checkpoints to the current layout."""
    return [
        path.replace("processed_data/", "data/processed/", 1)
        if path.startswith("processed_data/") else path
        for path in checkpoint["validation_images"]
    ]


def load_training_data(batch_size, *, augment=False):
    metadata = json.loads((DATA_DIR / "preprocessing_meta.json").read_text(encoding="utf-8"))
    seed = metadata["seed"]
    dataset = ImageFolder(DATA_DIR / "images" / "train", transform=ccsn_transform())
    if dataset.class_to_idx != metadata["label_to_index"]:
        raise ValueError("The training class folders do not match preprocessing_meta.json.")

    train_indices, validation_indices = stratified_split(dataset.targets, len(dataset.classes), seed)
    train_dataset = dataset
    if augment:
        train_dataset = copy(dataset)
        train_dataset.transform = ccsn_transform(augment=True)
    return TrainingData(
        train=DataLoader(
            Subset(train_dataset, train_indices),
            batch_size=batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        ),
        validation=DataLoader(Subset(dataset, validation_indices), batch_size=batch_size),
        class_to_idx=dataset.class_to_idx,
        validation_images=[
            Path(dataset.samples[index][0]).relative_to(ROOT).as_posix() for index in validation_indices
        ],
        seed=seed,
    )


def add_training_arguments(parser):
    parser.add_argument("--output", type=Path, help="Best validation checkpoint.")
    parser.add_argument("--epochs", type=int, help="Override the number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"))


def training_device(parser, args, epochs):
    if epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    devices = {"mps": torch.backends.mps.is_available(), "cuda": torch.cuda.is_available(), "cpu": True}
    device = args.device or next(name for name, available in devices.items() if available)
    if not devices[device]:
        parser.error(f"{device} is unavailable in this PyTorch environment. Use --device cpu.")
    return torch.device(device)


@torch.inference_mode()
def validate(model, loader, device, num_classes):
    model.eval()
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.long)
    for images, labels in loader:
        predicted = model(images.to(device)).argmax(dim=1).cpu()
        pairs = labels * num_classes + predicted
        confusion += torch.bincount(pairs, minlength=num_classes**2).reshape_as(confusion)
    scores, _ = scores_from_confusion(confusion)
    return scores


def scores_from_confusion(confusion, *, supported_only=False):
    correct = confusion.diag()
    support = confusion.sum(dim=1)
    totals = confusion.sum(dim=0) + support
    per_class_f1 = 2 * correct / totals.clamp_min(1)
    averaged_f1 = per_class_f1[support > 0] if supported_only else per_class_f1
    macro_f1 = averaged_f1.mean().item()
    accuracy = (correct.sum() / confusion.sum()).item()
    return {"macro_f1": macro_f1, "accuracy": accuracy}, per_class_f1


def fit(model, optimizer, data, device, epochs, *, train_mode=True, scheduler=None):
    loss_fn = nn.CrossEntropyLoss()
    history = []
    best_f1 = -1.0
    print(
        f"Device: {device} | Train: {len(data.train.dataset)} | Validation: {len(data.validation.dataset)}",
        flush=True,
    )
    for epoch in range(1, epochs + 1):
        model.train(train_mode)
        for images, labels in data.train:
            optimizer.zero_grad()
            loss = loss_fn(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
        if scheduler is not None:
            scheduler.step()

        metrics = validate(model, data.validation, device, len(data.class_to_idx))
        history.append({"epoch": epoch, **metrics})
        print(
            f"Epoch {epoch}/{epochs} | Validation macro-F1: {metrics['macro_f1']:.4f}"
            f" | Validation accuracy: {metrics['accuracy']:.4f}",
            flush=True,
        )
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_epoch = epoch
            best_state = {name: value.detach().to("cpu", copy=True) for name, value in model.state_dict().items()}

    return {
        "model_state_dict": best_state,
        "class_to_idx": data.class_to_idx,
        "seed": data.seed,
        "validation_images": data.validation_images,
        "best_epoch": best_epoch,
        "history": history,
    }


def save_checkpoint(checkpoint, output):
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged_checkpoint = Path(temporary) / "checkpoint.pth"
        torch.save(checkpoint, staged_checkpoint)
        staged_checkpoint.replace(output)
    best_epoch = checkpoint["best_epoch"]
    best_f1 = checkpoint["history"][best_epoch - 1]["macro_f1"]
    print(f"Best validation macro-F1: {best_f1:.4f} (epoch {best_epoch})")
    print(f"Saved {output}")
