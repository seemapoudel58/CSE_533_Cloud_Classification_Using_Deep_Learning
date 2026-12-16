import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder
from torchvision.datasets.folder import default_loader

from models.common.training import DATA_DIR, ROOT, ccsn_transform, scores_from_confusion, validation_paths


ANNOTATIONS = ROOT / "data" / "annotations"


class FieldPhotos(Dataset):
    def __init__(self, manifest, class_to_idx, *, transform=None):
        with (ANNOTATIONS / "annotations.csv").open(newline="", encoding="utf-8-sig") as source:
            annotated_paths = {row["filename"]: row["annotated_filename"] for row in csv.DictReader(source)}
        self.samples = []
        self.names = []
        self.transform = ccsn_transform() if transform is None else transform
        with manifest.open(newline="", encoding="utf-8-sig") as source:
            for row in csv.DictReader(source):
                name, label = row["filename"], row["label"]
                if label not in class_to_idx:
                    raise ValueError(f"Unknown cloud label: {name} ({label})")
                if row.get("image_path"):
                    path = manifest.parent / row["image_path"]
                else:
                    if name not in annotated_paths:
                        raise ValueError(f"Unknown annotated photo: {name}")
                    path = ANNOTATIONS / "annotated_data" / annotated_paths[name]
                if not path.is_file():
                    raise ValueError(f"Missing annotated photo: {path}")
                self.samples.append((path, class_to_idx[label]))
                self.names.append(name)
        if not self.samples or len(set(self.names)) != len(self.names):
            raise ValueError("The field manifest must contain one row per selected photo.")

    def __getitem__(self, index):
        path, label = self.samples[index]
        return self.transform(default_loader(path)), label

    def __len__(self):
        return len(self.samples)


@torch.inference_mode()
def evaluate(model, dataset, names, classes, *, field=False):
    size = len(classes)
    confusion = torch.zeros((size, size), dtype=torch.long)
    predictions = []
    for images, labels in DataLoader(dataset, batch_size=16):
        predicted = model(images).argmax(dim=1)
        pairs = labels * size + predicted
        confusion += torch.bincount(pairs, minlength=size**2).reshape_as(confusion)
        predictions.extend(
            (name, classes[expected], classes[chosen])
            for name, expected, chosen in zip(names[len(predictions):], labels.tolist(), predicted.tolist())
        )
    scores, per_class_f1 = scores_from_confusion(confusion, supported_only=field)
    support = confusion.sum(dim=1).tolist()
    scores.update(
        images=len(predictions),
        correct=confusion.diag().sum().item(),
        macro_f1_classes=[code for code, count in zip(classes, support) if count or not field],
        support=dict(zip(classes, support)),
        class_f1={
            code: score if count else None
            for code, count, score in zip(classes, support, per_class_f1.tolist())
        },
        confusion=confusion.tolist(),
    )
    return scores, predictions


def load_ccsn_test(*checkpoints):
    test = ImageFolder(DATA_DIR / "images" / "test", transform=ccsn_transform())
    if any(checkpoint["class_to_idx"] != test.class_to_idx for checkpoint in checkpoints):
        raise ValueError("CCSN test folders and checkpoints must use the same class mapping.")
    test_names = [Path(path).relative_to(ROOT).as_posix() for path, _ in test.samples]
    with (DATA_DIR / "splits.csv").open(newline="", encoding="utf-8") as source:
        manifest_rows = list(csv.DictReader(source))
    test_labels = {row["processed_path"]: row["label"] for row in manifest_rows if row["split"] == "test"}
    if test_labels != {path: test.classes[target] for path, target in zip(test_names, test.targets)}:
        raise ValueError("CCSN test images or labels differ from the preprocessing manifest.")
    validation_images = validation_paths(checkpoints[0])
    if any(validation_paths(checkpoint) != validation_images for checkpoint in checkpoints[1:]):
        raise ValueError("The checkpoints used different validation images.")
    if set(test_names).intersection(validation_images):
        raise ValueError("A CCSN test image appears in the saved validation split.")
    return test, test_names


def write_evaluation(output_dir, classes, runs, *, metadata=None):
    metrics = {"classes": classes, "runs": {}}
    if metadata is not None:
        metrics["metadata"] = metadata
    predictions = []
    for dataset_name, model_name, model, dataset, names in runs:
        scores, rows = evaluate(model, dataset, names, classes, field=isinstance(dataset, FieldPhotos))
        metrics["runs"][f"{dataset_name}/{model_name}"] = scores
        predictions.extend((dataset_name, model_name, *row) for row in rows)
        print(
            f"{dataset_name} / {model_name}: {scores['correct']}/{scores['images']} correct"
            f" | Accuracy {scores['accuracy']:.2%} | Macro-F1 {scores['macro_f1']:.4f}",
            flush=True,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination)
        writer.writerow(["dataset", "model", "filename", "expected", "predicted"])
        writer.writerows(predictions)
