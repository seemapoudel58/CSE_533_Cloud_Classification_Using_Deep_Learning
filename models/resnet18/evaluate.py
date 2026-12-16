import argparse
from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet18

from models.common.evaluation import FieldPhotos, load_ccsn_test, write_evaluation
from models.resnet18.train import BASELINE_PATH, FINE_TUNED_PATH
from models.common.training import RESULTS_DIR


def load_resnet(path, checkpoint):
    if checkpoint.get("architecture") != "resnet18":
        raise ValueError(f"Expected a ResNet-18 checkpoint: {path}")
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(checkpoint["class_to_idx"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description="Evaluate saved ResNet-18 checkpoints.")
    parser.add_argument("--baseline", type=Path, default=BASELINE_PATH)
    parser.add_argument("--fine-tuned", type=Path, default=FINE_TUNED_PATH)
    parser.add_argument(
        "--field-manifest",
        type=Path,
        help="Optional CSV with filename, label, and optional image_path relative to the CSV.",
    )
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    baseline = torch.load(args.baseline, map_location="cpu", weights_only=True)
    tuned = torch.load(args.fine_tuned, map_location="cpu", weights_only=True)
    if baseline.get("training_stage", "baseline") != "baseline" or tuned.get("training_stage") not in {
        "fine_tune", "deeper_fine_tune", "full_fine_tune"
    }:
        parser.error("Pass the Stage 1 checkpoint as --baseline and a fine-tuned checkpoint as --fine-tuned.")
    try:
        test, test_names = load_ccsn_test(baseline, tuned)
    except ValueError as error:
        parser.error(str(error))

    baseline_model = load_resnet(args.baseline, baseline)
    tuned_model = load_resnet(args.fine_tuned, tuned)
    runs = [
        ("ccsn_test", "baseline", baseline_model, test, test_names),
        ("ccsn_test", "fine_tuned", tuned_model, test, test_names),
    ]
    if args.field_manifest is not None:
        field = FieldPhotos(args.field_manifest, test.class_to_idx)
        runs.append(("field", "fine_tuned", tuned_model, field, field.names))

    write_evaluation(args.output_dir, test.classes, runs)


if __name__ == "__main__":
    main()
