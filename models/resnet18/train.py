import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet18

from models.common.training import (
    OUTPUT_DIR,
    ROOT,
    add_training_arguments,
    fit,
    load_training_data,
    save_checkpoint,
    training_device,
    validation_paths,
)

WEIGHTS_PATH = ROOT / "weights" / "resnet18-f37072fd.pth"
BASELINE_PATH = OUTPUT_DIR / "resnet18" / "resnet18_baseline.pth"
FINE_TUNED_PATH = OUTPUT_DIR / "resnet18" / "resnet18_finetuned.pth"
DEEPER_FINE_TUNED_PATH = OUTPUT_DIR / "resnet18" / "resnet18_deeper_finetuned.pth"
FULL_FINE_TUNE_DIR = OUTPUT_DIR / "resnet18" / "full_fine_tuning"
LEARNING_RATES = {
    "baseline": {"fc": 1e-3},
    "fine_tune": {"fc": 1e-4, "layer4": 1e-5},
    "deeper_fine_tune": {"fc": 3e-4, "layer4": 1e-4, "layer3": 3e-5},
    "full_fine_tune": {
        "fc": 4e-4,
        "layer4": 1.5e-4,
        "layer3": 7e-5,
        "layer2": 4e-5,
        "layer1": 2e-5,
        "conv1": 1e-5,
        "bn1": 1e-5,
    },
}


def main():
    baseline_input = BASELINE_PATH
    legacy_baseline = OUTPUT_DIR / BASELINE_PATH.name
    if not baseline_input.is_file() and legacy_baseline.is_file():
        baseline_input = legacy_baseline

    parser = argparse.ArgumentParser(description="Train or fine-tune a ResNet-18 classifier on CCSN.")
    starting_weights = parser.add_mutually_exclusive_group()
    starting_weights.add_argument("--weights", type=Path, default=WEIGHTS_PATH, help="Local ImageNet weights file.")
    starting_weights.add_argument(
        "--fine-tune",
        nargs="?",
        type=Path,
        const=baseline_input,
        metavar="BASELINE_CHECKPOINT",
        help="Train layer4 and the classifier from the saved Stage 1 checkpoint.",
    )
    starting_weights.add_argument(
        "--deeper-fine-tune",
        nargs="?",
        type=Path,
        const=FINE_TUNED_PATH,
        metavar="FINE_TUNED_CHECKPOINT",
        help="Train layer3, layer4, and the classifier from the saved Stage 2 checkpoint.",
    )
    starting_weights.add_argument(
        "--full-fine-tune",
        nargs="?",
        type=Path,
        const=DEEPER_FINE_TUNED_PATH,
        metavar="DEEPER_CHECKPOINT",
        help="Train the entire network from the saved deeper checkpoint.",
    )
    parser.add_argument(
        "--adapt-batchnorm", action="store_true", help="Update BatchNorm running statistics during full fine-tuning."
    )
    parser.add_argument("--lr-scale", type=float, default=1.0, help="Learning-rate multiplier for full fine-tuning.")
    add_training_arguments(parser)
    args = parser.parse_args()
    if args.full_fine_tune is not None:
        stage, starting_stage = "full_fine_tune", "deeper_fine_tune"
        source, default_epochs = args.full_fine_tune, 20
        default_output = FULL_FINE_TUNE_DIR / "resnet18_full_finetuned.pth"
    elif args.deeper_fine_tune is not None:
        stage, starting_stage = "deeper_fine_tune", "fine_tune"
        source, default_output, default_epochs = args.deeper_fine_tune, DEEPER_FINE_TUNED_PATH, 25
    elif args.fine_tune is not None:
        stage, starting_stage = "fine_tune", "baseline"
        source, default_output, default_epochs = args.fine_tune, FINE_TUNED_PATH, 10
    else:
        stage, starting_stage = "baseline", None
        source, default_output, default_epochs = args.weights, BASELINE_PATH, 5
    epochs = args.epochs if args.epochs is not None else default_epochs
    output = args.output or default_output
    full_tuning = stage == "full_fine_tune"
    if not full_tuning and (args.adapt_batchnorm or args.lr_scale != 1):
        parser.error("--adapt-batchnorm and --lr-scale are only supported with --full-fine-tune")
    if not math.isfinite(args.lr_scale) or args.lr_scale <= 0:
        parser.error("--lr-scale must be finite and positive")
    device = training_device(parser, args, epochs)
    if not source.is_file():
        parser.error(f"Starting weights or checkpoint not found: {source}")
    if source.resolve() == output.resolve():
        parser.error("--output must differ from the starting weights or checkpoint")
    use_schedule = stage in {"deeper_fine_tune", "full_fine_tune"}
    data = load_training_data(args.batch_size, augment=use_schedule)
    torch.manual_seed(data.seed)

    model = resnet18(weights=None)
    saved = torch.load(source, map_location="cpu", weights_only=True)
    if starting_stage is None:
        model.load_state_dict(saved)
    model.fc = nn.Linear(model.fc.in_features, len(data.class_to_idx))
    if starting_stage is not None:
        if saved.get("architecture") != "resnet18" or saved.get("training_stage", "baseline") != starting_stage:
            parser.error(f"{stage} requires a ResNet-18 {starting_stage} checkpoint")
        if (
            saved.get("class_to_idx") != data.class_to_idx
            or saved.get("seed") != data.seed
            or validation_paths(saved) != data.validation_images
        ):
            parser.error("The class mapping or data split differs from the starting checkpoint")
        model.load_state_dict(saved["model_state_dict"])
    model.requires_grad_(False)
    parameter_groups = []
    learning_rates = {name: rate * args.lr_scale for name, rate in LEARNING_RATES[stage].items()}
    for name, learning_rate in learning_rates.items():
        layer = getattr(model, name)
        layer.requires_grad_(True)
        parameter_groups.append({"params": layer.parameters(), "lr": learning_rate})
    model.to(device)
    optimizer = torch.optim.AdamW(parameter_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) if use_schedule else None
    print(f"ResNet-18 stage: {stage}", flush=True)
    # Run BatchNorm in evaluation mode unless its running statistics should adapt.
    checkpoint = fit(model, optimizer, data, device, epochs, train_mode=args.adapt_batchnorm, scheduler=scheduler)
    checkpoint.update(
        architecture="resnet18",
        training_stage=stage,
        learning_rates=learning_rates,
        adapt_batchnorm=args.adapt_batchnorm,
        batch_size=args.batch_size,
    )
    save_checkpoint(checkpoint, output)


if __name__ == "__main__":
    main()
