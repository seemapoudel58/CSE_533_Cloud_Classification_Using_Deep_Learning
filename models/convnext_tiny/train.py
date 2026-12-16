import argparse
from pathlib import Path

import torch
from torch import nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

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

ARCHITECTURE = "convnext_tiny"
WEIGHTS = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
WEIGHTS_PATH = ROOT / "weights" / Path(WEIGHTS.url).name
RUN_DIR = OUTPUT_DIR / "convnext_tiny"
CLASSIFIER_PATH = RUN_DIR / "classifier.pth"
FINE_TUNED_PATH = RUN_DIR / "last_stage.pth"
DEEPER_PATH = RUN_DIR / "last_two_stages.pth"


def build_model(num_classes, imagenet_state=None):
    model = convnext_tiny(weights=None)
    if imagenet_state is not None:
        model.load_state_dict(imagenet_state)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model


def main():
    parser = argparse.ArgumentParser(description="Train an ImageNet-pretrained ConvNeXt-Tiny on CCSN.")
    source_options = parser.add_mutually_exclusive_group()
    source_options.add_argument("--weights", type=Path, default=WEIGHTS_PATH, help="Local TorchVision weights.")
    source_options.add_argument(
        "--fine-tune", nargs="?", const=CLASSIFIER_PATH, type=Path, metavar="CLASSIFIER_CHECKPOINT",
        help="Fine-tune the final feature stage and classifier from a trained classifier checkpoint.",
    )
    parser.add_argument(
        "--unfreeze-previous-stage", action="store_true",
        help="Also fine-tune the preceding feature stage and its output downsampler.",
    )
    add_training_arguments(parser)
    args = parser.parse_args()
    fine_tune = args.fine_tune is not None
    if args.unfreeze_previous_stage and not fine_tune:
        parser.error("--unfreeze-previous-stage requires --fine-tune")
    if args.unfreeze_previous_stage:
        stage, default_output, default_epochs = "last_two_stages", DEEPER_PATH, 10
    elif fine_tune:
        stage, default_output, default_epochs = "last_stage", FINE_TUNED_PATH, 12
    else:
        stage, default_output, default_epochs = "classifier", CLASSIFIER_PATH, 8
    source = args.fine_tune if fine_tune else args.weights
    output = args.output or default_output
    epochs = args.epochs if args.epochs is not None else default_epochs
    device = training_device(parser, args, epochs)
    if not source.is_file():
        parser.error(f"Missing starting weights: {source}")
    if source.resolve() == output.resolve():
        parser.error("--output must differ from the starting weights")

    data = load_training_data(args.batch_size, augment=fine_tune)
    torch.manual_seed(data.seed)
    saved = torch.load(source, map_location="cpu", weights_only=True)
    model = build_model(len(data.class_to_idx), None if fine_tune else saved)
    if fine_tune:
        if saved.get("architecture") != ARCHITECTURE or saved.get("training_stage") != "classifier":
            parser.error("--fine-tune requires a ConvNeXt-Tiny classifier checkpoint")
        if (
            saved["class_to_idx"] != data.class_to_idx
            or saved["seed"] != data.seed
            or validation_paths(saved) != data.validation_images
        ):
            parser.error("The class mapping or data split differs from the classifier checkpoint")
        model.load_state_dict(saved["model_state_dict"])

    model.requires_grad_(False)
    learning_rates = {"classifier": 3e-4 if fine_tune else 1e-3}
    trainable = {"classifier": model.classifier}
    if fine_tune:
        learning_rates["last_feature_stage"] = 4e-5 if args.unfreeze_previous_stage else 2e-5
        trainable["last_feature_stage"] = model.features[-1]
    if args.unfreeze_previous_stage:
        learning_rates["previous_feature_stage"] = 2e-5
        trainable["previous_feature_stage"] = model.features[-3:-1]
    model.to(device)
    groups = []
    for name, layer in trainable.items():
        layer.requires_grad_(True)
        groups.append({"params": layer.parameters(), "lr": learning_rates[name]})
    optimizer = torch.optim.AdamW(groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) if fine_tune else None
    print(f"ConvNeXt-Tiny stage: {stage}", flush=True)
    checkpoint = fit(model, optimizer, data, device, epochs, train_mode=False, scheduler=scheduler)
    checkpoint.update(
        architecture=ARCHITECTURE,
        training_stage=stage,
        imagenet_weights=WEIGHTS.name,
        learning_rates=learning_rates,
        batch_size=args.batch_size,
    )
    save_checkpoint(checkpoint, output)


if __name__ == "__main__":
    main()
