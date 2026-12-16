import argparse
from pathlib import Path

import torch

from models.convnext_tiny.train import ARCHITECTURE, CLASSIFIER_PATH, FINE_TUNED_PATH, build_model
from models.common.evaluation import FieldPhotos, load_ccsn_test, write_evaluation
from models.resnet18.evaluate import load_resnet
from models.common.training import RESULTS_DIR, ccsn_transform


def best_validation(checkpoint):
    return checkpoint["history"][checkpoint["best_epoch"] - 1]


def main():
    parser = argparse.ArgumentParser(description="Select ConvNeXt-Tiny on validation and evaluate it on CCSN.")
    parser.add_argument("--classifier", type=Path, default=CLASSIFIER_PATH)
    parser.add_argument("--fine-tuned", type=Path, default=FINE_TUNED_PATH)
    parser.add_argument("--deeper", type=Path, help="Optional ConvNeXt-Tiny two-stage fine-tuning checkpoint.")
    parser.add_argument("--resnet", type=Path, help="Optional ResNet-18 checkpoint for comparison.")
    parser.add_argument("--field-manifest", type=Path, help="Optional CSV of team photos and reference labels.")
    parser.add_argument("--full-frame", action="store_true", help="Also score team photos with resize and padding.")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "convnext_tiny")
    args = parser.parse_args()
    if args.full_frame and args.field_manifest is None:
        parser.error("--full-frame requires --field-manifest")

    candidates = {}
    candidate_paths = {"classifier": args.classifier, "last_stage": args.fine_tuned}
    if args.deeper is not None:
        candidate_paths["last_two_stages"] = args.deeper
    for stage, path in candidate_paths.items():
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("architecture") != ARCHITECTURE or checkpoint.get("training_stage") != stage:
            parser.error(f"Expected a ConvNeXt-Tiny {stage} checkpoint: {path}")
        candidates[stage] = checkpoint
    validation = {stage: best_validation(checkpoint) for stage, checkpoint in candidates.items()}
    selected_stage = max(validation, key=lambda stage: validation[stage]["macro_f1"])
    selected = candidates[selected_stage]
    other = torch.load(args.resnet, map_location="cpu", weights_only=True) if args.resnet is not None else None
    checkpoints = list(candidates.values())
    if other is not None:
        checkpoints.append(other)
    try:
        test, test_names = load_ccsn_test(*checkpoints)
    except ValueError as error:
        parser.error(str(error))

    model = build_model(len(test.classes))
    model.load_state_dict(selected["model_state_dict"])
    models = [("convnext_tiny", model.eval())]
    if other is not None:
        models.append(("resnet18", load_resnet(args.resnet, other)))
    datasets = [("ccsn_test", test, test_names)]
    if args.field_manifest is not None:
        field = FieldPhotos(args.field_manifest, test.class_to_idx)
        datasets.append(("field", field, field.names))
        if args.full_frame:
            full_frame = FieldPhotos(args.field_manifest, test.class_to_idx, transform=ccsn_transform(full_frame=True))
            datasets.append(("field_full_frame", full_frame, full_frame.names))

    print(f"Selected ConvNeXt-Tiny {selected_stage} by validation macro-F1", flush=True)
    runs = [
        (dataset_name, model_name, model, dataset, names)
        for dataset_name, dataset, names in datasets
        for model_name, model in models
    ]
    metadata = {
        "selection_metric": "validation macro-F1",
        "selected_convnext_stage": selected_stage,
        "convnext_validation": validation,
        "resnet_validation": best_validation(other) if other is not None else None,
    }
    write_evaluation(args.output_dir, test.classes, runs, metadata=metadata)


if __name__ == "__main__":
    main()
