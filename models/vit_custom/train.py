"""Train the cloud Vision Transformer and select a checkpoint on validation."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import PROJECT_ROOT, CloudDataset, load_splits
from .model import VisionTransformer


def run_epoch(model, loader, loss_fn, device, num_classes, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = torch.zeros((), device=device)
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)

    with torch.set_grad_enabled(training):
        for images, targets in loader:
            images = images.to(device)
            device_targets = targets.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, device_targets)
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.detach() * targets.size(0)
            predictions = logits.detach().argmax(dim=1).cpu()
            indices = targets * num_classes + predictions
            confusion += torch.bincount(indices, minlength=num_classes**2).reshape(
                num_classes, num_classes
            )

    correct = confusion.diag()
    support = confusion.sum(dim=1) + confusion.sum(dim=0)
    macro_f1 = (2 * correct / support.clamp_min(1)).mean().item()
    accuracy = correct.sum().item() / len(loader.dataset)
    return loss_sum.item() / len(loader.dataset), accuracy, macro_f1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "checkpoints/vit/vit_best.pt")
    parser.add_argument("--horizontal-flip", action="store_true")
    parser.add_argument("--conv-stem", action="store_true")
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument(
        "--test-final", action="store_true", help="Evaluate the final model on the test split."
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    if args.patience is not None and args.patience < 1:
        parser.error("patience must be positive")

    seed = 42
    torch.manual_seed(seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    splits = load_splits(seed)
    train_loader = DataLoader(
        CloudDataset(splits["train"], horizontal_flip=args.horizontal_flip),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    validation_loader = DataLoader(
        CloudDataset(splits["validation"]), batch_size=args.batch_size
    )

    num_classes = 11
    model_kwargs = {"num_classes": num_classes, "conv_stem": args.conv_stem}
    model = VisionTransformer(**model_kwargs).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    best_f1 = -1.0
    best_epoch = 0
    print(f"Training on {device} with {len(train_loader.dataset)} images", flush=True)
    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy, _ = run_epoch(
            model, train_loader, loss_fn, device, num_classes, optimizer
        )
        val_loss, val_accuracy, val_f1 = run_epoch(
            model, validation_loader, loss_fn, device, num_classes
        )
        print(
            f"Epoch {epoch}/{args.epochs} | train loss {train_loss:.4f} | "
            f"train accuracy {train_accuracy:.1%} | val loss {val_loss:.4f} | "
            f"val accuracy {val_accuracy:.1%} | val macro-F1 {val_f1:.4f}",
            flush=True,
        )
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "epoch": epoch,
                    "model_kwargs": model_kwargs,
                    "model_state_dict": model.state_dict(),
                    "val_macro_f1": val_f1,
                },
                args.checkpoint,
            )
        if args.patience is not None and epoch - best_epoch >= args.patience:
            print(f"Early stopping after {args.patience} epochs without improvement.")
            break
    print(f"Best checkpoint: {args.checkpoint} (epoch {best_epoch}, validation macro-F1 {best_f1:.4f})")
    if args.test_final:
        test_loader = DataLoader(
            CloudDataset(splits["test"]), batch_size=args.batch_size
        )
        test_loss, test_accuracy, test_f1 = run_epoch(
            model, test_loader, loss_fn, device, num_classes
        )
        print(
            f"Final model (epoch {epoch}) | test loss {test_loss:.4f} | "
            f"test accuracy {test_accuracy:.1%} | test macro-F1 {test_f1:.4f} "
            f"| test images {len(test_loader.dataset)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
