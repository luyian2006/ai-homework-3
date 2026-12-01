"""Train the baseline CNN with stronger CIFAR-10 data augmentation.

The CNN architecture is intentionally identical to train.py so the experiment
isolates the effect of augmentation and training-time regularization.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


CLASS_NAMES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(r"D:\dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/augmented_cnn"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=3e-4)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augmentation", choices=("light", "strong"), default="light")
    parser.add_argument("--mix-prob", type=float, default=0.25)
    parser.add_argument("--mixup-alpha", type=float, default=0.2)
    parser.add_argument("--cutmix-alpha", type=float, default=1.0)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=0,
                         help="Early-stop patience; 0 disables early stopping")
    parser.add_argument("--min-epochs", type=int, default=15)
    parser.add_argument("--resume", action="store_true",
                         help="Resume from output-dir/last_checkpoint.pt")
    parser.add_argument(
        "--extend-to", type=int, default=None,
        help="Continue from last_checkpoint.pt to this total epoch using a fresh fine-tuning schedule",
    )
    parser.add_argument(
        "--fine-tune-learning-rate", type=float, default=3e-5,
        help="Initial learning rate for --extend-to (default: 3e-5)",
    )
    parser.add_argument("--no-tta", action="store_true", help="Disable horizontal-flip TTA")
    parser.add_argument("--download", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class BasicCNN(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            self._block(3, 32), nn.MaxPool2d(2),
            self._block(32, 64), nn.MaxPool2d(2),
            self._block(64, 128), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    @staticmethod
    def _block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_transforms(preset: str) -> tuple[transforms.Compose, transforms.Compose]:
    normalize = transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)
    if preset == "light":
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
    else:
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15)
            ], p=0.5),
            transforms.RandomRotation(8),
            transforms.RandAugment(num_ops=2, magnitude=5),
            transforms.ToTensor(),
            normalize,
            transforms.RandomErasing(p=0.20, scale=(0.02, 0.12), ratio=(0.5, 2.0)),
        ])
    eval_transform = transforms.Compose([transforms.ToTensor(), normalize])
    return train_transform, eval_transform


def make_dataloaders(args: argparse.Namespace):
    train_transform, eval_transform = build_transforms(args.augmentation)
    train_full = datasets.CIFAR10(
        root=args.data_dir, train=True, download=args.download, transform=train_transform
    )
    val_full = datasets.CIFAR10(
        root=args.data_dir, train=True, download=False, transform=eval_transform
    )
    test_set = datasets.CIFAR10(
        root=args.data_dir, train=False, download=False, transform=eval_transform
    )
    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(train_full), generator=generator).tolist()
    val_size = int(len(indices) * args.val_ratio)
    val_indices, train_indices = indices[:val_size], indices[val_size:]
    kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(Subset(train_full, train_indices), shuffle=True, **kwargs)
    val_loader = DataLoader(Subset(val_full, val_indices), shuffle=False, **kwargs)
    test_loader = DataLoader(test_set, shuffle=False, **kwargs)
    print(f"Dataset split: train={len(train_indices)}, val={len(val_indices)}, test={len(test_set)}")
    return train_loader, val_loader, test_loader, train_transform


def smooth_one_hot(labels: torch.Tensor, smoothing: float, classes: int = 10) -> torch.Tensor:
    off_value = smoothing / classes
    on_value = 1.0 - smoothing + off_value
    targets = torch.full(
        (labels.size(0), classes), off_value, device=labels.device, dtype=torch.float32
    )
    return targets.scatter_(1, labels.unsqueeze(1), on_value)


def rand_bbox(width: int, height: int, lam: float) -> tuple[int, int, int, int]:
    cut_ratio = math.sqrt(1.0 - lam)
    cut_w, cut_h = int(width * cut_ratio), int(height * cut_ratio)
    center_x = random.randrange(width)
    center_y = random.randrange(height)
    x1, x2 = max(center_x - cut_w // 2, 0), min(center_x + cut_w // 2, width)
    y1, y2 = max(center_y - cut_h // 2, 0), min(center_y + cut_h // 2, height)
    return x1, y1, x2, y2


def mix_batch(
    images: torch.Tensor,
    targets: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    if random.random() >= args.mix_prob:
        return images, targets, "none"
    permutation = torch.randperm(images.size(0), device=images.device)
    if random.random() < 0.5:
        lam = float(np.random.beta(args.mixup_alpha, args.mixup_alpha))
        images = lam * images + (1.0 - lam) * images[permutation]
        targets = lam * targets + (1.0 - lam) * targets[permutation]
        return images, targets, "mixup"

    lam = float(np.random.beta(args.cutmix_alpha, args.cutmix_alpha))
    x1, y1, x2, y2 = rand_bbox(images.size(3), images.size(2), lam)
    mixed = images.clone()
    mixed[:, :, y1:y2, x1:x2] = images[permutation, :, y1:y2, x1:x2]
    actual_lam = 1.0 - ((x2 - x1) * (y2 - y1) / (images.size(2) * images.size(3)))
    targets = actual_lam * targets + (1.0 - actual_lam) * targets[permutation]
    return mixed, targets, "cutmix"


def soft_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return -(targets * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()


def train_epoch(model, loader, optimizer, device, args):
    model.train()
    loss_sum = 0.0
    correct_weighted = 0.0
    sample_count = 0
    mix_counts = {"none": 0, "mixup": 0, "cutmix": 0}
    started_at = time.perf_counter()
    for batch_index, (images, labels) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        targets = smooth_one_hot(labels, args.label_smoothing)
        images, targets, method = mix_batch(images, targets, args)
        mix_counts[method] += 1
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = soft_cross_entropy(logits, targets)
        loss.backward()
        optimizer.step()
        batch_size = labels.size(0)
        loss_sum += loss.item() * batch_size
        # Soft accuracy is meaningful for mixed samples and comparable across epochs.
        predictions = logits.argmax(dim=1)
        correct_weighted += targets[torch.arange(batch_size, device=device), predictions].sum().item()
        sample_count += batch_size
        if batch_index % 50 == 0 or batch_index == len(loader):
            elapsed = time.perf_counter() - started_at
            print(
                f"  batch {batch_index}/{len(loader)} "
                f"({batch_index / len(loader):.0%}), {elapsed / 60:.1f} min elapsed",
                flush=True,
            )
    return loss_sum / sample_count, correct_weighted / sample_count, mix_counts


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    loss_sum = 0.0
    correct = 0
    count = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss_sum += criterion(logits, labels).item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        count += labels.size(0)
    return loss_sum / count, correct / count


@torch.inference_mode()
def predict(model, loader, device, use_tta: bool):
    model.eval()
    labels_all, predictions_all = [], []
    mistakes = []
    for images, labels in loader:
        device_images = images.to(device)
        logits = model(device_images)
        if use_tta:
            logits = (logits + model(torch.flip(device_images, dims=(3,)))) / 2
        predictions = logits.argmax(1).cpu()
        labels_all.append(labels.numpy())
        predictions_all.append(predictions.numpy())
        for image, label, prediction in zip(images, labels, predictions):
            if label.item() != prediction.item() and len(mistakes) < 20:
                mistakes.append((image, label.item(), prediction.item()))
    return np.concatenate(labels_all), np.concatenate(predictions_all), mistakes


def denormalize(image: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    return (image.cpu() * std + mean).clamp(0, 1)


def save_augmentation_preview(data_dir: Path, transform, path: Path, seed: int) -> None:
    raw_set = datasets.CIFAR10(root=data_dir, train=True, download=False)
    chosen = [0, 1, 2, 3]
    fig, axes = plt.subplots(4, 5, figsize=(12, 10))
    random.seed(seed)
    torch.manual_seed(seed)
    for row, index in enumerate(chosen):
        image, label = raw_set[index]
        axes[row, 0].imshow(image)
        axes[row, 0].set_title(f"Original: {CLASS_NAMES[label]}")
        axes[row, 0].axis("off")
        for col in range(1, 5):
            axes[row, col].imshow(denormalize(transform(image)).permute(1, 2, 0).numpy())
            axes[row, col].set_title(f"Augmented {col}")
            axes[row, col].axis("off")
    fig.suptitle("CIFAR-10 Data Augmentation Preview", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_curves(history, path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Loss")
    axes[1].plot(epochs, history["train_accuracy"], label="train (soft)")
    axes[1].plot(epochs, history["val_accuracy"], label="validation")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1))
    axes[2].plot(epochs, history["learning_rate"], color="#b24c2a")
    axes[2].set(title="Learning Rate", xlabel="Epoch", ylabel="LR")
    for ax in axes:
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_confusion(matrix: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 8))
    shown = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(shown, ax=ax, fraction=0.046, pad=0.04)
    ax.set(title="Augmented CNN Confusion Matrix", xlabel="Predicted", ylabel="True")
    ax.set_xticks(range(10), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASS_NAMES)
    threshold = matrix.max() / 2
    for row in range(10):
        for col in range(10):
            ax.text(col, row, matrix[row, col], ha="center", va="center", fontsize=8,
                    color="white" if matrix[row, col] > threshold else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_per_class_accuracy(values: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#2c7a7b" if value >= values.mean() else "#c05640" for value in values]
    bars = ax.bar(CLASS_NAMES, values * 100, color=colors)
    ax.axhline(values.mean() * 100, color="black", linestyle="--", linewidth=1,
               label=f"mean {values.mean():.2%}")
    ax.set(title="Per-class Test Accuracy", ylabel="Accuracy (%)", ylim=(0, 100))
    ax.tick_params(axis="x", rotation=35)
    ax.legend()
    ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_mistakes(mistakes, path: Path) -> None:
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    for ax, (image, label, prediction) in zip(axes.flat, mistakes[:16]):
        ax.imshow(denormalize(image).permute(1, 2, 0).numpy())
        ax.set_title(f"true: {CLASS_NAMES[label]}\npred: {CLASS_NAMES[prediction]}", fontsize=9)
        ax.axis("off")
    for ax in axes.flat[len(mistakes[:16]):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_baseline_comparison(output_dir: Path, augmented_accuracy: float) -> None:
    baseline_path = Path("runs/basic_cnn/test_results.json")
    if not baseline_path.exists():
        return
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))["test_accuracy"]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    labels = ["Basic CNN", "Augmented CNN"]
    values = [baseline * 100, augmented_accuracy * 100]
    bars = ax.bar(labels, values, color=["#64748b", "#2c7a7b"], width=0.55)
    ax.set(title="Baseline vs Data Augmentation", ylabel="Test Accuracy (%)",
           ylim=(max(0, min(values) - 5), min(100, max(values) + 5)))
    ax.bar_label(bars, fmt="%.2f%%", padding=4)
    ax.text(0.5, min(values) - 2.5, f"change: {values[1] - values[0]:+.2f} pp", ha="center")
    fig.tight_layout()
    fig.savefig(output_dir / "baseline_comparison.png", dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if not 0 <= args.mix_prob <= 1:
        raise ValueError("--mix-prob must be between 0 and 1")
    if args.extend_to is not None and not args.resume:
        raise ValueError("--extend-to requires --resume")
    if args.fine_tune_learning_rate <= 0:
        raise ValueError("--fine-tune-learning-rate must be positive")
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Augmentation preset: {args.augmentation}")
    train_loader, val_loader, test_loader, train_transform = make_dataloaders(args)
    save_augmentation_preview(
        args.data_dir, train_transform, args.output_dir / "augmentation_preview.png", args.seed
    )

    model = BasicCNN().to(device)
    print(model)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters()):,}")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history = {key: [] for key in (
        "train_loss", "train_accuracy", "val_loss", "val_accuracy", "learning_rate"
    )}
    best_val_accuracy = -1.0
    epochs_without_improvement = 0
    best_path = args.output_dir / "best_model.pt"
    last_path = args.output_dir / "last_checkpoint.pt"
    start_epoch = 1
    extension_target = None
    extension_start_epoch = None
    if args.resume:
        if not last_path.exists():
            raise FileNotFoundError(f"Cannot resume: checkpoint not found: {last_path}")
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        history = checkpoint["history"]
        best_val_accuracy = checkpoint["best_val_accuracy"]
        epochs_without_improvement = checkpoint["epochs_without_improvement"]
        start_epoch = checkpoint["epoch"] + 1
        if args.extend_to is not None:
            completed_epoch = checkpoint["epoch"]
            if args.extend_to <= completed_epoch:
                raise ValueError(
                    f"--extend-to must be greater than checkpoint epoch {completed_epoch}"
                )
            args.epochs = args.extend_to
            if checkpoint.get("extension_target") == args.extend_to:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                extension_target = checkpoint["extension_target"]
                extension_start_epoch = checkpoint["extension_start_epoch"]
                print(
                    f"Recovering extended schedule at epoch {start_epoch}/{args.epochs}",
                    flush=True,
                )
            else:
                for source, backup_name in (
                    (last_path, f"checkpoint_epoch{completed_epoch}.pt"),
                    (best_path, "best_model_before_extension.pt"),
                    (args.output_dir / "history.json", f"history_epoch{completed_epoch}.json"),
                    (args.output_dir / "test_results.json", f"test_results_epoch{completed_epoch}.json"),
                ):
                    backup = args.output_dir / backup_name
                    if source.exists() and not backup.exists():
                        shutil.copy2(source, backup)
                extension_target = args.epochs
                extension_start_epoch = start_epoch
                extra_epochs = args.epochs - completed_epoch
                optimizer = torch.optim.AdamW(
                    model.parameters(),
                    lr=args.fine_tune_learning_rate,
                    weight_decay=args.weight_decay,
                )
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=extra_epochs, eta_min=1e-6
                )
                epochs_without_improvement = 0
                print(
                    f"Extending epoch {start_epoch} to {args.epochs} with fresh LR schedule "
                    f"({args.fine_tune_learning_rate:g} -> 1e-6)",
                    flush=True,
                )
        else:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        print(f"Resuming from epoch {start_epoch}/{args.epochs}", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"Starting epoch {epoch}/{args.epochs}", flush=True)
        train_loss, train_accuracy, mix_counts = train_epoch(
            model, train_loader, optimizer, device, args
        )
        val_loss, val_accuracy = evaluate(model, val_loader, device)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        for key, value in (
            ("train_loss", train_loss), ("train_accuracy", train_accuracy),
            ("val_loss", val_loss), ("val_accuracy", val_accuracy),
            ("learning_rate", current_lr),
        ):
            history[key].append(value)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | train loss {train_loss:.4f}, "
            f"soft acc {train_accuracy:.2%} | val loss {val_loss:.4f}, "
            f"acc {val_accuracy:.2%} | mix {mix_counts}", flush=True
        )
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            epochs_without_improvement = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "best_val_accuracy": best_val_accuracy,
                "epoch": epoch,
                "args": vars(args),
                "class_names": CLASS_NAMES,
            }, best_path)
        else:
            epochs_without_improvement += 1
        (args.output_dir / "history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
        save_curves(history, args.output_dir / "training_curves.png")
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "history": history,
            "best_val_accuracy": best_val_accuracy,
            "epochs_without_improvement": epochs_without_improvement,
            "extension_target": extension_target,
            "extension_start_epoch": extension_start_epoch,
            "args": vars(args),
            "class_names": CLASS_NAMES,
        }, last_path)
        if args.patience > 0 and epoch >= args.min_epochs and epochs_without_improvement >= args.patience:
            print(f"Early stopping at epoch {epoch}; no improvement for {args.patience} epochs.")
            break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    labels, predictions, mistakes = predict(model, test_loader, device, not args.no_tta)
    matrix = confusion_matrix(labels, predictions, labels=range(10))
    per_class_accuracy = matrix.diagonal() / matrix.sum(axis=1)
    test_accuracy = float((labels == predictions).mean())
    results = {
        "augmentation": args.augmentation,
        "mix_probability": args.mix_prob,
        "test_time_augmentation": not args.no_tta,
        "epochs_completed": len(history["train_loss"]),
        "best_validation_accuracy": best_val_accuracy,
        "test_accuracy": test_accuracy,
        "per_class_accuracy": dict(zip(CLASS_NAMES, map(float, per_class_accuracy))),
        "confusion_matrix": matrix.tolist(),
    }
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (args.output_dir / "test_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    save_curves(history, args.output_dir / "training_curves.png")
    save_confusion(matrix, args.output_dir / "confusion_matrix.png")
    save_per_class_accuracy(per_class_accuracy, args.output_dir / "per_class_accuracy.png")
    save_mistakes(mistakes, args.output_dir / "misclassified_samples.png")
    save_baseline_comparison(args.output_dir, test_accuracy)

    print(f"Best validation accuracy: {best_val_accuracy:.2%}")
    print(f"Test accuracy: {test_accuracy:.2%}")
    for name, accuracy in results["per_class_accuracy"].items():
        print(f"  {name:10s}: {accuracy:.2%}")
    print(f"Results saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
