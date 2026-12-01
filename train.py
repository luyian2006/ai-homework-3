"""Train and evaluate a basic CNN on CIFAR-10."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


CLASS_NAMES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

# CIFAR-10 channel statistics computed from the training set.
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(r"D:\dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/basic_cnn"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    # A single-process loader is the safest default on Windows and avoids
    # multiprocessing spawn failures on machines with limited memory.
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-augmentation", action="store_true")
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
    """A compact CNN designed for 32x32 CIFAR-10 images."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            self._block(3, 32),
            nn.MaxPool2d(2),
            self._block(32, 64),
            nn.MaxPool2d(2),
            self._block(64, 128),
            nn.MaxPool2d(2),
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
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def make_dataloaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader, DataLoader]:
    eval_transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)]
    )
    train_steps: list[object] = []
    if not args.no_augmentation:
        train_steps.extend(
            [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
        )
    train_steps.extend([transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)])
    train_transform = transforms.Compose(train_steps)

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

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(
        Subset(train_full, train_indices), shuffle=True, **loader_kwargs
    )
    val_loader = DataLoader(Subset(val_full, val_indices), shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_set, shuffle=False, **loader_kwargs)
    print(f"Dataset split: train={len(train_indices)}, val={len(val_indices)}, test={len(test_set)}")
    return train_loader, val_loader, test_loader


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    is_training = optimizer is not None
    model.train(is_training)
    loss_sum = 0.0
    correct = 0
    sample_count = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            logits = model(images)
            loss = criterion(logits, labels)
            if is_training:
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)
        loss_sum += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        sample_count += batch_size

    return loss_sum / sample_count, correct / sample_count


@torch.inference_mode()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, list[tuple[torch.Tensor, int, int]]]:
    model.eval()
    labels_all: list[np.ndarray] = []
    predictions_all: list[np.ndarray] = []
    mistakes: list[tuple[torch.Tensor, int, int]] = []

    for images, labels in loader:
        logits = model(images.to(device, non_blocking=True))
        predictions = logits.argmax(dim=1).cpu()
        labels_all.append(labels.numpy())
        predictions_all.append(predictions.numpy())
        for image, label, prediction in zip(images, labels, predictions):
            if label.item() != prediction.item() and len(mistakes) < 20:
                mistakes.append((image.cpu(), label.item(), prediction.item()))

    return np.concatenate(labels_all), np.concatenate(predictions_all), mistakes


def save_training_curves(history: dict[str, list[float]], path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(epochs, history["train_accuracy"], label="train")
    axes[1].plot(epochs, history["val_accuracy"], label="validation")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1))
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_confusion_matrix(matrix: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        title="CIFAR-10 Confusion Matrix",
        xlabel="Predicted label",
        ylabel="True label",
        xticks=range(10),
        yticks=range(10),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    threshold = matrix.max() / 2
    for row in range(10):
        for col in range(10):
            ax.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if matrix[row, col] > threshold else "black",
            )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_misclassified(
    mistakes: list[tuple[torch.Tensor, int, int]], path: Path
) -> None:
    if not mistakes:
        return
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    shown = mistakes[:16]
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    for ax, (image, label, prediction) in zip(axes.flat, shown):
        image = (image * std + mean).clamp(0, 1)
        ax.imshow(image.permute(1, 2, 0).numpy())
        ax.set_title(f"true: {CLASS_NAMES[label]}\npred: {CLASS_NAMES[prediction]}", fontsize=9)
        ax.axis("off")
    for ax in axes.flat[len(shown) :]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if not 0 < args.val_ratio < 1:
        raise ValueError("--val-ratio must be between 0 and 1")
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    train_loader, val_loader, test_loader = make_dataloaders(args)
    model = BasicCNN().to(device)
    print(model)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
    }
    best_val_accuracy = -1.0
    best_model_path = args.output_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        val_loss, val_accuracy = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f}, acc {train_accuracy:.2%} | "
            f"val loss {val_loss:.4f}, acc {val_accuracy:.2%}"
        )
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_val_accuracy": best_val_accuracy,
                    "args": vars(args),
                    "class_names": CLASS_NAMES,
                },
                best_model_path,
            )

    checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    labels, predictions, mistakes = predict(model, test_loader, device)
    matrix = confusion_matrix(labels, predictions, labels=range(10))
    per_class_accuracy = matrix.diagonal() / matrix.sum(axis=1)
    test_accuracy = float((labels == predictions).mean())

    results = {
        "best_validation_accuracy": best_val_accuracy,
        "test_accuracy": test_accuracy,
        "per_class_accuracy": {
            name: float(accuracy)
            for name, accuracy in zip(CLASS_NAMES, per_class_accuracy)
        },
        "confusion_matrix": matrix.tolist(),
    }
    (args.output_dir / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    (args.output_dir / "test_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    save_training_curves(history, args.output_dir / "training_curves.png")
    save_confusion_matrix(matrix, args.output_dir / "confusion_matrix.png")
    save_misclassified(mistakes, args.output_dir / "misclassified_samples.png")

    print(f"Best validation accuracy: {best_val_accuracy:.2%}")
    print(f"Test accuracy: {test_accuracy:.2%}")
    for name, accuracy in results["per_class_accuracy"].items():
        print(f"  {name:10s}: {accuracy:.2%}")
    print(f"Results saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
