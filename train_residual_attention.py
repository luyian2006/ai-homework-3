"""Train a residual ECA-attention CNN on CIFAR-10.

This fourth experiment fixes the direct feature suppression of the SE model by
placing lightweight attention inside residual branches. It also uses warm-up,
cosine decay and an exponential moving average (EMA) of model weights.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

import train_augmented as common


SCRIPT_DIR = Path(__file__).resolve().parent
CLASS_NAMES = common.CLASS_NAMES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(r"D:\dataset"))
    parser.add_argument(
        "--output-dir", type=Path,
        default=SCRIPT_DIR / "runs" / "residual_attention_cnn",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--min-learning-rate", type=float, default=1e-5)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mix-prob", type=float, default=0.20)
    parser.add_argument("--mixup-alpha", type=float, default=0.2)
    parser.add_argument("--cutmix-alpha", type=float, default=1.0)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--min-epochs", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--download", action="store_true")
    return parser.parse_args()


class ECALayer(nn.Module):
    """Efficient Channel Attention without an SE reduction bottleneck."""

    def __init__(self, channels: int, gamma: float = 2.0, bias: float = 1.0) -> None:
        super().__init__()
        kernel_size = int(abs((math.log2(channels) + bias) / gamma))
        kernel_size = kernel_size if kernel_size % 2 else kernel_size + 1
        kernel_size = max(kernel_size, 3)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(
            1, 1, kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2, bias=False,
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        descriptor = self.pool(features).squeeze(-1).transpose(-1, -2)
        weights = torch.sigmoid(self.conv(descriptor)).transpose(-1, -2).unsqueeze(-1)
        return features * weights


class ResidualECABlock(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, stride: int = 1,
        spatial_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.attention = ECALayer(out_channels)
        self.dropout = nn.Dropout2d(spatial_dropout) if spatial_dropout else nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        shortcut = self.shortcut(inputs)
        features = F.relu(self.bn1(self.conv1(inputs)), inplace=True)
        features = self.bn2(self.conv2(features))
        features = self.dropout(self.attention(features))
        return F.relu(features + shortcut, inplace=True)


class ResidualAttentionCNN(nn.Module):
    """Compact CIFAR ResNet with ECA in each residual block."""

    def __init__(self, num_classes: int = 10, dropout: float = 0.20) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            ResidualECABlock(48, 48),
            ResidualECABlock(48, 48),
        )
        self.stage2 = nn.Sequential(
            ResidualECABlock(48, 96, stride=2),
            ResidualECABlock(96, 96),
        )
        self.stage3 = nn.Sequential(
            ResidualECABlock(96, 192, stride=2),
            ResidualECABlock(192, 192),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(192, num_classes)
        )
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                nn.init.zeros_(module.bias)
        for module in self.modules():
            if isinstance(module, ResidualECABlock):
                nn.init.zeros_(module.bn2.weight)

    def forward_features(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.stage1(self.stem(inputs))
        features = self.stage2(features)
        return self.stage3(features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.forward_features(inputs)))


class ModelEMA:
    """Exponential moving average of parameters and floating-point buffers."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.module = copy.deepcopy(model).eval()
        self.decay = decay
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        source = model.state_dict()
        for name, target in self.module.state_dict().items():
            value = source[name].detach()
            if target.is_floating_point():
                target.mul_(self.decay).add_(value, alpha=1.0 - self.decay)
            else:
                target.copy_(value)


class CIFARTransformSubset(Dataset):
    """A transform-specific view sharing one CIFAR-10 image array."""

    def __init__(self, dataset, indices: list[int], transform) -> None:
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        source_index = self.indices[item]
        image = Image.fromarray(self.dataset.data[source_index])
        label = self.dataset.targets[source_index]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def build_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    normalize = transforms.Normalize(common.CIFAR10_MEAN, common.CIFAR10_STD)
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=5),
        transforms.ToTensor(),
        normalize,
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.10), ratio=(0.5, 2.0)),
    ])
    eval_transform = transforms.Compose([transforms.ToTensor(), normalize])
    return train_transform, eval_transform


def make_dataloaders(args: argparse.Namespace):
    train_transform, eval_transform = build_transforms()
    # Train and validation views share this one 50,000-image backing array.
    train_base = datasets.CIFAR10(
        args.data_dir, train=True, download=args.download, transform=None
    )
    test_set = datasets.CIFAR10(
        args.data_dir, train=False, download=False, transform=eval_transform
    )
    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(train_base), generator=generator).tolist()
    val_size = int(len(indices) * args.val_ratio)
    val_indices, train_indices = indices[:val_size], indices[val_size:]
    kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": args.num_workers > 0,
    }
    train_set = CIFARTransformSubset(train_base, train_indices, train_transform)
    val_set = CIFARTransformSubset(train_base, val_indices, eval_transform)
    train_loader = DataLoader(train_set, shuffle=True, **kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **kwargs)
    test_loader = DataLoader(test_set, shuffle=False, **kwargs)
    print(
        f"Dataset split: train={len(train_indices)}, val={len(val_indices)}, "
        f"test={len(test_set)}"
    )
    return train_loader, val_loader, test_loader, train_transform, train_base, test_set


def save_augmentation_preview(
    raw_dataset, transform, output_path: Path, seed: int,
) -> None:
    """Create a preview without loading another full training dataset."""

    fig, axes = plt.subplots(4, 5, figsize=(12, 10))
    random.seed(seed)
    torch.manual_seed(seed)
    for row, index in enumerate([0, 1, 2, 3]):
        image = Image.fromarray(raw_dataset.data[index])
        label = raw_dataset.targets[index]
        axes[row, 0].imshow(image)
        axes[row, 0].set_title(f"Original: {CLASS_NAMES[label]}")
        axes[row, 0].axis("off")
        for col in range(1, 5):
            augmented = common.denormalize(transform(image)).permute(1, 2, 0).numpy()
            axes[row, col].imshow(augmented)
            axes[row, col].set_title(f"Augmented {col}")
            axes[row, col].axis("off")
    fig.suptitle("CIFAR-10 Data Augmentation Preview", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def build_scheduler(optimizer, args: argparse.Namespace):
    if not 0 <= args.warmup_epochs < args.epochs:
        raise ValueError("--warmup-epochs must be >= 0 and < --epochs")
    if args.warmup_epochs == 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.min_learning_rate
        )
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.2, end_factor=1.0,
        total_iters=args.warmup_epochs,
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs - args.warmup_epochs,
        eta_min=args.min_learning_rate,
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, [warmup, cosine], milestones=[args.warmup_epochs]
    )


def train_epoch(model, ema, loader, optimizer, device, args):
    model.train()
    loss_sum = correct_weighted = 0.0
    sample_count = 0
    mix_counts = {"none": 0, "mixup": 0, "cutmix": 0}
    for batch_index, (images, labels) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        targets = common.smooth_one_hot(labels, args.label_smoothing)
        images, targets, method = common.mix_batch(images, targets, args)
        mix_counts[method] += 1
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = common.soft_cross_entropy(logits, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        ema.update(model)
        batch_size = labels.size(0)
        loss_sum += loss.item() * batch_size
        predictions = logits.argmax(dim=1)
        indices = torch.arange(batch_size, device=device)
        correct_weighted += targets[indices, predictions].sum().item()
        sample_count += batch_size
        if batch_index % 50 == 0 or batch_index == len(loader):
            print(
                f"  batch {batch_index}/{len(loader)} ({batch_index / len(loader):.0%})",
                flush=True,
            )
    return loss_sum / sample_count, correct_weighted / sample_count, mix_counts


def save_model_comparison(output_dir: Path, accuracy: float) -> None:
    experiments = [
        ("Basic", SCRIPT_DIR / "runs/basic_cnn/test_results.json"),
        ("Augmented", SCRIPT_DIR / "runs/augmented_cnn/test_results.json"),
        ("SE", SCRIPT_DIR / "runs/attention_cnn/test_results.json"),
    ]
    labels, values = [], []
    for label, path in experiments:
        if path.exists():
            labels.append(label)
            values.append(
                json.loads(path.read_text(encoding="utf-8"))["test_accuracy"] * 100
            )
    labels.append("Residual + ECA")
    values.append(accuracy * 100)
    palette = ["#64748b", "#2c7a7b", "#7c3aed", "#d97706"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(labels, values, color=palette[-len(values):])
    ax.set(
        title="CIFAR-10 Model Comparison", ylabel="Test Accuracy (%)",
        ylim=(max(0, min(values) - 4), min(100, max(values) + 3)),
    )
    ax.grid(axis="y", alpha=0.25)
    ax.bar_label(bars, fmt="%.2f%%", padding=4)
    fig.tight_layout()
    fig.savefig(output_dir / "model_comparison.png", dpi=180)
    plt.close(fig)


def save_confusion(matrix, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 8))
    shown = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(shown, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        title="Residual ECA CNN Confusion Matrix",
        xlabel="Predicted", ylabel="True",
    )
    ax.set_xticks(range(10), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASS_NAMES)
    threshold = matrix.max() / 2
    for row in range(10):
        for col in range(10):
            ax.text(
                col, row, matrix[row, col], ha="center", va="center", fontsize=8,
                color="white" if matrix[row, col] > threshold else "black",
            )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_gradcam(model, dataset, output_path: Path, device: torch.device) -> None:
    """Generate Grad-CAM using the already loaded test dataset."""

    fig, axes = plt.subplots(2, 3, figsize=(11, 7.5))
    model.eval()
    for ax, index in zip(axes.flat, [0, 1, 2, 3, 4, 5]):
        image, label = dataset[index]
        input_tensor = image.unsqueeze(0).to(device).requires_grad_(True)
        features = model.forward_features(input_tensor)
        features.retain_grad()
        logits = model.classifier(model.pool(features))
        prediction = int(logits.argmax(dim=1).item())
        model.zero_grad(set_to_none=True)
        logits[0, prediction].backward()
        weights = features.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * features).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(32, 32), mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        shown = common.denormalize(image).permute(1, 2, 0).numpy()
        ax.imshow(shown)
        ax.imshow(cam.numpy(), cmap="jet", alpha=0.45, vmin=0, vmax=1)
        ax.set_title(
            f"true: {CLASS_NAMES[label]} | pred: {CLASS_NAMES[prediction]}", fontsize=9
        )
        ax.axis("off")
    fig.suptitle("Residual ECA CNN - Grad-CAM", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if not 0 <= args.mix_prob <= 1:
        raise ValueError("--mix-prob must be between 0 and 1")
    if not 0 < args.ema_decay < 1:
        raise ValueError("--ema-decay must be between 0 and 1")
    common.set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print("Model: residual CNN + ECA attention + EMA")
    print("Recovery: last_checkpoint.pt is saved after every completed epoch.")
    (
        train_loader, val_loader, test_loader, train_transform,
        train_base, test_set,
    ) = make_dataloaders(args)
    save_augmentation_preview(
        train_base, train_transform,
        args.output_dir / "augmentation_preview.png", args.seed,
    )

    model = ResidualAttentionCNN(dropout=args.dropout).to(device)
    ema = ModelEMA(model, args.ema_decay)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(model)
    print(f"Trainable parameters: {parameter_count:,}")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = build_scheduler(optimizer, args)
    history = {key: [] for key in (
        "train_loss", "train_accuracy", "val_loss", "val_accuracy", "learning_rate"
    )}
    best_val_accuracy = -1.0
    epochs_without_improvement = 0
    start_epoch = 1
    best_path = args.output_dir / "best_model.pt"
    last_path = args.output_dir / "last_checkpoint.pt"

    if args.resume:
        if not last_path.exists():
            raise FileNotFoundError(f"Cannot resume: {last_path} does not exist")
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        ema.module.load_state_dict(checkpoint["ema_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        history = checkpoint["history"]
        best_val_accuracy = checkpoint["best_val_accuracy"]
        epochs_without_improvement = checkpoint["epochs_without_improvement"]
        start_epoch = checkpoint["epoch"] + 1
        print(f"Resuming from epoch {start_epoch}/{args.epochs}", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"Starting epoch {epoch}/{args.epochs}", flush=True)
        current_lr = optimizer.param_groups[0]["lr"]
        train_loss, train_accuracy, mix_counts = train_epoch(
            model, ema, train_loader, optimizer, device, args
        )
        val_loss, val_accuracy = common.evaluate(ema.module, val_loader, device)
        scheduler.step()
        for key, value in (
            ("train_loss", train_loss), ("train_accuracy", train_accuracy),
            ("val_loss", val_loss), ("val_accuracy", val_accuracy),
            ("learning_rate", current_lr),
        ):
            history[key].append(value)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | train loss {train_loss:.4f}, "
            f"soft acc {train_accuracy:.2%} | EMA val loss {val_loss:.4f}, "
            f"acc {val_accuracy:.2%} | lr {current_lr:.2e} | mix {mix_counts}",
            flush=True,
        )
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            epochs_without_improvement = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema.module.state_dict(),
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
        common.save_curves(history, args.output_dir / "training_curves.png")
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema.module.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "history": history,
            "best_val_accuracy": best_val_accuracy,
            "epochs_without_improvement": epochs_without_improvement,
            "args": vars(args),
            "class_names": CLASS_NAMES,
        }, last_path)
        if (
            args.patience > 0 and epoch >= args.min_epochs
            and epochs_without_improvement >= args.patience
        ):
            print(f"Early stopping at epoch {epoch}.")
            break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    ema.module.load_state_dict(checkpoint["ema_state_dict"])
    labels, predictions, mistakes = common.predict(
        ema.module, test_loader, device, not args.no_tta
    )
    matrix = confusion_matrix(labels, predictions, labels=range(10))
    per_class_accuracy = matrix.diagonal() / matrix.sum(axis=1)
    test_accuracy = float((labels == predictions).mean())
    results = {
        "model": "ResidualAttentionCNN",
        "attention_module": "Efficient Channel Attention (ECA)",
        "residual_connections": True,
        "ema_decay": args.ema_decay,
        "augmentation": "RandAugment + RandomErasing + MixUp/CutMix",
        "mix_probability": args.mix_prob,
        "test_time_augmentation": not args.no_tta,
        "epochs_completed": len(history["train_loss"]),
        "best_epoch": int(checkpoint["epoch"]),
        "best_validation_accuracy": best_val_accuracy,
        "test_accuracy": test_accuracy,
        "trainable_parameters": parameter_count,
        "per_class_accuracy": dict(zip(CLASS_NAMES, map(float, per_class_accuracy))),
        "confusion_matrix": matrix.tolist(),
    }
    (args.output_dir / "test_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    (args.output_dir / "model_structure.txt").write_text(str(model), encoding="utf-8")
    common.save_curves(history, args.output_dir / "training_curves.png")
    save_confusion(matrix, args.output_dir / "confusion_matrix.png")
    common.save_per_class_accuracy(
        per_class_accuracy, args.output_dir / "per_class_accuracy.png"
    )
    common.save_mistakes(mistakes, args.output_dir / "misclassified_samples.png")
    save_model_comparison(args.output_dir, test_accuracy)
    save_gradcam(ema.module, test_set, args.output_dir / "gradcam.png", device)
    print(f"Best validation accuracy: {best_val_accuracy:.2%} (epoch {checkpoint['epoch']})")
    print(f"Test accuracy: {test_accuracy:.2%}")
    for name, accuracy in results["per_class_accuracy"].items():
        print(f"  {name:10s}: {accuracy:.2%}")
    print(f"Results saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
