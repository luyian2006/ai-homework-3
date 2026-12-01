"""Controlled CIFAR-10 augmentation experiments using the original BasicCNN.

Run one strategy at a time; summarize compatible completed runs with
--compare-only. No attention model or pretrained weights are used.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

import train_augmented as common

ROOT = Path(__file__).resolve().parent
STRATEGIES = (
    "none", "crop_flip", "color_jitter", "randaugment",
    "random_erasing", "mixup", "cutmix",
)
LABELS = {
    "none": "Normalize only", "crop_flip": "Crop + flip",
    "color_jitter": "+ Color jitter", "randaugment": "+ RandAugment",
    "random_erasing": "+ Random erasing", "mixup": "+ MixUp",
    "cutmix": "+ CutMix",
}
COMPATIBILITY_KEYS = (
    "epochs", "batch_size", "seed", "learning_rate", "weight_decay",
    "val_ratio", "label_smoothing", "tta", "data_dir", "recipe_version",
)
RECIPE_VERSION = 1


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=STRATEGIES, default="randaugment")
    parser.add_argument("--data-dir", type=Path, default=Path(r"D:\dataset"))
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs/augmentation_study")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=3e-4)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--tta", action="store_true", help="Use flip TTA for every compared run")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Restore saved configuration and epoch state")
    parser.add_argument("--extend-to", type=int, default=None, help="Continue the saved run to this total epoch with a fresh fine-tuning schedule")
    parser.add_argument("--fine-tune-learning-rate", type=float, default=3e-5, help="Initial learning rate for --extend-to")
    parser.add_argument("--evaluate-only", action="store_true", help="Rebuild evaluation and plots from best_model.pt")
    parser.add_argument("--compare-only", action="store_true", help="Summarize finished, compatible runs without training")
    parser.add_argument("--smoke-test", action="store_true", help="Check transforms, one training step and checkpoint round trip without CIFAR files")
    return parser.parse_args()


def build_transforms(strategy):
    ops = []
    if strategy != "none":
        # These two operations are identical in all non-control groups.
        ops += [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
    if strategy == "color_jitter":
        ops += [transforms.RandomApply([
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15)
        ], p=0.5)]
    if strategy == "randaugment":
        ops += [transforms.RandAugment(num_ops=2, magnitude=5)]
    normalize = transforms.Normalize(common.CIFAR10_MEAN, common.CIFAR10_STD)
    ops += [transforms.ToTensor(), normalize]
    if strategy == "random_erasing":
        ops += [transforms.RandomErasing(p=0.2, scale=(0.02, 0.12), ratio=(0.5, 2.0))]
    return transforms.Compose(ops), transforms.Compose([transforms.ToTensor(), normalize])


class TransformView(Dataset):
    """Training and validation transforms share one uint8 CIFAR image array."""
    def __init__(self, source, indices, transform):
        self.source, self.indices, self.transform = source, indices, transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        source_index = self.indices[index]
        image = Image.fromarray(self.source.data[source_index])
        return self.transform(image), self.source.targets[source_index]


def make_loaders(args):
    train_transform, eval_transform = build_transforms(args.strategy)
    source = datasets.CIFAR10(args.data_dir, train=True, download=args.download)
    indices = torch.randperm(len(source), generator=torch.Generator().manual_seed(args.seed)).tolist()
    val_size = int(len(indices) * args.val_ratio)
    train_set = TransformView(source, indices[val_size:], train_transform)
    val_set = TransformView(source, indices[:val_size], eval_transform)
    # num_workers=0 prevents Windows worker processes copying the dataset.
    options = dict(batch_size=args.batch_size, num_workers=0, pin_memory=False)
    train_loader = DataLoader(train_set, shuffle=True, **options)
    val_loader = DataLoader(val_set, shuffle=False, **options)
    print(f"Split: train={len(train_set)}, val={len(val_set)}; batch size={args.batch_size}; batches/epoch={len(train_loader)}", flush=True)
    return source, train_transform, train_loader, val_loader


def get_rng():
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def atomic_save(state, path):
    # An interrupted write leaves the preceding completed checkpoint intact.
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def mix_images(images, labels, args):
    targets = common.smooth_one_hot(labels, args.label_smoothing)
    if args.strategy not in ("mixup", "cutmix") or random.random() >= 0.25:
        return images, targets
    permutation = torch.randperm(images.size(0), device=images.device)
    alpha = 0.2 if args.strategy == "mixup" else 1.0
    lam = float(np.random.beta(alpha, alpha))
    if args.strategy == "mixup":
        images = lam * images + (1 - lam) * images[permutation]
    else:
        x1, y1, x2, y2 = common.rand_bbox(images.size(3), images.size(2), lam)
        images = images.clone()
        images[:, :, y1:y2, x1:x2] = images[permutation, :, y1:y2, x1:x2]
        lam = 1 - (x2 - x1) * (y2 - y1) / (images.size(2) * images.size(3))
    return images, lam * targets + (1 - lam) * targets[permutation]


def train_epoch(model, loader, optimizer, device, args):
    model.train()
    loss_sum = soft_correct = count = 0
    started = time.perf_counter()
    for batch_index, (images, labels) in enumerate(loader, 1):
        images, labels = images.to(device), labels.to(device)
        images, targets = mix_images(images, labels, args)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = common.soft_cross_entropy(logits, targets)
        loss.backward()
        optimizer.step()
        size = labels.size(0)
        loss_sum += loss.item() * size
        soft_correct += targets[torch.arange(size, device=device), logits.argmax(1)].sum().item()
        count += size
        if batch_index % 50 == 0 or batch_index == len(loader):
            print(f"  batch {batch_index}/{len(loader)} | {(time.perf_counter()-started)/60:.1f} min", flush=True)
    return loss_sum / count, soft_correct / count


def save_preview(source, transform, args, path):
    # Plotting must not alter the RNG stream used to train the model.
    state = get_rng()
    common.set_seed(args.seed)
    fig, axes = plt.subplots(4, 5, figsize=(12, 10))
    for row in range(4):
        image = Image.fromarray(source.data[row])
        axes[row, 0].imshow(image)
        axes[row, 0].set_title(common.CLASS_NAMES[source.targets[row]])
        for col in range(1, 5):
            axes[row, col].imshow(common.denormalize(transform(image)).permute(1, 2, 0).numpy())
        for ax in axes[row]:
            ax.axis("off")
    fig.suptitle(f"{LABELS[args.strategy]} (batch mixing shown separately)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    if args.strategy in ("mixup", "cutmix"):
        _, eval_transform = build_transforms(args.strategy)
        raw = torch.stack([eval_transform(Image.fromarray(source.data[i])) for i in range(4)])
        fig, axes = plt.subplots(2, 4, figsize=(10, 5))
        # Explicit fixed partners and lambda illustrate the selected operation.
        mixed = 0.6 * raw + 0.4 * raw.flip(0)
        if args.strategy == "cutmix":
            mixed = raw.clone()
            mixed[:, :, 8:24, 8:24] = raw.flip(0)[:, :, 8:24, 8:24]
        for i in range(4):
            axes[0, i].imshow(common.denormalize(raw[i]).permute(1, 2, 0).numpy())
            axes[1, i].imshow(common.denormalize(mixed[i]).permute(1, 2, 0).numpy())
            axes[0, i].axis("off")
            axes[1, i].axis("off")
        fig.suptitle(f"{args.strategy}: originals (top), illustrative mixtures (bottom)")
        fig.tight_layout()
        fig.savefig(path.with_name("batch_mixing_preview.png"), dpi=150)
        plt.close(fig)
    restore_rng(state)


def summarize(output_root):
    rows = []
    for strategy in STRATEGIES:
        path = output_root / strategy / "test_results.json"
        if path.exists():
            rows.append(json.loads(path.read_text(encoding="utf-8")))
    if not rows:
        print("No completed experiments in this output root.")
        return
    reference = rows[0]["config"]
    compatible = [row for row in rows if all(row["config"][key] == reference[key] for key in COMPATIBILITY_KEYS)]
    excluded = [row["strategy"] for row in rows if row not in compatible]
    if excluded:
        print(f"Excluded incompatible settings from comparison: {excluded}. Use separate roots for debug and formal experiments.")
    (output_root / "comparison.json").write_text(json.dumps(compatible, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    names = [LABELS[row["strategy"]] for row in compatible]
    for ax, metric, title in zip(axes, ("best_validation_accuracy", "test_accuracy"), ("Best validation accuracy", "Final test accuracy")):
        bars = ax.bar(names, [row[metric] * 100 for row in compatible], color="#2c7a7b")
        ax.set(title=title, ylabel="Accuracy (%)", ylim=(0, 100))
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
        ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(output_root / "accuracy_comparison.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for row in compatible:
        history = json.loads((output_root / row["strategy"] / "history.json").read_text(encoding="utf-8"))
        epochs = range(1, len(history["val_accuracy"]) + 1)
        axes[0].plot(epochs, history["val_accuracy"], label=LABELS[row["strategy"]])
        axes[1].plot(epochs, history["val_loss"], label=LABELS[row["strategy"]])
    axes[0].set(title="Validation accuracy", xlabel="Epoch")
    axes[1].set(title="Validation loss", xlabel="Epoch")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_root / "validation_comparison.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(10)
    width = 0.8 / len(compatible)
    for i, row in enumerate(compatible):
        values = [row["per_class_accuracy"][name] * 100 for name in common.CLASS_NAMES]
        ax.bar(x - 0.4 + width * (i + 0.5), values, width, label=LABELS[row["strategy"]])
    ax.set_xticks(x, common.CLASS_NAMES, rotation=30)
    ax.set(ylabel="Recall (%)", title="Per-class recall by augmentation strategy", ylim=(0, 100))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_root / "per_class_comparison.png", dpi=160)
    plt.close(fig)
    best = max(compatible, key=lambda row: row["best_validation_accuracy"])
    print(f"Best by validation (not test): {best['strategy']}; summary: {output_root}")


def save_confusion(matrix, path, strategy):
    fig, ax = plt.subplots(figsize=(9, 8))
    shown = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(shown, ax=ax, fraction=0.046, pad=0.04)
    ax.set(title=f"BasicCNN: {LABELS[strategy]}", xlabel="Predicted", ylabel="True")
    ax.set_xticks(range(10), common.CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(10), common.CLASS_NAMES)
    for row in range(10):
        for col in range(10):
            ax.text(col, row, matrix[row, col], ha="center", va="center", fontsize=8,
                    color="white" if matrix[row, col] > matrix.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def smoke_test():
    """Exercise actual augmentation, gradients and serialization on tiny data."""
    import tempfile
    from types import SimpleNamespace
    common.set_seed(42)
    torch.set_num_threads(2)
    source = SimpleNamespace(data=np.random.randint(0, 256, (4, 32, 32, 3), dtype=np.uint8), targets=[0, 1, 2, 3])
    for strategy in STRATEGIES:
        transform, _ = build_transforms(strategy)
        view = TransformView(source, list(range(4)), transform)
        images, labels = next(iter(DataLoader(view, batch_size=4)))
        options = SimpleNamespace(strategy=strategy, label_smoothing=0.05)
        for _ in range(8):
            mixed, targets = mix_images(images, labels, options)
            assert mixed.shape == (4, 3, 32, 32)
            assert torch.allclose(targets.sum(1), torch.ones(4), atol=1e-6)
    model = common.BasicCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3)
    train_epoch(model, DataLoader(view, batch_size=2), optimizer, torch.device("cpu"), options)
    scheduler.step()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "checkpoint.pt"
        atomic_save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), rng=get_rng()), path)
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        restored = common.BasicCNN()
        restored.load_state_dict(loaded["model"])
        opt2 = torch.optim.AdamW(restored.parameters(), lr=1e-3)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=3)
        opt2.load_state_dict(loaded["optimizer"])
        sched2.load_state_dict(loaded["scheduler"])
        restore_rng(loaded["rng"])
        expected_random = torch.rand(4)
        restore_rng(loaded["rng"])
        assert torch.equal(expected_random, torch.rand(4))
        assert opt2.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
        model.eval()
        restored.eval()
        with torch.no_grad():
            assert torch.equal(model(images), restored(images))
    print("SMOKE TEST PASSED: seven transforms, training/backprop, checkpoint, LR and RNG restore")


def main():
    args = parse_args()
    if args.smoke_test:
        smoke_test()
        return
    if args.compare_only:
        summarize(args.output_root)
        return
    output = args.output_root / args.strategy
    last_path, best_path = output / "last_checkpoint.pt", output / "best_model.pt"
    checkpoint = None
    requested_extend_to = args.extend_to
    requested_fine_tune_lr = args.fine_tune_learning_rate
    if requested_extend_to is not None and not args.resume:
        raise ValueError("--extend-to requires --resume")
    if requested_fine_tune_lr <= 0:
        raise ValueError("--fine-tune-learning-rate must be positive")
    if args.resume or args.evaluate_only:
        checkpoint = torch.load(last_path if args.resume else best_path, map_location="cpu", weights_only=False)
        for key, value in checkpoint["config"].items():
            if key != "recipe_version":
                setattr(args, key, Path(value) if key == "data_dir" else value)
        args.extend_to = requested_extend_to
        args.fine_tune_learning_rate = requested_fine_tune_lr
        if checkpoint["config"]["recipe_version"] != RECIPE_VERSION:
            raise ValueError("Checkpoint recipe differs from this script")
        print("Restored training settings from checkpoint; command-line training overrides are ignored.")
    elif last_path.exists() or best_path.exists():
        raise FileExistsError(f"Existing experiment: {output}. Use --resume or another --output-root.")
    if args.epochs < 1 or args.batch_size < 1 or not 0 < args.val_ratio < 1 or not 0 <= args.label_smoothing < 1:
        raise ValueError("Invalid epochs, batch size, val ratio or label smoothing")
    output.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items() if key not in ("resume", "evaluate_only", "compare_only", "smoke_test", "output_root", "download", "extend_to", "fine_tune_learning_rate")}
    config["data_dir"] = str(args.data_dir.resolve())
    config["recipe_version"] = RECIPE_VERSION
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    common.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; strategy: {args.strategy}; model: BasicCNN (814,570 parameters)", flush=True)
    source, transform, train_loader, val_loader = make_loaders(args)
    save_preview(source, transform, args, output / "augmentation_preview.png")
    model = common.BasicCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history = {key: [] for key in ("train_loss", "train_accuracy", "val_loss", "val_accuracy", "learning_rate", "epoch_seconds")}
    best_accuracy, best_epoch, start_epoch, total_seconds = -1.0, 0, 1, 0.0
    extension_target, extension_start_epoch = None, None
    if checkpoint is not None and args.resume:
        model.load_state_dict(checkpoint["model_state_dict"])
        history = checkpoint["history"]
        best_accuracy, best_epoch = checkpoint["best_val_accuracy"], checkpoint["best_epoch"]
        start_epoch, total_seconds = checkpoint["epoch"] + 1, checkpoint["total_seconds"]
        restore_rng(checkpoint["rng"])
        if args.extend_to is not None:
            completed_epoch = checkpoint["epoch"]
            if args.extend_to <= completed_epoch:
                raise ValueError(f"--extend-to must be greater than checkpoint epoch {completed_epoch}")
            args.epochs = args.extend_to
            config["epochs"] = args.epochs
            if checkpoint.get("extension_target") == args.extend_to:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                extension_target = checkpoint["extension_target"]
                extension_start_epoch = checkpoint["extension_start_epoch"]
                print(f"Recovering extended schedule at epoch {start_epoch}/{args.epochs}", flush=True)
            else:
                for source, backup_name in (
                    (last_path, f"checkpoint_epoch{completed_epoch}.pt"),
                    (best_path, "best_model_before_extension.pt"),
                    (output / "history.json", f"history_epoch{completed_epoch}.json"),
                    (output / "test_results.json", f"test_results_epoch{completed_epoch}.json"),
                ):
                    backup = output / backup_name
                    if source.exists() and not backup.exists():
                        shutil.copy2(source, backup)
                extension_target, extension_start_epoch = args.epochs, start_epoch
                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=args.fine_tune_learning_rate, weight_decay=args.weight_decay
                )
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=args.epochs - completed_epoch, eta_min=1e-6
                )
                print(
                    f"Extending epoch {start_epoch} to {args.epochs} with fresh LR schedule "
                    f"({args.fine_tune_learning_rate:g} -> 1e-6)", flush=True,
                )
        else:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        del checkpoint
        print(f"Resuming at epoch {start_epoch}/{args.epochs}", flush=True)
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    if not args.evaluate_only:
        for epoch in range(start_epoch, args.epochs + 1):
            started = time.perf_counter()
            learning_rate = optimizer.param_groups[0]["lr"]
            train_loss, train_accuracy = train_epoch(model, train_loader, optimizer, device, args)
            val_loss, val_accuracy = common.evaluate(model, val_loader, device)
            scheduler.step()
            elapsed = time.perf_counter() - started
            total_seconds += elapsed
            for key, value in (("train_loss", train_loss), ("train_accuracy", train_accuracy), ("val_loss", val_loss), ("val_accuracy", val_accuracy), ("learning_rate", learning_rate), ("epoch_seconds", elapsed)):
                history[key].append(value)
            if val_accuracy > best_accuracy:
                best_accuracy, best_epoch = val_accuracy, epoch
                atomic_save(dict(model_state_dict=model.state_dict(), epoch=epoch, config=config), best_path)
            atomic_save(dict(epoch=epoch, model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(), scheduler_state_dict=scheduler.state_dict(), history=history, best_val_accuracy=best_accuracy, best_epoch=best_epoch, total_seconds=total_seconds, config=config, rng=get_rng(), extension_target=extension_target, extension_start_epoch=extension_start_epoch), last_path)
            (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            common.save_curves(history, output / "training_curves.png")
            print(f"Epoch {epoch:02d}/{args.epochs} | train loss {train_loss:.4f}, soft acc {train_accuracy:.2%} | val loss {val_loss:.4f}, acc {val_accuracy:.2%} | {elapsed/60:.1f} min", flush=True)
    if args.evaluate_only:
        history = json.loads((output / "history.json").read_text(encoding="utf-8"))
        best_accuracy = max(history["val_accuracy"])
        total_seconds = sum(history["epoch_seconds"])
    checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    best_epoch = checkpoint["epoch"]
    del checkpoint, optimizer, train_loader, val_loader, source
    # Load test data only after training; avoid an extra resident image array.
    _, eval_transform = build_transforms(args.strategy)
    test_set = datasets.CIFAR10(args.data_dir, train=False, download=False, transform=eval_transform)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, num_workers=0)
    labels, predictions, mistakes = common.predict(model, test_loader, device, args.tta)
    matrix = confusion_matrix(labels, predictions, labels=range(10))
    per_class = matrix.diagonal() / matrix.sum(axis=1)
    result = dict(strategy=args.strategy, config=config, epochs_completed=len(history["val_accuracy"]), best_epoch=best_epoch, best_validation_accuracy=best_accuracy, test_accuracy=float((labels == predictions).mean()), test_time_augmentation=args.tta, trainable_parameters=sum(p.numel() for p in model.parameters()), training_seconds=total_seconds, per_class_accuracy=dict(zip(common.CLASS_NAMES, map(float, per_class))), confusion_matrix=matrix.tolist())
    (output / "test_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    common.save_curves(history, output / "training_curves.png")
    save_confusion(matrix, output / "confusion_matrix.png", args.strategy)
    common.save_per_class_accuracy(per_class, output / "per_class_accuracy.png")
    common.save_mistakes(mistakes, output / "misclassified_samples.png")
    print(f"Best validation: {best_accuracy:.2%} (epoch {best_epoch}); test: {result['test_accuracy']:.2%}")
    print(f"Results: {output}")
    if args.extend_to is None:
        summarize(args.output_root)
    else:
        print("Extended run is not merged into the original 30-epoch controlled comparison.")


if __name__ == "__main__":
    main()
