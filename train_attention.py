"""Train an SE-attention CNN on CIFAR-10.

This experiment reuses the complete training and evaluation pipeline from
train_augmented.py.  Only the CNN architecture is changed, which makes the
result directly comparable with the existing augmented-CNN experiment.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import datasets

import train_augmented as pipeline


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "runs" / "attention_cnn"
SE_REDUCTION = 8


def announce_resume_behavior() -> None:
    """Make checkpoint behavior explicit before a potentially long CPU run."""

    if "--resume" in sys.argv:
        print(
            "Resume enabled: loading last_checkpoint.pt and continuing from the next epoch.",
            flush=True,
        )
    else:
        print(
            "Recovery enabled: history, curves, and last_checkpoint.pt are saved after every epoch.",
            flush=True,
        )


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = SE_REDUCTION) -> None:
        super().__init__()
        hidden_channels = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        # Disabled during training to avoid retaining intermediate tensors.
        self.capture_attention = False
        self.last_weights: torch.Tensor | None = None

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        weights = self.excitation(self.pool(features))
        if self.capture_attention:
            self.last_weights = weights.detach()
        return features * weights


class ConvAttentionBlock(nn.Module):
    """Two convolution layers followed by an SE attention module."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.attention = SEBlock(out_channels)
        self.last_features: torch.Tensor | None = None

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.features(inputs)
        if self.attention.capture_attention:
            self.last_features = features.detach()
        return self.attention(features)


class AttentionCNN(nn.Module):
    """The augmented baseline CNN with SE attention after every stage."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.block1 = ConvAttentionBlock(3, 32)
        self.block2 = ConvAttentionBlock(32, 64)
        self.block3 = ConvAttentionBlock(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    @property
    def attention_blocks(self) -> tuple[ConvAttentionBlock, ...]:
        return self.block1, self.block2, self.block3

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.pool(self.block1(inputs))
        features = self.pool(self.block2(features))
        features = self.pool(self.block3(features))
        return self.classifier(features)


def save_attention_responses(
    model: AttentionCNN,
    data_dir: Path,
    output_path: Path,
    device: torch.device,
) -> None:
    """Visualize the feature response emphasized by each SE block."""

    _, eval_transform = pipeline.build_transforms("light")
    test_set = datasets.CIFAR10(
        root=data_dir, train=False, download=False, transform=eval_transform
    )
    sample_indices = (0, 1, 2, 3)
    images = torch.stack([test_set[index][0] for index in sample_indices]).to(device)
    labels = [test_set[index][1] for index in sample_indices]

    for block in model.attention_blocks:
        block.attention.capture_attention = True
    model.eval()
    with torch.inference_mode():
        model(images)

    response_maps = []
    for block in model.attention_blocks:
        if block.last_features is None or block.attention.last_weights is None:
            raise RuntimeError("Attention capture failed")
        response = (block.last_features * block.attention.last_weights).mean(dim=1, keepdim=True)
        response = F.interpolate(response, size=(32, 32), mode="bilinear", align_corners=False)
        minimum = response.amin(dim=(2, 3), keepdim=True)
        maximum = response.amax(dim=(2, 3), keepdim=True)
        response_maps.append(((response - minimum) / (maximum - minimum + 1e-8)).cpu())

    fig, axes = plt.subplots(4, 4, figsize=(11, 10))
    for row, (image, label) in enumerate(zip(images.cpu(), labels)):
        shown_image = pipeline.denormalize(image).permute(1, 2, 0).numpy()
        axes[row, 0].imshow(shown_image)
        axes[row, 0].set_title(f"Input: {pipeline.CLASS_NAMES[label]}")
        axes[row, 0].axis("off")
        for block_index, response in enumerate(response_maps, start=1):
            axes[row, block_index].imshow(shown_image)
            axes[row, block_index].imshow(
                response[row, 0].numpy(), cmap="jet", alpha=0.48, vmin=0, vmax=1
            )
            axes[row, block_index].set_title(f"SE block {block_index} response")
            axes[row, block_index].axis("off")
    fig.suptitle("SE Attention Response Visualization", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

    for block in model.attention_blocks:
        block.attention.capture_attention = False
        block.attention.last_weights = None
        block.last_features = None


def save_attention_confusion(matrix: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 8))
    shown = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(shown, ax=ax, fraction=0.046, pad=0.04)
    ax.set(title="SE-Attention CNN Confusion Matrix", xlabel="Predicted", ylabel="True")
    ax.set_xticks(range(10), pipeline.CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(10), pipeline.CLASS_NAMES)
    threshold = matrix.max() / 2
    for row in range(10):
        for col in range(10):
            ax.text(
                col, row, matrix[row, col], ha="center", va="center", fontsize=8,
                color="white" if matrix[row, col] > threshold else "black",
            )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_model_comparison(output_dir: Path, attention_accuracy: float) -> None:
    """Compare every completed experiment without requiring another run."""

    experiments = [
        ("Basic CNN", SCRIPT_DIR / "runs/basic_cnn/test_results.json"),
        ("Augmented CNN", SCRIPT_DIR / "runs/augmented_cnn/test_results.json"),
    ]
    labels: list[str] = []
    values: list[float] = []
    for label, result_path in experiments:
        if result_path.exists():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            labels.append(label)
            values.append(float(result["test_accuracy"]) * 100)
    labels.append("Augmented + SE")
    values.append(attention_accuracy * 100)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    colors = ["#64748b", "#2c7a7b", "#7c3aed"][-len(values):]
    bars = ax.bar(labels, values, color=colors, width=0.58)
    lower = max(0, min(values) - 4)
    ax.set(
        title="CIFAR-10 Model Comparison",
        ylabel="Test Accuracy (%)",
        ylim=(lower, min(100, max(values) + 3)),
    )
    ax.grid(axis="y", alpha=0.25)
    ax.bar_label(bars, fmt="%.2f%%", padding=4)
    if len(values) >= 2:
        change = values[-1] - values[-2]
        ax.text(
            len(values) - 1, values[-1] - 2.0,
            f"vs previous: {change:+.2f} pp", ha="center", color="white", fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(output_dir / "model_comparison.png", dpi=180)
    plt.close(fig)


def ensure_output_argument() -> None:
    has_output = any(
        item == "--output-dir" or item.startswith("--output-dir=") for item in sys.argv[1:]
    )
    if not has_output:
        sys.argv.extend(["--output-dir", str(DEFAULT_OUTPUT_DIR)])


def current_output_dir() -> Path:
    for index, item in enumerate(sys.argv[1:], start=1):
        if item == "--output-dir":
            return Path(sys.argv[index + 1]).resolve()
        if item.startswith("--output-dir="):
            return Path(item.split("=", 1)[1]).resolve()
    return DEFAULT_OUTPUT_DIR


def add_attention_metadata(output_dir: Path, parameter_count: int) -> None:
    result_path = output_dir / "test_results.json"
    results = json.loads(result_path.read_text(encoding="utf-8"))
    results.update({
        "model": "AttentionCNN",
        "attention_module": "Squeeze-and-Excitation (SE)",
        "se_reduction": SE_REDUCTION,
        "trainable_parameters": parameter_count,
    })
    result_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


def main() -> None:
    ensure_output_argument()
    announce_resume_behavior()
    # Patch only the architecture and plot labels; all training logic remains identical.
    pipeline.BasicCNN = AttentionCNN
    pipeline.save_confusion = save_attention_confusion
    pipeline.save_baseline_comparison = save_model_comparison
    pipeline.main()

    output_dir = current_output_dir()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AttentionCNN().to(device)
    checkpoint = torch.load(
        output_dir / "best_model.pt", map_location=device, weights_only=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    data_dir = Path(checkpoint["args"]["data_dir"])
    save_attention_responses(
        model, data_dir, output_dir / "attention_responses.png", device
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    add_attention_metadata(output_dir, parameter_count)
    (output_dir / "model_structure.txt").write_text(str(model), encoding="utf-8")
    print(f"Attention response plot: {output_dir / 'attention_responses.png'}")
    print(f"Model comparison plot: {output_dir / 'model_comparison.png'}")


if __name__ == "__main__":
    main()
