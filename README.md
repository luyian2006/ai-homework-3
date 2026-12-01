# 基于 CNN 的 CIFAR-10 图像分目使用 PyTorch 完成 CIFAR-10 图像分类，包含基础 CNN、组合增强、SE 通道注意力，以及三种数据增强策略的对照实验。实验流程包含训练集/验证集划分、训练曲线、混淆矩阵、各类别准确率和误分类样本分析。

## 实验结果

| 实验方案 | 训练轮数 | 最佳验证集准确率 | 测试集准确率 | 说明 |
| --- | ---: | ---: | ---: | --- |
| 基础 CNN | 30 | 88.34% | 87.50% | 性能基线 |
| 组合增强版 | 40 | 89.84% | 89.25% | 当前最高测试集准确率 |
| SE 注意力版 | 45 | 89.12% | 89.22% | 与组合增强版相差 0.03 个百分点 |
| 随机裁剪＋水平翻转 | 30 | 89.16% | 88.48% | 30 轮控制变量实验 |
| RandAugment | 30 | 88.84% | 87.92% | 30 轮控制变量实验 |
| Random Erasing（随机擦除） | 30 | 88.76% | 87.98% | 30 轮控制变量实验 |
| Random Erasing 续训 | 40 | 88.80% | 88.10% | 续训探索，不参与 30 轮对比 |

三种增强策略的公平比较统一使用基础 CNN、batch size 128、随机种子 42、30 轮训练，并关闭测试时增强。Random Erasing 的 40 轮结果只作为额外续训探索。

## 环境与安装

- Python 3.10
- PyTorch、torchvision、NumPy、Matplotlib、scikit-learn

```powershell
python -m pip install -r requirements.txt
```

如果当前 PyTorch 与 NumPy 2.x 不兼容，可安装 NumPy 1.x：

```powershell
python -m pip install --upgrade --force-reinstall "numpy>=1.24,<2"
```

## 数据集准备

默认数据路径为 `D:\dataset`，目录中应包含：

```text
D:\dataset\cifar-10-batches-py
```

数据集不上传到 GitHub。若本地尚未下载，可在首次运行脚本时添加 `--download`。原始 50,000 张训练图像按固定随机种子划分为 45,000 张训练图像和 5,000 张验证图像；测试集 10,000 张仅用于最终评估。

## 运行实验

### 基础 CNN

```powershell
python train.py --data-dir "D:\dataset" --epochs 30 --batch-size 128
```

默认结果写入 `runs/basic_cnn`。Windows 下默认使用 `num_workers=0`，可避免 DataLoader 子进程导致内存错误。内存不足时减小 batch size：

```powershell
python train.py --data-dir "D:\dataset" --epochs 30 --batch-size 64
```

### 组合增强版

```powershell
python train_augmented.py --data-dir "D:\dataset" --epochs 30
```

从 30 轮检查点继续训练至 40 轮：

```powershell
python train_augmented.py --resume --extend-to 40 --fine-tune-learning-rate 3e-5
```

该方案结合随机裁剪/水平翻转、MixUp/CutMix、标签平滑、AdamW、余弦学习率调度和测试时增强。默认输出到 `runs/augmented_cnn`。

### SE 注意力版

```powershell
python train_attention.py --data-dir "D:\dataset" --epochs 30
python train_attention.py --resume --extend-to 45 --fine-tune-learning-rate 3e-5
```

该模型在三个卷积阶段加入 SE 通道注意力，默认输出到 `runs/attention_cnn`。

### 三种数据增强对照

每种策略均使用 30 轮、batch size 128、seed 42，关闭 TTA：

```powershell
python train_augmentation_compare.py --strategy crop_flip --data-dir "D:\dataset" --epochs 30
python train_augmentation_compare.py --strategy randaugment --data-dir "D:\dataset" --epochs 30
python train_augmentation_compare.py --strategy random_erasing --data-dir "D:\dataset" --epochs 30
python train_augmentation_compare.py --compare-only
```

结果位于 `runs/augmentation_study`。如单独探索 Random Erasing 续训，可运行：

```powershell
python train_augmentation_compare.py --strategy random_erasing --resume --extend-to 40 --fine-tune-learning-rate 3e-5
```

此续训结果不属于三组统一 30 轮的控制变量对比。

## 暂停与恢复

训练中按 `Ctrl+C` 停止。增强版、SE 版和增强对照脚本会在完整 epoch 后保存检查点。恢复时使用相同输出目录：

```powershell
python train_augmented.py --resume
python train_attention.py --resume
python train_augmentation_compare.py --strategy random_erasing --resume
```

程序从最近完成的 epoch 继续。不要删除或混用不同实验目录中的 `last_checkpoint.pt`。

## 输出文件

常见结果文件：

- `history.json`：每轮训练/验证损失、准确率和学习率；
- `test_results.json`：测试集总准确率、各类别准确率和混淆矩阵数据；
- `training_curves.png`：训练/验证曲线；
- `confusion_matrix.png`：混淆矩阵；
- `per_class_accuracy.png`：各类别准确率；
- `misclassified_samples.png`：误分类样本；
- `best_model.pt`：最佳模型权重；
- `last_checkpoint.pt`：断点恢复状态。

## 目录结构

仓库结构如下。`runs/` 仅放轻量的 JSON 和 PNG 结果，不包含模型权重：

```text
cifar10-cnn/
├── README.md
├── requirements.txt
├── train.py
├── train_augmented.py
├── train_attention.py
├── train_augmentation_compare.py
└── runs/
    ├── basic_cnn/
    │   ├── history.json
    │   ├── test_results.json
    │   ├── training_curves.png
    │   ├── confusion_matrix.png
    │   └── misclassified_samples.png
    ├── augmented_cnn/
    │   ├── history.json
    │   ├── history_epoch30.json
    │   ├── test_results.json
    │   ├── test_results_epoch30.json
    │   ├── training_curves.png
    │   ├── confusion_matrix.png
    │   ├── per_class_accuracy.png
    │   └── misclassified_samples.png
    ├── attention_cnn/
    │   ├── history.json
    │   ├── history_epoch30.json
    │   ├── test_results.json
    │   ├── test_results_epoch30.json
    │   ├── training_curves.png
    │   ├── confusion_matrix.png
    │   ├── per_class_accuracy.png
    │   ├── misclassified_samples.png
    │   └── attention_responses.png
    └── augmentation_study/
        ├── comparison.json
        ├── accuracy_comparison.png
        ├── per_class_comparison.png
        ├── crop_flip/
        │   ├── history.json
        │   ├── test_results.json
        │   ├── training_curves.png
        │   ├── confusion_matrix.png
        │   └── per_class_accuracy.png
        ├── randaugment/
        │   ├── history.json
        │   ├── test_results.json
        │   ├── training_curves.png
        │   ├── confusion_matrix.png
        │   └── per_class_accuracy.png
        └── random_erasing/
            ├── history_epoch30.json
            ├── test_results_epoch30.json
            ├── history.json
            ├── test_results.json
            ├── training_curves.png
            ├── confusion_matrix.png
            └── per_class_accuracy.png
```

根据 GitHub 仓库大小，可省略部分逐模型的诊断图；建议至少保留训练曲线、混淆矩阵、实验汇总图、`history.json` 和 `test_results.json`。
。

