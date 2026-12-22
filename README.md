# IdeNet

## 写在前面

时隔大半年，又学了不少新知识，回过头来重新审视这个项目，想着能不能再优化一下，却迟迟不知道该从何处下手。于是请教了一下 AI 大人，给出的建议可谓是百花齐放，但我始终没能做出决定。

仔细想了想，大致有以下两个原因：

1. 如今已是 Transformer 的时代，而这个模型所采用的设计思想，大多还停留在 ViT 普及之前的 CNN 时代。
2. 这个模型仅仅是为图像分类任务而设计的，而如今无论是 VLM 还是 YOLO，都已经能够胜任多种视觉任务。

与其为了优化而优化，不如就让它保留当时的样子。

**所以，我选择暂时放下。**

---

## Introduction

IdeNet 是一个基于 PyTorch 实现的轻量级卷积神经网络（CNN），主要用于图像分类任务。

模型借鉴了 MobileNetV2（2018）的倒残差结构（Inverted Residual）与深度可分离卷积（Depthwise Separable Convolution），并通过跨阶段特征融合（Cross-Stage Feature Fusion），将浅层的空间细节与深层的语义信息相结合。此外，在特征融合后引入 SENet（2017）提出的 SE（Squeeze-and-Excitation）注意力机制，构建了 IdeNet-SE 变体。

<p align="center">
  <img src="model_artifacts/idenet.svg" alt="IdeNet architecture">
</p>

## How to Start

### Installation

在项目根目录下选择一种方式安装依赖：

```text
# Conda
conda create -n idenet python=3.11
conda activate idenet
pip install -r requirements.txt
```

```text
# uv
uv venv --python 3.11
uv pip install -r requirements.txt
```

### Dataset Preparation

将 [5 Flower Types](https://www.kaggle.com/datasets/kausthubkannan/5-flower-types-classification-dataset) 和 [Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10) 的类别文件夹分别放入 `flower_images/` 和 `animal_images/`，按 8:1:1 划分训练集、验证集和测试集。

```text
python -m scripts.preprocess
```

### Training & Evaluation

```text
python train_idenet.py    # IdeNet / IdeNet-SE
python train_resnet.py    # ResNet-18 对比实验（可选）
```

结果保存在 `experiment_results/`。重新运行 `train_idenet.py` 会覆盖实验汇总表。

### Model Analysis

```text
python -m scripts.test_model         # 前向传播
python -m scripts.summarize_model    # 模型结构
python -m scripts.profile_model      # 参数量、MACs 和 FLOPs
python -m scripts.visualize_model    # 生成结构图（需安装 Graphviz）
```

## Experimental Results

下表为测试集准确率，粗体标出 IdeNet 系列在各数据集上的最佳结果。

| Model | Epochs | Batch Size | 5 Flower Types | Animals-10 |
| --- | ---: | ---: | ---: | ---: |
| IdeNet | 32 | 32 | 93.00% | 89.57% |
| IdeNet | 64 | 32 | 92.40% | **93.80%** |
| IdeNet | 32 | 64 | **94.20%** | 90.29% |
| IdeNet + Label Smoothing | 32 | 32 | 93.00% | 90.56% |
| IdeNet-SE | 32 | 32 | 93.20% | 90.14% |
| ResNet-18 (Pretrained) | — | — | 0.00% | 78.72% |
| ResNet-18 (Fine-tuned) | 32 | 32 | — | 96.95% |

## Previous README

这里是之前的 [README](README_OLD.md)
