import os
import time
import random
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from tqdm import tqdm

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    cohen_kappa_score,
    hamming_loss,
)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

from models.idenet import IdeNet, IdeNetSE
from models.classifier import ImageClassifier


SEED = 78

PROJECT_ROOT = Path.cwd()

FLOWER_DIR = PROJECT_ROOT / "flower"
ANIMAL_DIR = PROJECT_ROOT / "animal"

OUTPUT_DIR = PROJECT_ROOT / "experiment_results"
CSV_DIR = OUTPUT_DIR / "csv"
MODEL_DIR = OUTPUT_DIR / "models"

CSV_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_FILE = CSV_DIR / "experiment_summary.csv"


# 程序开始处加入的性能相关设置


# new
# 
torch.set_num_threads(os.cpu_count() or 8)
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True




@dataclass
class DatasetConfig:
    """一个数据集的路径配置。"""

    name: str
    root_dir: Path

    @property
    def train_dir(self) -> Path:
        return self.root_dir / "train"

    @property
    def val_dir(self) -> Path:
        return self.root_dir / "val"

    @property
    def test_dir(self) -> Path:
        return self.root_dir / "test"


FLOWER_DATASET = DatasetConfig(
    name="flower",
    root_dir=FLOWER_DIR,
)

ANIMAL_DATASET = DatasetConfig(
    name="animal",
    root_dir=ANIMAL_DIR,
)


@dataclass
class ExperimentConfig:
    """
    单次实验配置。

    一组 ExperimentConfig 代表一次完整实验：
    选择数据集、模型、训练轮次、batch size、损失函数等参数。
    """

    name: str
    dataset: DatasetConfig

    model_name: str = "idenet"

    batch_size_train: int = 32
    batch_size_eval: int = 64
    num_epochs: int = 2

    lr: float = 1e-3
    weight_decay: float = 1e-4

    # loss_name 当前支持：
    # "ce"：普通交叉熵
    # "label_smoothing"：带标签平滑的交叉熵
    loss_name: str = "ce"
    label_smoothing: float = 0.0

    dropout: float = 0.0
    avgdown: bool = True

    num_workers: Optional[int] = None

    # 早停设置：验证集 loss 连续若干轮不下降时停止当前实验
    early_stop: bool = True
    early_stop_ratio: float = 0.125
    min_delta: float = 1e-4


# 实验队列
EXPERIMENTS = [

    ExperimentConfig(
        name="flower_idenet_e32_bs32_ce",
        dataset=FLOWER_DATASET,
        model_name="idenet",
        num_epochs=32,
        batch_size_train=32,
        batch_size_eval=64,
        loss_name="ce",
    ),

    ExperimentConfig(
        name="flower_idenet_e64_bs32_ce",
        dataset=FLOWER_DATASET,
        model_name="idenet",
        num_epochs=64,
        batch_size_train=32,
        batch_size_eval=64,
        loss_name="ce",
    ),

    ExperimentConfig(
        name="flower_idenet_e32_bs64_ce",
        dataset=FLOWER_DATASET,
        model_name="idenet",
        num_epochs=32,
        batch_size_train=64,
        batch_size_eval=64,
        loss_name="ce",
    ),

    ExperimentConfig(
        name="flower_idenet_e32_bs32_smooth",
        dataset=FLOWER_DATASET,
        model_name="idenet",
        num_epochs=32,
        batch_size_train=32,
        batch_size_eval=64,
        loss_name="label_smoothing",
        label_smoothing=0.1,
    ),

    # 
    ExperimentConfig(
        name="animal_idenet_e32_bs32_ce",
        dataset=ANIMAL_DATASET,
        model_name="idenet",
        num_epochs=32,
        batch_size_train=32,
        batch_size_eval=64,
        loss_name="ce",
    ),

    ExperimentConfig(
        name="animal_idenet_e64_bs32_ce",
        dataset=ANIMAL_DATASET,
        model_name="idenet",
        num_epochs=64,
        batch_size_train=32,
        batch_size_eval=64,
        loss_name="ce",
    ),

    ExperimentConfig(
        name="animal_idenet_e32_bs64_ce",
        dataset=ANIMAL_DATASET,
        model_name="idenet",
        num_epochs=32,
        batch_size_train=64,
        batch_size_eval=64,
        loss_name="ce",
    ),

    ExperimentConfig(
        name="animal_idenet_e32_bs32_smooth",
        dataset=ANIMAL_DATASET,
        model_name="idenet",
        num_epochs=32,
        batch_size_train=32,
        batch_size_eval=64,
        loss_name="label_smoothing",
        label_smoothing=0.1,
    ),

    # SE 
    ExperimentConfig(
        name="flower_idenet_se_e32_bs32_ce",
        dataset=FLOWER_DATASET,
        model_name="idenet_se",
        num_epochs=32,
        batch_size_train=32,
        batch_size_eval=64,
        loss_name="ce",
    ),

    ExperimentConfig(
        name="animal_idenet_se_e32_bs32_ce",
        dataset=ANIMAL_DATASET,
        model_name="idenet_se",
        num_epochs=32,
        batch_size_train=32,
        batch_size_eval=64,
        loss_name="ce",
    ),
]


HISTORY_FIELDNAMES = [
    "epoch",
    "train_loss",
    "train_acc",
    "val_loss",
    "val_acc",
    "time_sec",
]

RESULT_FIELDNAMES = [
    "experiment_name",
    "dataset_name",
    "model_name",
    "batch_size_train",
    "batch_size_eval",
    "num_epochs",
    "lr",
    "weight_decay",
    "loss_name",
    "label_smoothing",
    "dropout",
    "avgdown",
    "best_epoch",
    "best_val_acc",
    "test_loss",
    "test_acc",
    "test_precision",
    "test_recall",
    "test_f1",
    "test_hamming_loss",
    "test_kappa",
    "best_model_path",
]


# 基础工具函数

def check_dir():
    """检查训练、验证、测试目录是否存在。"""

    checked_datasets = set()

    for config in EXPERIMENTS:
        dataset = config.dataset

        if dataset.name in checked_datasets:
            continue

        for path in [dataset.root_dir, dataset.train_dir, dataset.val_dir, dataset.test_dir]:
            if not path.exists():
                raise FileNotFoundError(f"{path} not found")

        checked_datasets.add(dataset.name)


def set_seed(seed: int) -> None:
    """设置随机种子，保证实验尽量可复现。"""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """优先使用 GPU，没有 GPU 时使用 CPU。"""

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_num_workers(device: torch.device, config: ExperimentConfig):
    """
    决定 DataLoader 的 num_workers。

    config.num_workers 为 None 时自动设置。
    如果想手动控制，可以在 ExperimentConfig 中设置 num_workers=0/2/4。
    """

    if config.num_workers is not None:
        return config.num_workers

    return 8 if device.type == "cuda" else 0


def get_experiment_files(config: ExperimentConfig):
    """
    根据实验名称生成本次实验的输出文件路径。

    每个实验都有自己的 history 和 test_result 文件。
    模型权重统一保存到 experiment_results/models。
    """

    history_file = CSV_DIR / f"{config.name}_history.csv"
    test_result_file = CSV_DIR / f"{config.name}_test_result.csv"

    return history_file, test_result_file


def init_history_file(history_file: Path):
    """每次实验开始时清空并写入 history 文件表头。"""

    with history_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDNAMES)
        writer.writeheader()


def append_history(history_file: Path, epoch_result: dict):
    """每个 epoch 结束后追加一行训练和验证结果。"""

    with history_file.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDNAMES)
        writer.writerow(epoch_result)


def init_summary_file():
    """重新创建实验汇总文件。"""

    with SUMMARY_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDNAMES)
        writer.writeheader()


def save_result(result_file: Path, result: dict):
    """保存某一次实验的最终测试结果。"""

    with result_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDNAMES)
        writer.writeheader()
        writer.writerow(result)


def append_summary(result: dict):
    """把当前实验结果追加到总汇总文件中。"""

    with SUMMARY_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDNAMES)
        writer.writerow(result)


# 数据集与 DataLoader

def build_transforms() -> Tuple[v2.Compose, v2.Compose]:
    """构建训练集、验证集和测试集的图像预处理流程。"""

    train_transform = v2.Compose([
        v2.Resize(256),                                        # 先将图像短边缩放到 256
        v2.RandomResizedCrop(size=(224, 224), antialias=True), # 训练集随机裁剪到 224x224
        v2.RandomHorizontalFlip(p=0.5),                        # 训练集随机水平翻转
        v2.ColorJitter(brightness=0.3, contrast=0.3, hue=0.1), # 训练集颜色扰动
        v2.ToImage(),                                          # 转为 torchvision 图像张量
        v2.ToDtype(torch.float32, scale=True),                 # 转 float32，并缩放到 [0, 1]
        v2.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    eval_transform = v2.Compose([
        v2.Resize(256),
        v2.CenterCrop(size=(224, 224)),                        # 验证/测试使用中心裁剪
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return train_transform, eval_transform


def build_dataloaders(
    device: torch.device,
    config: ExperimentConfig,
) -> tuple[
    datasets.ImageFolder,
    datasets.ImageFolder,
    datasets.ImageFolder,
    DataLoader,
    DataLoader,
    DataLoader,
]:
    """构建 train、val、test 数据集和 DataLoader。"""

    train_transform, eval_transform = build_transforms()

    train_dataset = datasets.ImageFolder(
        root=config.dataset.train_dir,
        transform=train_transform,
    )

    val_dataset = datasets.ImageFolder(
        root=config.dataset.val_dir,
        transform=eval_transform,
    )

    test_dataset = datasets.ImageFolder(
        root=config.dataset.test_dir,
        transform=eval_transform,
    )

    num_workers = get_num_workers(device, config)
    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=config.batch_size_train,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        # new
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,
    )

    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=config.batch_size_eval,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        # new
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,
    )

    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=config.batch_size_eval,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        # new
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,
    )

    return train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader


# 模型、损失函数、评价指标

def build_model(num_classes: int, device: torch.device, config: ExperimentConfig):
    """根据实验配置构建分类模型。"""

    if config.model_name == "idenet":
        backbone = IdeNet(avgdown=config.avgdown)

        model = ImageClassifier(
            backbone=backbone,
            feature_dim=512,
            num_classes=num_classes,
            dropout=config.dropout,
        ).to(device)

        return model

    if config.model_name == "idenet_se":
        backbone = IdeNetSE(avgdown=config.avgdown)

        model = ImageClassifier(
            backbone=backbone,
            feature_dim=512,
            num_classes=num_classes,
            dropout=config.dropout,
        ).to(device)

        return model

    raise ValueError(f"未知模型名称: {config.model_name}")


def build_criterion(config: ExperimentConfig):
    """根据实验配置构建损失函数。"""

    if config.loss_name == "ce":
        return nn.CrossEntropyLoss()

    if config.loss_name == "label_smoothing":
        return nn.CrossEntropyLoss(
            label_smoothing=config.label_smoothing,
        )

    raise ValueError(f"未知损失函数: {config.loss_name}")


def eval_metrics(labels: list, preds: list):
    """
    计算多分类评价指标。

    labels 和 preds 是完整测试集上的真实标签与预测标签。
    这里统一使用 macro 平均，便于不同类别之间公平比较。
    """

    return {
        "precision": precision_score(
            labels,
            preds,
            average="macro",
            zero_division=0,
        ),
        "recall": recall_score(
            labels,
            preds,
            average="macro",
            zero_division=0,
        ),
        "f1": f1_score(
            labels,
            preds,
            average="macro",
            zero_division=0,
        ),
        "hamming_loss": hamming_loss(labels, preds),
        "kappa": cohen_kappa_score(labels, preds),
    }


# 训练、验证、测试函数

def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, num_epochs):
    """训练一个 epoch，返回 train_loss 和 train_acc。"""

    model.train()

    train_loss_sum = 0.0
    train_correct_sum = 0
    train_total = 0

    train_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}")

    for images, labels in train_bar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        batch_size = images.size(0)

        train_loss_sum += loss.item() * batch_size

        preds = outputs.argmax(dim=1)
        train_correct_sum += (preds == labels).sum().item()
        train_total += batch_size

        train_bar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc": f"{train_correct_sum / train_total:.4f}",
        })

    train_loss = train_loss_sum / train_total
    train_acc = train_correct_sum / train_total

    return train_loss, train_acc


def validate_one_epoch(model, val_loader, criterion, device, epoch, num_epochs):
    """验证一个 epoch，返回 val_loss 和 val_acc。"""

    model.eval()

    val_loss_sum = 0.0
    val_correct_sum = 0
    val_total = 0

    with torch.no_grad():
        val_bar = tqdm(val_loader, desc=f"Val Epoch {epoch + 1}/{num_epochs}")

        for images, labels in val_bar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            batch_size = images.size(0)

            val_loss_sum += loss.item() * batch_size

            preds = outputs.argmax(dim=1)
            val_correct_sum += (preds == labels).sum().item()
            val_total += batch_size

            val_bar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{val_correct_sum / val_total:.4f}",
            })

    val_loss = val_loss_sum / val_total
    val_acc = val_correct_sum / val_total

    return val_loss, val_acc


def test_model(model, test_loader, criterion, device):
    """在测试集上评估模型，返回 test_loss、test_acc 和多种评价指标。"""

    model.eval()

    test_loss_sum = 0.0
    test_correct_sum = 0
    test_total = 0

    test_preds_all = []
    test_labels_all = []

    with torch.no_grad():
        test_bar = tqdm(test_loader, desc="Test")

        for images, labels in test_bar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            batch_size = images.size(0)

            test_loss_sum += loss.item() * batch_size

            preds = outputs.argmax(dim=1)
            test_correct_sum += (preds == labels).sum().item()
            test_total += batch_size

            # 收集整个测试集的预测和真实标签，最后统一计算 precision / recall / F1 等指标
            test_preds_all.extend(preds.cpu().numpy().tolist())
            test_labels_all.extend(labels.cpu().numpy().tolist())

            test_bar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{test_correct_sum / test_total:.4f}",
            })

    test_loss = test_loss_sum / test_total
    test_acc = test_correct_sum / test_total

    test_metrics = eval_metrics(
        labels=test_labels_all,
        preds=test_preds_all,
    )

    return test_loss, test_acc, test_metrics



# 单次实验主流程

def run_experiment(config, device):
    """运行一组完整实验：训练、验证、保存最佳模型并测试。"""

    print("开始实验:", config.name)

    # 每组实验重新设置随机种子，让不同配置尽量从同样的随机状态开始
    set_seed(SEED)

    history_file, test_result_file = get_experiment_files(config)
    init_history_file(history_file)

    train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader = build_dataloaders(
        device=device,
        config=config,
    )

    num_classes = len(train_dataset.classes)

    print("数据集:", config.dataset.name)
    print("数据集目录:", config.dataset.root_dir)
    print("模型:", config.model_name)
    print("设备:", device)
    print("类别数量:", num_classes)
    print("类别名称:", train_dataset.classes)
    print("训练集数量:", len(train_dataset))
    print("验证集数量:", len(val_dataset))
    print("测试集数量:", len(test_dataset))
    print("训练 batch_size:", config.batch_size_train)
    print("评估 batch_size:", config.batch_size_eval)
    print("训练轮次:", config.num_epochs)
    print("损失函数:", config.loss_name)

    model = build_model(
        num_classes=num_classes,
        device=device,
        config=config,
    )

    criterion = build_criterion(config)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    best_val_acc = 0.0
    best_epoch = 0
    best_model_path = None

    best_val_loss = float("inf")
    no_improve_epochs = 0
    early_stop_patience = max(1, int(config.num_epochs * config.early_stop_ratio) + 1)

    print(
        f": enabled={config.early_stop}, "
        f"patience={early_stop_patience}, "
        f"min_delta={config.min_delta}"
    )


    for epoch in range(config.num_epochs):
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            num_epochs=config.num_epochs,
        )

        val_loss, val_acc = validate_one_epoch(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            epoch=epoch,
            num_epochs=config.num_epochs,
        )

        elapsed_time = time.time() - start_time

        epoch_result = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "time_sec": elapsed_time,
        }

        append_history(history_file, epoch_result)

        print(
            f"Epoch {epoch + 1}/{config.num_epochs}, "
            f"Train Loss: {train_loss:.4f}, "
            f"Train Acc: {train_acc:.4f}, "
            f"Val Loss: {val_loss:.4f}, "
            f"Val Acc: {val_acc:.4f}, "
            f"Time: {elapsed_time:.2f}s"
        )

        # 
        if val_acc > best_val_acc or best_model_path is None:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_model_path = MODEL_DIR / f"{config.name}_best_epoch_{best_epoch}.pth"

            torch.save(
                model.state_dict(),
                best_model_path,
            )

            print(
                f"Model saved at epoch {best_epoch} "
                f"with best validation accuracy: {best_val_acc:.4f}"
            )

        # 早停逻辑：验证集 loss 连续 patience 轮没有下降，则停止当前实验
        if val_loss < best_val_loss - config.min_delta:
            best_val_loss = val_loss
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        print(
            f"EarlyStop monitor: best_val_loss={best_val_loss:.4f}, "
            f"current_val_loss={val_loss:.4f}, "
            f"no_improve={no_improve_epochs}/{early_stop_patience}"
        )

        if config.early_stop and no_improve_epochs >= early_stop_patience:
            print(
                f"Early stopping triggered at epoch {epoch + 1}. "
                f"Validation loss has not improved for "
                f"{no_improve_epochs} consecutive epochs."
            )
            break

    print("训练完成:", config.name)
    print("最佳验证准确率:", best_val_acc)

    if best_model_path is None:
        print("没有保存最佳模型，跳过测试集评估。")
        return

    # 用验证集上表现最好的权重做最终测试
    model.load_state_dict(
        torch.load(best_model_path, map_location=device)
    )

    test_loss, test_acc, test_metrics = test_model(
        model=model,
        test_loader=test_loader,
        criterion=criterion,
        device=device,
    )

    result = {
        "experiment_name": config.name,
        "dataset_name": config.dataset.name,
        "model_name": config.model_name,
        "batch_size_train": config.batch_size_train,
        "batch_size_eval": config.batch_size_eval,
        "num_epochs": config.num_epochs,
        "lr": config.lr,
        "weight_decay": config.weight_decay,
        "loss_name": config.loss_name,
        "label_smoothing": config.label_smoothing,
        "dropout": config.dropout,
        "avgdown": config.avgdown,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "test_f1": test_metrics["f1"],
        "test_hamming_loss": test_metrics["hamming_loss"],
        "test_kappa": test_metrics["kappa"],
        "best_model_path": str(best_model_path),
    }

    save_result(test_result_file, result)
    append_summary(result)

    print("最佳模型路径:", best_model_path)
    print(f"测试集 Loss: {test_loss:.4f}")
    print(f"测试集 Acc: {test_acc:.4f}")
    print(f"测试集 Precision: {test_metrics['precision']:.4f}")
    print(f"测试集 Recall: {test_metrics['recall']:.4f}")
    print(f"测试集 F1: {test_metrics['f1']:.4f}")
    print(f"测试集 Hamming Loss: {test_metrics['hamming_loss']:.4f}")
    print(f"测试集 Kappa: {test_metrics['kappa']:.4f}")
    print("训练历史文件:", history_file)
    print("测试结果文件:", test_result_file)


# 多实验入口

def main():

    check_dir()

    device = get_device()

    init_summary_file()

    for config in EXPERIMENTS:
        run_experiment(
            config=config,
            device=device,
        )

        # 连续跑多组实验时，释放 PyTorch 的缓存显存
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("全部实验完成，实验汇总文件:", SUMMARY_FILE)



if __name__ == "__main__":
    main()



