import os
import time
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    cohen_kappa_score,
    hamming_loss,
)
from torchvision.models import resnet18, ResNet18_Weights

from a02_train_baseline import (
    SEED,
    FLOWER_DATASET,
    ANIMAL_DATASET,
    CSV_DIR,
    MODEL_DIR,
    set_seed,
    get_device,
    build_dataloaders,
    build_criterion,
    train_one_epoch,
    validate_one_epoch,
    test_model,
    init_history_file,
    append_history,
    save_result,
    append_summary,
)


torch.set_num_threads(os.cpu_count() or 8)

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


@dataclass
class ResNetConfig:
    name: str
    dataset: object

    model_name: str = "resnet18"
    mode: str = "direct"

    batch_size_train: int = 32
    batch_size_eval: int = 64
    num_epochs: int = 0

    lr: float = 1e-3
    weight_decay: float = 1e-4

    loss_name: str = "ce"
    label_smoothing: float = 0.0

    dropout: float = 0.0
    avgdown: str = "NA"

    num_workers: Optional[int] = None


RESNET_EXPERIMENTS = [
    ResNetConfig(
        name="flower_resnet18_direct_test",
        dataset=FLOWER_DATASET,
        model_name="resnet18_direct",
        mode="direct",
        batch_size_eval=64,
        num_epochs=0,
        lr=0.0,
        weight_decay=0.0,
    ),
    ResNetConfig(
        name="animal_resnet18_direct_test",
        dataset=ANIMAL_DATASET,
        model_name="resnet18_direct",
        mode="direct",
        batch_size_eval=64,
        num_epochs=0,
        lr=0.0,
        weight_decay=0.0,
    ),
    ResNetConfig(
        name="animal_resnet18_finetune_e32_bs32_ce",
        dataset=ANIMAL_DATASET,
        model_name="resnet18_finetune",
        mode="finetune",
        batch_size_train=32,
        batch_size_eval=64,
        num_epochs=32,
        lr=1e-3,
        weight_decay=1e-4,
        loss_name="ce",
    ),
]


def build_resnet18(
    num_classes: int,
    device: torch.device,
    replace_fc: bool,
):
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)

    if replace_fc:
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    model = model.to(device)

    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    return model, weights


def get_target_keyword_map(dataset_name):
    flower_keywords = {
        "lilly": ["lily", "lilium"],
        "lotus": ["lotus"],
        "orchid": ["orchid"],
        "sunflower": ["sunflower"],
        "tulip": ["tulip"],
    }

    animal_keywords = {
        "cane": [
            "dog",
            "hound",
            "terrier",
            "retriever",
            "shepherd",
            "spaniel",
            "collie",
            "poodle",
            "chihuahua",
            "boxer",
            "beagle",
            "pug",
            "malamute",
            "husky",
            "samoyed",
            "dalmatian",
            "mastiff",
            "rottweiler",
            "doberman",
            "schnauzer",
            "setter",
            "corgi",
            "dachshund",
            "papillon",
            "pekinese",
            "basenji",
            "newfoundland",
            "pyrenees",
            "leonberg",
            "keeshond",
            "brabancon",
        ],
        "cavallo": [
            "horse",
            "sorrel",
            "pony",
        ],
        "elefante": [
            "elephant",
            "african elephant",
            "indian elephant",
        ],
        "farfalla": [
            "butterfly",
            "monarch",
            "ringlet",
            "sulphur butterfly",
            "lycaenid",
            "admiral",
            "cabbage butterfly",
        ],
        "gallina": [
            "hen",
            "cock",
            "chicken",
            "rooster",
        ],
        "gatto": [
            "cat",
            "tabby",
            "tiger cat",
            "persian cat",
            "siamese cat",
            "egyptian cat",
        ],
        "mucca": [
            "cow",
            "ox",
            "bull",
            "bison",
            "water buffalo",
        ],
        "pecora": [
            "sheep",
            "ram",
            "ewe",
            "bighorn",
        ],
        "ragno": [
            "spider",
            "tarantula",
            "wolf spider",
            "garden spider",
            "black widow",
        ],
        "scoiattolo": [
            "squirrel",
            "fox squirrel",
            "marmot",
        ],
    }

    if dataset_name.lower() == "flower":
        return flower_keywords

    return animal_keywords


def map_imagenet_to_target(
    top5_indices,
    imagenet_classes,
    target_classes,
    dataset_name,
):
    class_to_idx = {name.lower(): idx for idx, name in enumerate(target_classes)}
    keyword_map = get_target_keyword_map(dataset_name)

    for index in top5_indices:
        imagenet_name = imagenet_classes[int(index)].lower()

        for target_name, keywords in keyword_map.items():
            target_name = target_name.lower()

            if target_name in class_to_idx and any(keyword in imagenet_name for keyword in keywords):
                return class_to_idx[target_name]

    return len(target_classes)


@torch.no_grad()
def direct_test_imagenet_model(
    model,
    test_loader,
    device,
    target_classes,
    dataset_name,
    debug_top5_count=20,
):
    model.eval()

    weights = ResNet18_Weights.DEFAULT
    imagenet_classes = weights.meta["categories"]

    labels_all = []
    preds_all = []
    debug_printed = 0

    progress = tqdm(test_loader, desc=f"Direct Test {dataset_name}", ncols=100)

    for images, labels in progress:
        images = images.to(device, non_blocking=True)

        if device.type == "cuda":
            images = images.contiguous(memory_format=torch.channels_last)

        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            outputs = model(images)
            top5_indices = torch.topk(outputs, k=5, dim=1).indices.cpu().numpy()

        labels_np = labels.numpy()

        for top5, label in zip(top5_indices, labels_np):
            pred = map_imagenet_to_target(
                top5_indices=top5,
                imagenet_classes=imagenet_classes,
                target_classes=target_classes,
                dataset_name=dataset_name,
            )

            if debug_printed < debug_top5_count:
                top5_names = [imagenet_classes[int(index)] for index in top5]
                pred_name = target_classes[pred] if pred < len(target_classes) else "unknown"
                print(
                    ":",
                    target_classes[int(label)],
                    "ImageNet Top5:",
                    top5_names,
                    ":",
                    pred_name,
                )
                debug_printed += 1

            labels_all.append(int(label))
            preds_all.append(pred)

        current_acc = sum(
            int(pred == label)
            for pred, label in zip(preds_all, labels_all)
        ) / len(labels_all)

        progress.set_postfix(acc=f"{current_acc:.4f}")

    test_acc = sum(
        int(pred == label)
        for pred, label in zip(preds_all, labels_all)
    ) / len(labels_all)

    test_metrics = {
        "precision": precision_score(
            labels_all,
            preds_all,
            average="macro",
            zero_division=0,
        ),
        "recall": recall_score(
            labels_all,
            preds_all,
            average="macro",
            zero_division=0,
        ),
        "f1": f1_score(
            labels_all,
            preds_all,
            average="macro",
            zero_division=0,
        ),
        "hamming_loss": hamming_loss(labels_all, preds_all),
        "kappa": cohen_kappa_score(labels_all, preds_all),
    }

    test_loss = 0.0

    return test_loss, test_acc, test_metrics


def build_finetune_optimizer(model, config):
    backbone_params = []
    fc_params = []

    for name, param in model.named_parameters():
        if name.startswith("fc."):
            fc_params.append(param)
        else:
            backbone_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {
                "params": backbone_params,
                "lr": config.lr * 0.1,
            },
            {
                "params": fc_params,
                "lr": config.lr,
            },
        ],
        weight_decay=config.weight_decay,
    )

    return optimizer


def make_result(
    config,
    best_epoch,
    best_val_acc,
    test_loss,
    test_acc,
    test_metrics,
    best_model_path,
):
    return {
        "experiment_name": config.name,
        "dataset_name": config.dataset.name,
        "model_name": config.model_name,
        "batch_size_train": config.batch_size_train if config.mode == "finetune" else 0,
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
        "best_model_path": str(best_model_path) if best_model_path else "",
    }


def run_direct_test(config, device):
    print("开始实验:", config.name)

    set_seed(SEED)

    _, _, test_dataset, _, _, test_loader = build_dataloaders(
        device=device,
        config=config,
    )

    num_classes = len(test_dataset.classes)

    print("数据集:", config.dataset.name)
    print("模型:", config.model_name)
    print("模式:", config.mode)
    print("设备:", device)
    print("类别数量:", num_classes)
    print("类别名称:", test_dataset.classes)
    print("测试集数量:", len(test_dataset))
    print("说明: direct 模式保留 ImageNet 原始 1000 类分类头，并使用 Top-5 类别名称映射到目标类别。")

    model, _ = build_resnet18(
        num_classes=num_classes,
        device=device,
        replace_fc=False,
    )

    test_loss, test_acc, test_metrics = direct_test_imagenet_model(
        model=model,
        test_loader=test_loader,
        device=device,
        target_classes=test_dataset.classes,
        dataset_name=config.dataset.name,
    )

    result = make_result(
        config=config,
        best_epoch=0,
        best_val_acc=0.0,
        test_loss=test_loss,
        test_acc=test_acc,
        test_metrics=test_metrics,
        best_model_path="",
    )

    result_file = CSV_DIR / f"{config.name}_test_result.csv"
    save_result(result_file, result)
    append_summary(result)

    print("测试结果文件:", result_file)
    print(f"测试集 Acc: {test_acc:.4f}")
    print(f"测试集 Precision: {test_metrics['precision']:.4f}")
    print(f"测试集 Recall: {test_metrics['recall']:.4f}")
    print(f"测试集 F1: {test_metrics['f1']:.4f}")
    print(f"测试集 Hamming Loss: {test_metrics['hamming_loss']:.4f}")
    print(f"测试集 Kappa: {test_metrics['kappa']:.4f}")


def run_finetune(config, device):
    print("开始实验:", config.name)

    set_seed(SEED)

    history_file = CSV_DIR / f"{config.name}_history.csv"
    result_file = CSV_DIR / f"{config.name}_test_result.csv"

    init_history_file(history_file)

    train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader = build_dataloaders(
        device=device,
        config=config,
    )

    num_classes = len(train_dataset.classes)

    print("数据集:", config.dataset.name)
    print("模型:", config.model_name)
    print("模式:", config.mode)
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

    model, _ = build_resnet18(
        num_classes=num_classes,
        device=device,
        replace_fc=True,
    )

    criterion = build_criterion(config)

    optimizer = build_finetune_optimizer(
        model=model,
        config=config,
    )

    best_val_acc = 0.0
    best_epoch = 0
    best_model_path = None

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

        append_history(
            history_file,
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "time_sec": elapsed_time,
            },
        )

        print(
            f"Epoch {epoch + 1}/{config.num_epochs}, "
            f"Train Loss: {train_loss:.4f}, "
            f"Train Acc: {train_acc:.4f}, "
            f"Val Loss: {val_loss:.4f}, "
            f"Val Acc: {val_acc:.4f}, "
            f"Time: {elapsed_time:.2f}s"
        )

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

    model.load_state_dict(
        torch.load(best_model_path, map_location=device)
    )

    test_loss, test_acc, test_metrics = test_model(
        model=model,
        test_loader=test_loader,
        criterion=criterion,
        device=device,
    )

    result = make_result(
        config=config,
        best_epoch=best_epoch,
        best_val_acc=best_val_acc,
        test_loss=test_loss,
        test_acc=test_acc,
        test_metrics=test_metrics,
        best_model_path=best_model_path,
    )

    save_result(result_file, result)
    append_summary(result)

    print("最佳模型路径:", best_model_path)
    print("训练历史文件:", history_file)
    print("测试结果文件:", result_file)
    print(f"测试集 Loss: {test_loss:.4f}")
    print(f"测试集 Acc: {test_acc:.4f}")
    print(f"测试集 Precision: {test_metrics['precision']:.4f}")
    print(f"测试集 Recall: {test_metrics['recall']:.4f}")
    print(f"测试集 F1: {test_metrics['f1']:.4f}")
    print(f"测试集 Hamming Loss: {test_metrics['hamming_loss']:.4f}")
    print(f"测试集 Kappa: {test_metrics['kappa']:.4f}")


def main():
    device = get_device()

    for config in RESNET_EXPERIMENTS:
        if config.mode == "direct":
            run_direct_test(config, device)

        elif config.mode == "finetune":
            run_finetune(config, device)

        else:
            raise ValueError(f": {config.mode}")

        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(" ResNet ")


if __name__ == "__main__":
    main()





