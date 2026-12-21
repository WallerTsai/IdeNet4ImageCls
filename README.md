# 图像分类实验

本项目用于完成花卉数据集和动物数据集上的图像分类实验，包括数据集划分、自定义模型训练、经典模型迁移学习、模型结构可视化，以及参数量和 FLOPs 统计。

## 目录说明

```text
.
├── flower_images/              # 花卉原始数据集
├── animal_images/              # 动物原始数据集
├── flower/                     # 花卉划分后的 train/val/test 数据集
├── animal/                     # 动物划分后的 train/val/test 数据集
├── experiment_results/
│   ├── csv/                    # 训练历史、测试结果、实验汇总表
│   ├── models/                 # 训练过程中保存的模型权重
│   └── logs/                   # 终端输出记录
├── model_artifacts/
│   ├── model_graph/            # torchview 生成的模型结构图
│   └── model_profile/          # 参数量和 FLOPs 统计表
├── script/
│   ├── profile_model.py        # 统计 IdeNet 和 IdeNetSE 的参数量/FLOPs
│   ├── torchinfo_view.py       # 用 torchinfo 查看两个模型结构
│   └── torchview_view.py       # 用 torchview 生成两个模型结构图
├── a01_preprocess.py           # 使用 splitfolders 划分数据集
├── a02_train_baseline.py       # 自定义模型训练与对比实验
├── a03_train_resnet.py         # ResNet18 direct / fine-tune 实验
├── model.py                    # IdeNet、IdeNetSE 等模型结构
├── classifier.py               # 分类头封装
├── translate.py                # 动物类别中英文名称对应
└── requirements.txt            # Python 依赖
```

## 环境安装

### Conda

```powershell
conda create -n image_cls python=3.11
conda activate image_cls
pip install -r requirements.txt
```

如果需要 GPU 版本的 PyTorch，可以根据自己的 CUDA 版本到 PyTorch 官网选择对应安装命令，再安装其余依赖。

### uv

```powershell
uv venv .venv
.\.venv\Scripts\activate
uv pip install -r requirements.txt
```

## 常用运行命令

注意：`script` 目录下的脚本建议使用模块方式运行，命令格式参考：

```powershell
python -m script.profile_model
```

数据集划分：

```powershell
python a01_preprocess.py
```

训练自定义模型：

```powershell
python a02_train_baseline.py
```

运行 ResNet18 direct / fine-tune 实验：

```powershell
python a03_train_resnet.py
```

统计两个自定义模型的参数量和 FLOPs：

```powershell
python -m script.profile_model
```

查看两个自定义模型的 torchinfo 结构表：

```powershell
python -m script.torchinfo_view
```

生成两个自定义模型的 torchview 结构图：

```powershell
python -m script.torchview_view
```

如果 `torchview` 生成图片时报 Graphviz 相关错误，需要额外安装 Graphviz，并确保 `dot` 命令已经加入系统环境变量。
