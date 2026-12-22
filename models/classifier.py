import torch
import torch.nn as nn
import torch.nn.functional as F


class ImageClassifier(nn.Module):
    """
    通用图像分类模型包装器。

    作用：
        将任意特征提取网络 backbone 包装成完整分类模型。

    适用情况：
        1. backbone 输出二维特征：[batch_size, feature_dim]
        2. backbone 输出四维特征图：[batch_size, channels, height, width]

    参数:
        backbone: 特征提取网络
        feature_dim: backbone 输出特征维度
        num_classes: 分类类别数
        dropout: Dropout 概率，默认为 0.0，表示不使用 Dropout
    """

    def __init__(
        self,
        backbone: nn.Module,
        feature_dim: int,
        num_classes: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.backbone = backbone

        if dropout > 0:
            self.classifier = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(feature_dim, num_classes),
            )
        else:
            self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)

        # 如果 backbone 输出的是特征图：[B, C, H, W]
        # 则先做全局平均池化，再展平为：[B, C]
        if features.dim() == 4:
            features = F.adaptive_avg_pool2d(features, output_size=(1, 1))  # 自适应平均池化
            features = torch.flatten(features, start_dim=1)

        # 如果 backbone 输出的是：[B, C, 1, 1] 或其他高维形式
        # 也统一展平成：[B, feature_dim]
        elif features.dim() > 2:
            features = torch.flatten(features, start_dim=1)

        logits = self.classifier(features)

        return logits