import torch
import torch.nn as nn
import math
from typing import Union, List


def conv_3x3_bn(inp: int, oup: int, stride: int) -> nn.Sequential:
    """
    标准卷积 + 批归一化 + ReLU6 激活函数块
    
    参数:
        inp: 输入通道数 (Input Channels)
        oup: 输出通道数 (Output Channels)
        stride: 卷积步长 (Stride)
    返回:
        nn.Sequential 容器对象
    """
    return nn.Sequential(
        nn.Conv2d(
            in_channels=inp, 
            out_channels=oup, 
            kernel_size=3, 
            stride=stride,
            padding=1,
            bias=False),
        nn.BatchNorm2d(num_features=oup),
        nn.ReLU6(inplace=True)
    )


def conv_1x1_bn(inp: int, oup: int) -> nn.Sequential:
    """
    1x1 卷积 + 批归一化 + ReLU6 激活函数块

    参数:
        inp: 输入通道数 (Input Channels)
        oup: 输出通道数 (Output Channels)
    返回: 
        nn.Sequential 容器对象
    """
    return nn.Sequential(
        nn.Conv2d(
            in_channels=inp,
            out_channels=oup,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False),
        nn.BatchNorm2d(num_features=oup),
        nn.ReLU6(inplace=True)
    )


def conv_dw_bn(inp: int, oup: int, stride: int, expand_ratio: Union[int, float]) -> nn.Sequential:
    """
    深度可分离卷积 + 批归一化 + ReLU6 激活函数块

    参数:
        inp: 输入通道数 (Input Channels)
        oup: 输出通道数 (Output Channels)
        stride: 卷积步长 (Stride)
        expand_ratio: 扩展比例 (Expansion Ratio)
    返回:    
        nn.Sequential 容器对象
    """
    hidden_dim: int = round(inp * expand_ratio)
    layers: List[nn.Module] = []

    if expand_ratio != 1:
        layers.extend([
            nn.Conv2d(
                in_channels=inp, 
                out_channels=hidden_dim, 
                kernel_size=1, 
                stride=1, 
                padding=0, 
                bias=False),
            nn.BatchNorm2d(num_features=hidden_dim),    # 批归一化
            nn.ReLU6(inplace=True)
        ])

    layers.extend([
        # Depthwise Convolution
        nn.Conv2d(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=hidden_dim,
            bias=False
        ),
        nn.BatchNorm2d(num_features=hidden_dim),
        nn.ReLU6(inplace=True),

        # Pointwise-Linear Convolution
        nn.Conv2d(
            in_channels=hidden_dim,
            out_channels=oup,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        ),
        nn.BatchNorm2d(num_features=oup)
    ])

    return nn.Sequential(*layers)


class InvertedResidual(nn.Module):
    def __init__(
            self,
            inp: int,
            oup: int,
            stride: int,
            expand_ratio: Union[int, float],
            downsample: nn.Module = None):
        """
        倒残差结构块 (Inverted Residual Block)
        
        参数:
            inp: 输入特征图的通道数 (Input Channels)
            oup: 输出特征图的通道数 (Output Channels)
            stride: 卷积步长，只能为 1 或 2 (Stride)
            expand_ratio: 逆向残差内部深度卷积的通道扩张倍数 (Expansion Ratio)
            downsample: 间接映射残差连接所采用的下采样模块 (Shortcut Downsample Layer)
        """
        super(InvertedResidual, self).__init__()
        self.stride: int = stride
        assert stride in [1, 2]

        self.downsample: nn.Module = downsample
        # 当步长为 1 且输入通道数等于输出通道数时，直接使用残差短路连接 (Shortcut)
        self.use_res_connect: bool = self.stride == 1 and inp == oup

        self.conv: nn.Sequential = conv_dw_bn(inp, oup, stride, expand_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播计算流
        """
        # 直接残差映射连接
        if self.use_res_connect:
            return x + self.conv(x)
        
        if self.downsample is not None:
            return self.downsample(x) + self.conv(x)
        
        return self.conv(x)
    

def make_layer(
        in_channels: int,
        out_channels: int,
        num_times: int,
        expand_ratio: Union[int, float],
        avgdown: bool = True
) -> nn.Sequential:
    """
    根据给定的块重复次数，串联构建具有独立维度的特征反演层级模块
    
    参数:
        in_channels: 该大层的初始输入通道数 (Input Channels)
        out_channels: 该大层最终期望输出的通道数 (Output Channels)
        num_times: 当前大层级内部串联倒残差块的总物理个数 (Number of Blocks)
        expand_ratio: 通道逆向扩张的放大系数 (Expansion Ratio)
        avgdown: 是否开启基于均值池化的无损下采样自适应短路机制 (Use Average Pooling Downsample)
    返回:
        封装了多个倒残差块的 nn.Sequential 容器
    """
    layers: List[nn.Module] = []

    if num_times <= 0:
        return nn.Sequential()
    
    layers: List[nn.Module] = []

    downsample: Union[nn.Module, None] = None
    if avgdown:
        downsample = nn.Sequential(
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(num_features=in_channels),
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
                stride=1, 
                padding=0,
                bias=False)
        )

    layers.append(
        InvertedResidual(
            inp=in_channels,
            oup=out_channels,
            stride=2,
            expand_ratio=expand_ratio,
            downsample=downsample,
        )
    )

    in_channels = out_channels

    for _ in range(1, num_times):
        layers.append(
            InvertedResidual(
                inp=in_channels,
                oup=out_channels,
                stride=1,
                expand_ratio=expand_ratio,
                downsample=None,
            )
        )

    return nn.Sequential(*layers)


class IdeNet(nn.Module):
    def __init__(self, avgdown: bool = True):
        """
        自定义轻量级骨干主网络结构 IdeNet
        
        参数:
            avgdown: 是否开启特征反演层下采样位置的池化残差短路路径
        """
        super(IdeNet, self).__init__()

        self.conv1: nn.Sequential = conv_3x3_bn(3, 32, stride=2)

        self.layer1: nn.Sequential = make_layer(
            in_channels=32,
            out_channels=64,
            num_times=4,
            expand_ratio=2,
            avgdown=avgdown
        )

        self.conv_dw: nn.Sequential = conv_dw_bn(64, 256, stride=2, expand_ratio=1)
        self.layer2: nn.Sequential = make_layer(
            in_channels=64,
            out_channels=128,
            num_times=3,
            expand_ratio=3,
            avgdown=avgdown
        )

        self.max_pool: nn.MaxPool2d = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer3: nn.Sequential = make_layer(
            in_channels=128,
            out_channels=256,
            num_times=4,
            expand_ratio=3,
            avgdown=avgdown
        )

        self.conv1x1: nn.Sequential = conv_1x1_bn(512, 256)

        self.layer4: nn.Sequential = make_layer(
            in_channels=256,
            out_channels=512,
            num_times=2,
            expand_ratio=2,
            avgdown=avgdown
        )

        self.linear: nn.Linear = nn.Linear(in_features=512, out_features=512)

        self.avgpool: nn.AdaptiveAvgPool2d = nn.AdaptiveAvgPool2d(output_size=(1, 1))

        # 初始化
        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        网络骨干的前向特征提取计算流
        
        参数:
            x: 输入的多批次图像张量
        返回:
            512 维的高阶紧凑抽象特征向量
        """
        x1: torch.Tensor = self.conv1(x)                                                    # Size: (Batch, 32, 112, 112)

        x_layer1: torch.Tensor = self.layer1(x1)                                            # Size: (Batch, 64, 56, 56)

        branch_features: torch.Tensor = self.max_pool(self.conv_dw(x_layer1))               # Size: (Batch, 256, 14, 14)

        x_layer2: torch.Tensor = self.layer2(x_layer1)                                      # Size: (Batch, 128, 28, 28)
        x_layer3: torch.Tensor = self.layer3(x_layer2)                                      # Size: (Batch, 256, 14, 14)

        merged_features: torch.tensor = torch.cat([branch_features, x_layer3], dim=1)       # Size: (Batch, 512, 14, 14)

        fused_features: torch.Tensor = self.conv1x1(merged_features)                        # Size: (Batch, 256, 14, 14)

        pooled_features: torch.Tensor = self.avgpool(self.layer4(fused_features))           # Size: (Batch, 512, 7, 7), (Batch, 512, 1, 1)
        flattened_features: torch.Tensor = pooled_features.view(-1, 512)                    # Size: (Batch, 512)
        x_linear: torch.Tensor = self.linear(flattened_features)                            # Size: (Batch, 512)
        return x_linear

    
    def _initialize_weights(self) -> None:
        """
        初始化各个神经层参数权重
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                m.bias.data.zero_()



    
class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        """
        SE 通道注意力模块。

        作用:
            根据输入特征图的全局信息，为每个通道生成一个权重。
            重要通道权重大，不重要通道权重小。

        参数:
            channels: 输入特征图的通道数
            reduction: 通道压缩比例，用于控制 SE 模块的参数量
        """
        super(SEBlock, self).__init__()

        hidden_channels = max(channels // reduction, 1)

        # 全局平均池化，将每个通道压缩成一个数
        self.avgpool = nn.AdaptiveAvgPool2d(output_size=1)

        # 用两个 1x1 卷积学习每个通道的重要性
        self.fc = nn.Sequential(
            nn.Conv2d(
                in_channels=channels,
                out_channels=hidden_channels,
                kernel_size=1,
                bias=True,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                in_channels=hidden_channels,
                out_channels=channels,
                kernel_size=1,
                bias=True,
            ),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播。

        参数:
            x: 输入特征图，形状为 (Batch, Channels, Height, Width)

        返回:
            通道加权后的特征图，形状不变
        """
        weight = self.avgpool(x)     # (B, C, H, W) -> (B, C, 1, 1)
        weight = self.fc(weight)     # (B, C, 1, 1) -> (B, C, 1, 1)
        return x * weight


class IdeNetSE(IdeNet):
    def __init__(
            self,
            avgdown: bool = True,
            se_reduction: int = 16):
        """
        IdeNet-SE。

        在原 IdeNet 的双分支融合后加入 SE 通道注意力模块。
        其余网络结构保持不变。

        参数:
            avgdown: 是否开启下采样位置的池化残差短路路径
            se_reduction: SE 模块的通道压缩比例
        """
        super(IdeNetSE, self).__init__(avgdown=avgdown)

        # 原 IdeNet 在 concat 后会经过 conv1x1，输出 256 通道特征。
        # 因此 SE 模块放在 conv1x1 后，作用在 256 个融合通道上。
        self.se = SEBlock(
            channels=256,
            reduction=se_reduction,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        网络骨干的前向特征提取计算流。

        与原 IdeNet 的区别:
            merged_features -> conv1x1 -> SEBlock -> layer4
        """
        x1: torch.Tensor = self.conv1(x)                                      # (Batch, 32, 112, 112)

        x_layer1: torch.Tensor = self.layer1(x1)                              # (Batch, 64, 56, 56)

        branch_features: torch.Tensor = self.max_pool(
            self.conv_dw(x_layer1)
        )                                                                     # (Batch, 256, 14, 14)

        x_layer2: torch.Tensor = self.layer2(x_layer1)                        # (Batch, 128, 28, 28)
        x_layer3: torch.Tensor = self.layer3(x_layer2)                        # (Batch, 256, 14, 14)

        merged_features: torch.Tensor = torch.cat(
            [branch_features, x_layer3],
            dim=1,
        )                                                                     # (Batch, 512, 14, 14)

        fused_features: torch.Tensor = self.conv1x1(merged_features)          # (Batch, 256, 14, 14)

        # SE 通道注意力：让网络自动学习融合后哪些通道更重要
        fused_features: torch.Tensor = self.se(fused_features)                # (Batch, 256, 14, 14)

        pooled_features: torch.Tensor = self.avgpool(
            self.layer4(fused_features)
        )                                                                     # (Batch, 512, 1, 1)

        flattened_features: torch.Tensor = pooled_features.view(-1, 512)      # (Batch, 512)

        x_linear: torch.Tensor = self.linear(flattened_features)              # (Batch, 512)

        return x_linear





