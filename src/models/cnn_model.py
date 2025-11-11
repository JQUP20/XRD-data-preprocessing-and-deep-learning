"""
CNN模型架构

用于XRD图谱特征提取和分类的卷积神经网络
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class XRDCNN(nn.Module):
    """XRD图谱分类的卷积神经网络"""

    def __init__(self, num_classes: int = 3, input_size: int = 1000,
                 dropout_rate: float = 0.5):
        """
        初始化CNN模型

        Args:
            num_classes: 分类类别数
            input_size: 输入数据点数
            dropout_rate: Dropout比率
        """
        super(XRDCNN, self).__init__()

        self.num_classes = num_classes
        self.input_size = input_size

        # 卷积层1
        self.conv1 = nn.Conv1d(
            in_channels=1,
            out_channels=32,
            kernel_size=11,
            stride=1,
            padding=5
        )
        self.bn1 = nn.BatchNorm1d(32)

        # 卷积层2
        self.conv2 = nn.Conv1d(
            in_channels=32,
            out_channels=64,
            kernel_size=9,
            stride=1,
            padding=4
        )
        self.bn2 = nn.BatchNorm1d(64)

        # 卷积层3
        self.conv3 = nn.Conv1d(
            in_channels=64,
            out_channels=128,
            kernel_size=7,
            stride=1,
            padding=3
        )
        self.bn3 = nn.BatchNorm1d(128)

        # 最大池化层
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

        # Dropout层
        self.dropout = nn.Dropout(dropout_rate)

        # 计算全连接层的输入大小
        # 经过3次池化后的大小
        conv_output_size = input_size // (2 ** 3)  # 除以8
        fc_input_size = 128 * conv_output_size

        # 全连接层
        self.fc1 = nn.Linear(fc_input_size, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量，形状为 (batch_size, 1, input_size)

        Returns:
            输出张量，形状为 (batch_size, num_classes)
        """
        # 卷积块1
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool(x)

        # 卷积块2
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool(x)

        # 卷积块3
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.pool(x)

        # 展平
        x = x.view(x.size(0), -1)

        # 全连接层
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.fc2(x)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.fc3(x)

        return x

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        提取特征（用于混合模型）

        Args:
            x: 输入张量，形状为 (batch_size, 1, input_size)

        Returns:
            特征张量，形状为 (batch_size, 128)
        """
        # 卷积块1
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool(x)

        # 卷积块2
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool(x)

        # 卷积块3
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.pool(x)

        # 展平
        x = x.view(x.size(0), -1)

        # 第一个全连接层
        x = self.fc1(x)
        x = F.relu(x)

        # 第二个全连接层（特征）
        x = self.fc2(x)
        x = F.relu(x)

        return x


class ResidualBlock(nn.Module):
    """残差块"""

    def __init__(self, in_channels: int, out_channels: int):
        """
        初始化残差块

        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
        """
        super(ResidualBlock, self).__init__()

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(out_channels)

        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=7, padding=3)
        self.bn2 = nn.BatchNorm1d(out_channels)

        # 如果输入输出通道数不同，使用1x1卷积调整维度
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += self.shortcut(residual)
        out = F.relu(out)

        return out


class XRDResNet(nn.Module):
    """基于残差网络的XRD分类模型"""

    def __init__(self, num_classes: int = 3, input_size: int = 1000,
                 dropout_rate: float = 0.5):
        """
        初始化ResNet模型

        Args:
            num_classes: 分类类别数
            input_size: 输入数据点数
            dropout_rate: Dropout比率
        """
        super(XRDResNet, self).__init__()

        self.num_classes = num_classes
        self.input_size = input_size

        # 初始卷积层
        self.conv1 = nn.Conv1d(1, 64, kernel_size=15, stride=2, padding=7)
        self.bn1 = nn.BatchNorm1d(64)
        self.pool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        # 残差块
        self.layer1 = self._make_layer(64, 64, 2)
        self.layer2 = self._make_layer(64, 128, 2)
        self.layer3 = self._make_layer(128, 256, 2)

        # 全局平均池化
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

        # Dropout
        self.dropout = nn.Dropout(dropout_rate)

        # 全连接层
        self.fc = nn.Linear(256, num_classes)

    def _make_layer(self, in_channels: int, out_channels: int,
                    num_blocks: int) -> nn.Sequential:
        """创建残差层"""
        layers = []
        layers.append(ResidualBlock(in_channels, out_channels))
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)

        x = self.dropout(x)
        x = self.fc(x)

        return x

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """提取特征（用于混合模型）"""
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)

        return x


def count_parameters(model: nn.Module) -> int:
    """
    计算模型的参数数量

    Args:
        model: PyTorch模型

    Returns:
        可训练参数总数
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    # 测试模型
    print("Testing XRDCNN model...")
    model = XRDCNN(num_classes=3, input_size=1000)
    x = torch.randn(16, 1, 1000)
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Number of parameters: {count_parameters(model):,}")

    print("\nTesting XRDResNet model...")
    model_resnet = XRDResNet(num_classes=3, input_size=1000)
    output_resnet = model_resnet(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output_resnet.shape}")
    print(f"Number of parameters: {count_parameters(model_resnet):,}")
