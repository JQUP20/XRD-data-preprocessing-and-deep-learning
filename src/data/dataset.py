"""
PyTorch数据集类

用于XRD图谱数据的PyTorch Dataset实现
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Optional, Tuple


class XRDDataset(Dataset):
    """XRD图谱PyTorch数据集"""

    def __init__(self, spectra: np.ndarray, labels: np.ndarray,
                 transform: Optional[callable] = None):
        """
        初始化数据集

        Args:
            spectra: XRD图谱数据，形状为 (n_samples, n_points)
            labels: 标签，形状为 (n_samples,)
            transform: 可选的数据变换函数
        """
        self.spectra = torch.FloatTensor(spectra)
        self.labels = torch.LongTensor(labels)
        self.transform = transform

    def __len__(self) -> int:
        """返回数据集大小"""
        return len(self.spectra)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取单个样本

        Args:
            idx: 样本索引

        Returns:
            (spectrum, label) 元组
        """
        spectrum = self.spectra[idx]
        label = self.labels[idx]

        if self.transform:
            spectrum = self.transform(spectrum)

        # 添加通道维度 (1, n_points) 用于CNN
        spectrum = spectrum.unsqueeze(0)

        return spectrum, label

    def get_class_distribution(self) -> dict:
        """
        获取类别分布

        Returns:
            类别分布字典
        """
        unique, counts = torch.unique(self.labels, return_counts=True)
        return {int(c): int(count) for c, count in zip(unique, counts)}
