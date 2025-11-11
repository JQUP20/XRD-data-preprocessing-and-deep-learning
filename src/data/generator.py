"""
合成XRD数据集生成器

生成不同晶体结构（FCC, BCC, HCP）的模拟XRD图谱
"""

import numpy as np
from typing import Tuple, List, Dict, Optional


class XRDDataGenerator:
    """XRD数据生成器"""

    def __init__(self, two_theta_range: Tuple[float, float] = (20, 100),
                 n_points: int = 1000):
        """
        初始化生成器

        Args:
            two_theta_range: 2θ角度范围（度）
            n_points: 数据点数
        """
        self.two_theta_range = two_theta_range
        self.n_points = n_points
        self.two_theta = np.linspace(two_theta_range[0], two_theta_range[1], n_points)

        # 定义不同晶体结构的特征峰位置（2θ角度）
        # 这些是理想化的峰位，基于典型的XRD模式
        self.crystal_structures = {
            'FCC': {  # 面心立方 (例如：Cu, Al, Ni)
                'name': 'Face-Centered Cubic',
                'peaks': [
                    {'position': 43.3, 'intensity': 100, 'fwhm': 0.8},  # (111)
                    {'position': 50.4, 'intensity': 46, 'fwhm': 0.8},   # (200)
                    {'position': 74.1, 'intensity': 20, 'fwhm': 0.9},   # (220)
                    {'position': 89.9, 'intensity': 5, 'fwhm': 1.0},    # (311)
                    {'position': 95.1, 'intensity': 8, 'fwhm': 1.0},    # (222)
                ]
            },
            'BCC': {  # 体心立方 (例如：Fe, Cr, W)
                'name': 'Body-Centered Cubic',
                'peaks': [
                    {'position': 44.7, 'intensity': 100, 'fwhm': 0.8},  # (110)
                    {'position': 65.0, 'intensity': 20, 'fwhm': 0.9},   # (200)
                    {'position': 82.3, 'intensity': 30, 'fwhm': 0.9},   # (211)
                    {'position': 98.9, 'intensity': 6, 'fwhm': 1.1},    # (220)
                ]
            },
            'HCP': {  # 六方密堆积 (例如：Zn, Mg, Ti)
                'name': 'Hexagonal Close-Packed',
                'peaks': [
                    {'position': 36.3, 'intensity': 60, 'fwhm': 0.8},   # (100)
                    {'position': 38.9, 'intensity': 45, 'fwhm': 0.8},   # (002)
                    {'position': 43.2, 'intensity': 100, 'fwhm': 0.8},  # (101)
                    {'position': 54.3, 'intensity': 25, 'fwhm': 0.9},   # (102)
                    {'position': 63.1, 'intensity': 30, 'fwhm': 0.9},   # (110)
                    {'position': 68.8, 'intensity': 15, 'fwhm': 1.0},   # (103)
                    {'position': 70.1, 'intensity': 12, 'fwhm': 1.0},   # (200)
                    {'position': 77.0, 'intensity': 20, 'fwhm': 1.0},   # (112)
                    {'position': 82.1, 'intensity': 8, 'fwhm': 1.1},    # (201)
                ]
            }
        }

        # 类别映射
        self.class_names = ['FCC', 'BCC', 'HCP']
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}

    def _gaussian_peak(self, x: np.ndarray, position: float, intensity: float,
                       fwhm: float) -> np.ndarray:
        """
        生成高斯峰

        Args:
            x: 2θ角度数组
            position: 峰位置（度）
            intensity: 峰强度
            fwhm: 半高全宽（Full Width at Half Maximum）

        Returns:
            高斯峰数组
        """
        sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
        return intensity * np.exp(-((x - position) ** 2) / (2 * sigma ** 2))

    def _lorentzian_peak(self, x: np.ndarray, position: float, intensity: float,
                         fwhm: float) -> np.ndarray:
        """
        生成洛伦兹峰

        Args:
            x: 2θ角度数组
            position: 峰位置（度）
            intensity: 峰强度
            fwhm: 半高全宽

        Returns:
            洛伦兹峰数组
        """
        gamma = fwhm / 2
        return intensity * (gamma ** 2) / ((x - position) ** 2 + gamma ** 2)

    def _pseudo_voigt_peak(self, x: np.ndarray, position: float, intensity: float,
                           fwhm: float, eta: float = 0.5) -> np.ndarray:
        """
        生成伪Voigt峰（高斯和洛伦兹的线性组合）

        Args:
            x: 2θ角度数组
            position: 峰位置（度）
            intensity: 峰强度
            fwhm: 半高全宽
            eta: 洛伦兹分量的比例 (0到1之间)

        Returns:
            伪Voigt峰数组
        """
        gaussian = self._gaussian_peak(x, position, intensity, fwhm)
        lorentzian = self._lorentzian_peak(x, position, intensity, fwhm)
        return eta * lorentzian + (1 - eta) * gaussian

    def generate_spectrum(self, crystal_type: str, noise_level: float = 0.05,
                         peak_shape: str = 'pseudo_voigt',
                         position_variation: float = 0.5,
                         intensity_variation: float = 0.2) -> np.ndarray:
        """
        生成单个XRD图谱

        Args:
            crystal_type: 晶体结构类型 ('FCC', 'BCC', 'HCP')
            noise_level: 噪声水平（相对于最大强度）
            peak_shape: 峰形状 ('gaussian', 'lorentzian', 'pseudo_voigt')
            position_variation: 峰位置的随机变化（度）
            intensity_variation: 峰强度的随机变化比例

        Returns:
            XRD图谱数组
        """
        if crystal_type not in self.crystal_structures:
            raise ValueError(f"Unknown crystal type: {crystal_type}")

        # 初始化图谱（基线）
        spectrum = np.zeros(self.n_points)

        # 添加背景（缓慢变化的基线）
        background_level = np.random.uniform(1, 5)
        background = background_level + np.random.uniform(-1, 1, self.n_points) * 0.5

        # 获取晶体结构的峰信息
        peaks = self.crystal_structures[crystal_type]['peaks']

        # 生成每个峰
        for peak_info in peaks:
            # 添加随机变化
            position = peak_info['position'] + np.random.uniform(-position_variation,
                                                                  position_variation)
            intensity = peak_info['intensity'] * (1 + np.random.uniform(
                -intensity_variation, intensity_variation))
            fwhm = peak_info['fwhm'] * np.random.uniform(0.9, 1.1)

            # 根据峰形状生成峰
            if peak_shape == 'gaussian':
                peak = self._gaussian_peak(self.two_theta, position, intensity, fwhm)
            elif peak_shape == 'lorentzian':
                peak = self._lorentzian_peak(self.two_theta, position, intensity, fwhm)
            elif peak_shape == 'pseudo_voigt':
                eta = np.random.uniform(0.4, 0.6)
                peak = self._pseudo_voigt_peak(self.two_theta, position, intensity,
                                               fwhm, eta)
            else:
                raise ValueError(f"Unknown peak shape: {peak_shape}")

            spectrum += peak

        # 添加背景
        spectrum += background

        # 添加噪声
        max_intensity = np.max(spectrum)
        noise = np.random.normal(0, noise_level * max_intensity, self.n_points)
        spectrum += noise

        # 确保没有负值
        spectrum = np.maximum(spectrum, 0)

        return spectrum

    def generate_dataset(self, n_samples_per_class: int = 500,
                        noise_level: float = 0.05,
                        validation_split: float = 0.2,
                        test_split: float = 0.1,
                        random_state: Optional[int] = None) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        生成完整的数据集

        Args:
            n_samples_per_class: 每个类别的样本数
            noise_level: 噪声水平
            validation_split: 验证集比例
            test_split: 测试集比例
            random_state: 随机种子

        Returns:
            包含训练集、验证集和测试集的字典
        """
        if random_state is not None:
            np.random.seed(random_state)

        all_spectra = []
        all_labels = []

        # 生成每个类别的数据
        for crystal_type in self.class_names:
            print(f"Generating {n_samples_per_class} samples for {crystal_type}...")

            for _ in range(n_samples_per_class):
                spectrum = self.generate_spectrum(
                    crystal_type,
                    noise_level=noise_level,
                    peak_shape='pseudo_voigt'
                )
                all_spectra.append(spectrum)
                all_labels.append(self.class_to_idx[crystal_type])

        # 转换为numpy数组
        X = np.array(all_spectra)
        y = np.array(all_labels)

        # 打乱数据
        indices = np.random.permutation(len(X))
        X = X[indices]
        y = y[indices]

        # 分割数据集
        n_total = len(X)
        n_test = int(n_total * test_split)
        n_val = int(n_total * validation_split)
        n_train = n_total - n_test - n_val

        X_train = X[:n_train]
        y_train = y[:n_train]

        X_val = X[n_train:n_train + n_val]
        y_val = y[n_train:n_train + n_val]

        X_test = X[n_train + n_val:]
        y_test = y[n_train + n_val:]

        print(f"\nDataset generated successfully!")
        print(f"Training set: {len(X_train)} samples")
        print(f"Validation set: {len(X_val)} samples")
        print(f"Test set: {len(X_test)} samples")

        return {
            'train': (X_train, y_train),
            'val': (X_val, y_val),
            'test': (X_test, y_test),
            'two_theta': self.two_theta,
            'class_names': self.class_names
        }

    def save_dataset(self, dataset: Dict, filepath: str):
        """
        保存数据集到文件

        Args:
            dataset: 数据集字典
            filepath: 保存路径
        """
        np.savez_compressed(filepath, **dataset)
        print(f"Dataset saved to {filepath}")

    @staticmethod
    def load_dataset(filepath: str) -> Dict:
        """
        从文件加载数据集

        Args:
            filepath: 文件路径

        Returns:
            数据集字典
        """
        data = np.load(filepath, allow_pickle=True)
        dataset = {
            'train': (data['train'][0], data['train'][1]),
            'val': (data['val'][0], data['val'][1]),
            'test': (data['test'][0], data['test'][1]),
            'two_theta': data['two_theta'],
            'class_names': data['class_names']
        }
        return dataset
