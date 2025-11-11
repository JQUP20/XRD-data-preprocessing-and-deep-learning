"""
XRD图谱数据预处理模块

提供XRD图谱的标准化、去噪、平滑等预处理功能
"""

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d
from typing import Optional, Tuple


class XRDPreprocessor:
    """XRD图谱预处理器"""

    def __init__(self):
        """初始化预处理器"""
        pass

    def normalize(self, data: np.ndarray, method: str = 'minmax') -> np.ndarray:
        """
        标准化XRD图谱数据

        Args:
            data: 输入数据，形状为 (n_samples, n_points) 或 (n_points,)
            method: 标准化方法
                - 'minmax': 最小-最大归一化到[0, 1]
                - 'zscore': Z-score标准化
                - 'l2': L2归一化

        Returns:
            标准化后的数据
        """
        data = np.array(data)
        is_1d = data.ndim == 1

        if is_1d:
            data = data.reshape(1, -1)

        if method == 'minmax':
            # 最小-最大归一化
            data_min = data.min(axis=1, keepdims=True)
            data_max = data.max(axis=1, keepdims=True)
            normalized = (data - data_min) / (data_max - data_min + 1e-8)

        elif method == 'zscore':
            # Z-score标准化
            mean = data.mean(axis=1, keepdims=True)
            std = data.std(axis=1, keepdims=True)
            normalized = (data - mean) / (std + 1e-8)

        elif method == 'l2':
            # L2归一化
            norm = np.linalg.norm(data, axis=1, keepdims=True)
            normalized = data / (norm + 1e-8)

        else:
            raise ValueError(f"Unknown normalization method: {method}")

        if is_1d:
            normalized = normalized.squeeze()

        return normalized

    def smooth(self, data: np.ndarray, method: str = 'savgol',
               window_length: int = 11, polyorder: int = 3,
               sigma: float = 2.0) -> np.ndarray:
        """
        平滑处理XRD图谱以减少噪声

        Args:
            data: 输入数据，形状为 (n_samples, n_points) 或 (n_points,)
            method: 平滑方法
                - 'savgol': Savitzky-Golay滤波器
                - 'gaussian': 高斯滤波器
                - 'moving_average': 移动平均
            window_length: 窗口长度（必须为奇数）
            polyorder: Savitzky-Golay滤波器的多项式阶数
            sigma: 高斯滤波器的标准差

        Returns:
            平滑后的数据
        """
        data = np.array(data)
        is_1d = data.ndim == 1

        if is_1d:
            data = data.reshape(1, -1)

        smoothed = np.zeros_like(data)

        for i in range(data.shape[0]):
            if method == 'savgol':
                # Savitzky-Golay滤波器
                if window_length % 2 == 0:
                    window_length += 1
                smoothed[i] = signal.savgol_filter(data[i], window_length, polyorder)

            elif method == 'gaussian':
                # 高斯滤波器
                smoothed[i] = gaussian_filter1d(data[i], sigma)

            elif method == 'moving_average':
                # 移动平均
                window = np.ones(window_length) / window_length
                smoothed[i] = np.convolve(data[i], window, mode='same')

            else:
                raise ValueError(f"Unknown smoothing method: {method}")

        if is_1d:
            smoothed = smoothed.squeeze()

        return smoothed

    def denoise_fft(self, data: np.ndarray, threshold_percentile: float = 95) -> np.ndarray:
        """
        使用傅里叶变换进行去噪

        Args:
            data: 输入数据，形状为 (n_samples, n_points) 或 (n_points,)
            threshold_percentile: 频域阈值百分位数，保留的频率成分

        Returns:
            去噪后的数据
        """
        data = np.array(data)
        is_1d = data.ndim == 1

        if is_1d:
            data = data.reshape(1, -1)

        denoised = np.zeros_like(data)

        for i in range(data.shape[0]):
            # 傅里叶变换
            fft_data = np.fft.fft(data[i])

            # 计算幅度谱
            magnitude = np.abs(fft_data)

            # 设置阈值
            threshold = np.percentile(magnitude, threshold_percentile)

            # 过滤低幅度频率成分
            fft_filtered = fft_data.copy()
            fft_filtered[magnitude < threshold] = 0

            # 逆傅里叶变换
            denoised[i] = np.real(np.fft.ifft(fft_filtered))

        if is_1d:
            denoised = denoised.squeeze()

        return denoised

    def remove_background(self, data: np.ndarray, method: str = 'polynomial',
                         poly_degree: int = 3) -> np.ndarray:
        """
        背景扣除

        Args:
            data: 输入数据，形状为 (n_samples, n_points) 或 (n_points,)
            method: 背景扣除方法
                - 'polynomial': 多项式拟合
                - 'rolling_ball': 滚球算法（简化版）
            poly_degree: 多项式拟合的阶数

        Returns:
            扣除背景后的数据
        """
        data = np.array(data)
        is_1d = data.ndim == 1

        if is_1d:
            data = data.reshape(1, -1)

        background_removed = np.zeros_like(data)

        for i in range(data.shape[0]):
            if method == 'polynomial':
                # 多项式拟合背景
                x = np.arange(len(data[i]))
                coeffs = np.polyfit(x, data[i], poly_degree)
                background = np.polyval(coeffs, x)
                background_removed[i] = data[i] - background

            elif method == 'rolling_ball':
                # 简化的滚球算法：使用最小值滤波
                from scipy.ndimage import minimum_filter
                ball_radius = len(data[i]) // 20
                background = minimum_filter(data[i], size=ball_radius)
                background_removed[i] = data[i] - background

            else:
                raise ValueError(f"Unknown background removal method: {method}")

        if is_1d:
            background_removed = background_removed.squeeze()

        return background_removed

    def preprocess(self, data: np.ndarray,
                   normalize: bool = True,
                   smooth: bool = True,
                   denoise: bool = False,
                   remove_background: bool = False,
                   **kwargs) -> np.ndarray:
        """
        完整的预处理流程

        Args:
            data: 输入XRD图谱数据
            normalize: 是否标准化
            smooth: 是否平滑
            denoise: 是否使用傅里叶变换去噪
            remove_background: 是否扣除背景
            **kwargs: 其他预处理参数

        Returns:
            预处理后的数据
        """
        processed_data = data.copy()

        # 背景扣除（如果需要，应该在其他处理之前）
        if remove_background:
            processed_data = self.remove_background(processed_data, **kwargs)

        # 平滑处理
        if smooth:
            smooth_params = {k: v for k, v in kwargs.items()
                           if k in ['method', 'window_length', 'polyorder', 'sigma']}
            if 'method' not in smooth_params:
                smooth_params['method'] = 'savgol'
            processed_data = self.smooth(processed_data, **smooth_params)

        # 傅里叶去噪
        if denoise:
            denoise_params = {k: v for k, v in kwargs.items()
                            if k in ['threshold_percentile']}
            processed_data = self.denoise_fft(processed_data, **denoise_params)

        # 标准化（通常在最后进行）
        if normalize:
            norm_method = kwargs.get('normalize_method', 'minmax')
            processed_data = self.normalize(processed_data, method=norm_method)

        return processed_data

    def augment_data(self, data: np.ndarray, n_augmentations: int = 5,
                     noise_level: float = 0.02,
                     shift_range: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """
        数据增强

        Args:
            data: 输入数据，形状为 (n_samples, n_points)
            n_augmentations: 每个样本生成的增强样本数量
            noise_level: 添加的噪声水平
            shift_range: 随机平移的范围

        Returns:
            增强后的数据和对应的原始索引
        """
        data = np.array(data)
        if data.ndim == 1:
            data = data.reshape(1, -1)

        augmented_data = []
        original_indices = []

        for i, spectrum in enumerate(data):
            # 添加原始数据
            augmented_data.append(spectrum)
            original_indices.append(i)

            # 生成增强样本
            for _ in range(n_augmentations):
                aug_spectrum = spectrum.copy()

                # 添加随机噪声
                noise = np.random.normal(0, noise_level * np.max(spectrum), len(spectrum))
                aug_spectrum += noise

                # 随机平移
                shift = np.random.randint(-shift_range, shift_range + 1)
                if shift != 0:
                    aug_spectrum = np.roll(aug_spectrum, shift)

                # 随机缩放强度
                scale_factor = np.random.uniform(0.9, 1.1)
                aug_spectrum *= scale_factor

                augmented_data.append(aug_spectrum)
                original_indices.append(i)

        return np.array(augmented_data), np.array(original_indices)
