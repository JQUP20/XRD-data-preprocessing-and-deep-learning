"""
混合模型：CNN特征提取 + 传统机器学习分类器

结合深度学习和传统机器学习方法进行XRD图谱分类
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from typing import Optional, Literal, Tuple
import pickle


class HybridXRDClassifier:
    """混合XRD分类器：CNN特征提取器 + 传统分类器"""

    def __init__(self, cnn_model: nn.Module,
                 classifier_type: Literal['svm', 'random_forest'] = 'svm',
                 device: Optional[torch.device] = None):
        """
        初始化混合分类器

        Args:
            cnn_model: 预训练的CNN模型（用于特征提取）
            classifier_type: 分类器类型 ('svm' 或 'random_forest')
            device: 计算设备
        """
        self.cnn_model = cnn_model
        self.classifier_type = classifier_type
        self.device = device if device else torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )

        # 将CNN模型移至指定设备
        self.cnn_model.to(self.device)
        self.cnn_model.eval()

        # 特征标准化器
        self.scaler = StandardScaler()

        # 初始化分类器
        if classifier_type == 'svm':
            self.classifier = SVC(
                kernel='rbf',
                C=10.0,
                gamma='scale',
                probability=True,
                random_state=42
            )
        elif classifier_type == 'random_forest':
            self.classifier = RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        else:
            raise ValueError(f"Unknown classifier type: {classifier_type}")

    def extract_features(self, X: np.ndarray, batch_size: int = 32) -> np.ndarray:
        """
        使用CNN提取特征

        Args:
            X: 输入数据，形状为 (n_samples, n_points)
            batch_size: 批处理大小

        Returns:
            提取的特征，形状为 (n_samples, n_features)
        """
        self.cnn_model.eval()
        features_list = []

        with torch.no_grad():
            for i in range(0, len(X), batch_size):
                batch = X[i:i + batch_size]

                # 转换为张量并添加通道维度
                if isinstance(batch, np.ndarray):
                    batch = torch.FloatTensor(batch).unsqueeze(1)

                batch = batch.to(self.device)

                # 提取特征
                batch_features = self.cnn_model.extract_features(batch)
                features_list.append(batch_features.cpu().numpy())

        features = np.vstack(features_list)
        return features

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            batch_size: int = 32) -> 'HybridXRDClassifier':
        """
        训练混合分类器

        Args:
            X_train: 训练数据，形状为 (n_samples, n_points)
            y_train: 训练标签，形状为 (n_samples,)
            batch_size: 批处理大小

        Returns:
            self
        """
        print(f"Extracting features from {len(X_train)} training samples...")
        features = self.extract_features(X_train, batch_size)

        print("Standardizing features...")
        features_scaled = self.scaler.fit_transform(features)

        print(f"Training {self.classifier_type} classifier...")
        self.classifier.fit(features_scaled, y_train)

        print("Hybrid model training completed!")
        return self

    def predict(self, X: np.ndarray, batch_size: int = 32) -> np.ndarray:
        """
        预测

        Args:
            X: 输入数据，形状为 (n_samples, n_points)
            batch_size: 批处理大小

        Returns:
            预测标签，形状为 (n_samples,)
        """
        features = self.extract_features(X, batch_size)
        features_scaled = self.scaler.transform(features)
        predictions = self.classifier.predict(features_scaled)
        return predictions

    def predict_proba(self, X: np.ndarray, batch_size: int = 32) -> np.ndarray:
        """
        预测概率

        Args:
            X: 输入数据，形状为 (n_samples, n_points)
            batch_size: 批处理大小

        Returns:
            预测概率，形状为 (n_samples, n_classes)
        """
        features = self.extract_features(X, batch_size)
        features_scaled = self.scaler.transform(features)
        probabilities = self.classifier.predict_proba(features_scaled)
        return probabilities

    def score(self, X: np.ndarray, y: np.ndarray, batch_size: int = 32) -> float:
        """
        计算准确率

        Args:
            X: 输入数据
            y: 真实标签
            batch_size: 批处理大小

        Returns:
            准确率
        """
        predictions = self.predict(X, batch_size)
        accuracy = np.mean(predictions == y)
        return accuracy

    def save(self, filepath: str):
        """
        保存模型

        Args:
            filepath: 保存路径
        """
        model_state = {
            'cnn_state_dict': self.cnn_model.state_dict(),
            'classifier': self.classifier,
            'scaler': self.scaler,
            'classifier_type': self.classifier_type,
            'cnn_config': {
                'num_classes': self.cnn_model.num_classes,
                'input_size': self.cnn_model.input_size
            }
        }

        with open(filepath, 'wb') as f:
            pickle.dump(model_state, f)

        print(f"Hybrid model saved to {filepath}")

    @classmethod
    def load(cls, filepath: str, cnn_model_class,
             device: Optional[torch.device] = None) -> 'HybridXRDClassifier':
        """
        加载模型

        Args:
            filepath: 模型文件路径
            cnn_model_class: CNN模型类
            device: 计算设备

        Returns:
            加载的混合模型
        """
        with open(filepath, 'rb') as f:
            model_state = pickle.load(f)

        # 重建CNN模型
        cnn_config = model_state['cnn_config']
        cnn_model = cnn_model_class(
            num_classes=cnn_config['num_classes'],
            input_size=cnn_config['input_size']
        )
        cnn_model.load_state_dict(model_state['cnn_state_dict'])

        # 创建混合模型
        hybrid_model = cls(
            cnn_model=cnn_model,
            classifier_type=model_state['classifier_type'],
            device=device
        )

        # 加载分类器和标准化器
        hybrid_model.classifier = model_state['classifier']
        hybrid_model.scaler = model_state['scaler']

        print(f"Hybrid model loaded from {filepath}")
        return hybrid_model


class EnsembleXRDClassifier:
    """集成分类器：结合多个混合模型"""

    def __init__(self, models: list):
        """
        初始化集成分类器

        Args:
            models: 混合模型列表
        """
        self.models = models

    def predict(self, X: np.ndarray, voting: str = 'soft') -> np.ndarray:
        """
        集成预测

        Args:
            X: 输入数据
            voting: 投票方式 ('soft' 或 'hard')

        Returns:
            预测标签
        """
        if voting == 'soft':
            # 软投票：基于概率的平均
            probas = np.array([model.predict_proba(X) for model in self.models])
            avg_proba = np.mean(probas, axis=0)
            predictions = np.argmax(avg_proba, axis=1)
        elif voting == 'hard':
            # 硬投票：多数投票
            predictions_list = [model.predict(X) for model in self.models]
            predictions = np.array(predictions_list)
            # 统计每个样本的预测结果
            from scipy.stats import mode
            predictions, _ = mode(predictions, axis=0)
            predictions = predictions.flatten()
        else:
            raise ValueError(f"Unknown voting method: {voting}")

        return predictions

    def score(self, X: np.ndarray, y: np.ndarray, voting: str = 'soft') -> float:
        """
        计算准确率

        Args:
            X: 输入数据
            y: 真实标签
            voting: 投票方式

        Returns:
            准确率
        """
        predictions = self.predict(X, voting)
        accuracy = np.mean(predictions == y)
        return accuracy


if __name__ == '__main__':
    print("Hybrid model module loaded successfully!")
    print("Available classifiers:")
    print("  - HybridXRDClassifier: CNN + SVM/RandomForest")
    print("  - EnsembleXRDClassifier: Ensemble of hybrid models")
