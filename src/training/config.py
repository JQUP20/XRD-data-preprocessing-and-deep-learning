"""
训练配置

定义训练过程中使用的超参数和配置
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class TrainingConfig:
    """训练配置类"""

    # 模型配置
    model_type: str = 'cnn'  # 'cnn' 或 'resnet'
    num_classes: int = 3
    input_size: int = 1000
    dropout_rate: float = 0.5

    # 训练配置
    batch_size: int = 32
    num_epochs: int = 50
    learning_rate: float = 0.001
    weight_decay: float = 1e-4

    # 学习率调度
    use_scheduler: bool = True
    scheduler_type: str = 'step'  # 'step', 'cosine', 'plateau'
    scheduler_step_size: int = 10
    scheduler_gamma: float = 0.5

    # 早停配置
    use_early_stopping: bool = True
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 0.001

    # 数据增强
    use_data_augmentation: bool = True
    augmentation_noise_level: float = 0.02
    augmentation_shift_range: int = 5

    # 数据加载
    num_workers: int = 4
    pin_memory: bool = True

    # 设备配置
    device: str = 'auto'  # 'auto', 'cuda', 'cpu'

    # 保存配置
    save_dir: str = 'models/saved_models'
    save_best_only: bool = True
    save_frequency: int = 5  # 每N个epoch保存一次

    # 日志配置
    log_interval: int = 10  # 每N个batch打印一次日志
    tensorboard_log_dir: Optional[str] = None

    # 混合模型配置
    use_hybrid_model: bool = False
    hybrid_classifier_type: str = 'svm'  # 'svm' 或 'random_forest'

    # 随机种子
    random_seed: int = 42

    def __post_init__(self):
        """初始化后的验证"""
        if self.model_type not in ['cnn', 'resnet']:
            raise ValueError(f"Unknown model type: {self.model_type}")

        if self.scheduler_type not in ['step', 'cosine', 'plateau']:
            raise ValueError(f"Unknown scheduler type: {self.scheduler_type}")

        if self.hybrid_classifier_type not in ['svm', 'random_forest']:
            raise ValueError(f"Unknown classifier type: {self.hybrid_classifier_type}")
