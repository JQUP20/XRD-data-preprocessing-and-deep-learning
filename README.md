# XRD图谱数据预处理与深度学习

本项目实现了基于深度学习的X射线衍射(XRD)图谱分析系统，用于材料晶体结构的自动识别与分类。

## 项目概述

该项目使用卷积神经网络(CNN)结合传统机器学习方法，对XRD图谱进行特征提取和分类，可以识别不同的晶体结构类型，包括：
- 面心立方 (FCC - Face-Centered Cubic)
- 体心立方 (BCC - Body-Centered Cubic)
- 六方密堆积 (HCP - Hexagonal Close-Packed)

## 功能特点

### 1. 数据预处理
- XRD图谱标准化处理
- 噪声减少（平滑处理、傅里叶变换）
- 数据增强
- 合成数据集生成

### 2. 深度学习模型
- **CNN模型**：用于自动特征提取
- **混合模型**：CNN特征提取 + 传统ML分类器（SVM、随机森林）
- 可配置的模型架构

### 3. 训练与评估
- 完整的训练流程
- 交叉验证
- 性能评估与可视化

## 项目结构

```
XRD-data-preprocessing-and-deep-learning/
├── src/                          # 源代码
│   ├── data/                     # 数据处理模块
│   │   ├── preprocessing.py      # 数据预处理
│   │   ├── dataset.py            # 数据集类
│   │   └── generator.py          # 合成数据生成器
│   ├── models/                   # 模型定义
│   │   ├── cnn_model.py          # CNN模型
│   │   └── hybrid_model.py       # 混合模型
│   ├── training/                 # 训练模块
│   │   ├── trainer.py            # 训练器
│   │   └── config.py             # 配置
│   └── utils/                    # 工具函数
│       ├── visualization.py      # 可视化
│       └── evaluation.py         # 评估指标
├── notebooks/                    # Jupyter notebooks
│   └── xrd_analysis_demo.ipynb   # 完整示例
├── data/                         # 数据目录
│   ├── synthetic/                # 合成数据
│   └── examples/                 # 示例数据
├── models/                       # 保存的模型
├── requirements.txt              # 依赖包
└── README.md                     # 说明文档
```

## 安装

```bash
# 克隆仓库
git clone <repository-url>
cd XRD-data-preprocessing-and-deep-learning

# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

## 快速开始

### 1. 生成合成数据集

```python
from src.data.generator import XRDDataGenerator

# 创建数据生成器
generator = XRDDataGenerator()

# 生成训练数据
X_train, y_train = generator.generate_dataset(
    n_samples_per_class=500,
    noise_level=0.05
)
```

### 2. 数据预处理

```python
from src.data.preprocessing import XRDPreprocessor

# 创建预处理器
preprocessor = XRDPreprocessor()

# 预处理数据
X_processed = preprocessor.preprocess(
    X_train,
    normalize=True,
    smooth=True,
    denoise=True
)
```

### 3. 训练模型

```python
from src.models.cnn_model import XRDCNN
from src.training.trainer import XRDTrainer

# 创建模型
model = XRDCNN(num_classes=3)

# 创建训练器
trainer = XRDTrainer(model)

# 训练
trainer.train(X_train, y_train, epochs=50)
```

### 4. 评估与预测

```python
# 评估模型
metrics = trainer.evaluate(X_test, y_test)
print(f"准确率: {metrics['accuracy']:.4f}")

# 预测
predictions = trainer.predict(X_new)
```

## 使用示例

完整的使用示例请参考 `notebooks/xrd_analysis_demo.ipynb`

## 模型架构

### CNN模型
- 3个卷积层，用于特征提取
- 批归一化和Dropout用于正则化
- 全连接层用于分类

### 混合模型
- CNN用于特征提取
- SVM/随机森林用于最终分类
- 可以获得更好的泛化能力

## 数据格式

- **输入**：XRD图谱数据，形状为 (n_samples, n_points)
  - n_points: 2θ角度点数（默认：1000点，范围20°-100°）
- **输出**：晶体结构类别
  - 0: FCC (面心立方)
  - 1: BCC (体心立方)
  - 2: HCP (六方密堆积)

## 性能指标

模型在合成数据集上的表现：
- 准确率: >95%
- F1分数: >0.94
- 训练时间: ~5-10分钟 (CPU)

## 贡献

欢迎提交Issue和Pull Request！

## 许可证

MIT License

## 联系方式

如有问题，请创建Issue。
