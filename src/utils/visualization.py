"""
可视化工具

提供XRD图谱和模型结果的可视化功能
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, List, Dict
import os


# 设置绘图风格
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def plot_xrd_spectrum(two_theta: np.ndarray, intensity: np.ndarray,
                     title: str = "XRD Spectrum",
                     xlabel: str = "2θ (degrees)",
                     ylabel: str = "Intensity (a.u.)",
                     figsize: tuple = (12, 6),
                     save_path: Optional[str] = None):
    """
    绘制单个XRD图谱

    Args:
        two_theta: 2θ角度数组
        intensity: 强度数组
        title: 图表标题
        xlabel: X轴标签
        ylabel: Y轴标签
        figsize: 图表大小
        save_path: 保存路径（可选）
    """
    plt.figure(figsize=figsize)
    plt.plot(two_theta, intensity, linewidth=1.5)
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


def plot_multiple_spectra(two_theta: np.ndarray, spectra: np.ndarray,
                         labels: Optional[List[str]] = None,
                         title: str = "XRD Spectra Comparison",
                         figsize: tuple = (12, 8),
                         save_path: Optional[str] = None):
    """
    绘制多个XRD图谱进行比较

    Args:
        two_theta: 2θ角度数组
        spectra: 图谱数组，形状为 (n_spectra, n_points)
        labels: 图例标签列表
        title: 图表标题
        figsize: 图表大小
        save_path: 保存路径
    """
    plt.figure(figsize=figsize)

    for i, spectrum in enumerate(spectra):
        label = labels[i] if labels and i < len(labels) else f"Spectrum {i + 1}"
        # 为了更好的可视化，可以添加偏移
        offset = i * (spectrum.max() * 0.3)
        plt.plot(two_theta, spectrum + offset, label=label, linewidth=1.5, alpha=0.8)

    plt.xlabel("2θ (degrees)", fontsize=12)
    plt.ylabel("Intensity (a.u.)", fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str],
                         title: str = "Confusion Matrix",
                         figsize: tuple = (10, 8),
                         cmap: str = 'Blues',
                         normalize: bool = False,
                         save_path: Optional[str] = None):
    """
    绘制混淆矩阵

    Args:
        cm: 混淆矩阵
        class_names: 类别名称列表
        title: 图表标题
        figsize: 图表大小
        cmap: 颜色映射
        normalize: 是否归一化
        save_path: 保存路径
    """
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2%'
    else:
        fmt = 'd'

    plt.figure(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt=fmt, cmap=cmap,
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count' if not normalize else 'Proportion'},
                linewidths=0.5, linecolor='gray')

    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    plt.ylabel('True Label', fontsize=12, fontweight='bold')
    plt.title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


def plot_training_history(history: Dict, figsize: tuple = (15, 5),
                         save_path: Optional[str] = None):
    """
    绘制训练历史

    Args:
        history: 训练历史字典，包含 'train_loss', 'val_loss', 'train_acc', 'val_acc'
        figsize: 图表大小
        save_path: 保存路径
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # 损失曲线
    axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    if 'val_loss' in history and len(history['val_loss']) > 0:
        axes[0].plot(history['val_loss'], label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=11)
    axes[0].set_ylabel('Loss', fontsize=11)
    axes[0].set_title('Training and Validation Loss', fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 准确率曲线
    axes[1].plot(history['train_acc'], label='Train Accuracy', linewidth=2)
    if 'val_acc' in history and len(history['val_acc']) > 0:
        axes[1].plot(history['val_acc'], label='Val Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=11)
    axes[1].set_ylabel('Accuracy (%)', fontsize=11)
    axes[1].set_title('Training and Validation Accuracy', fontsize=12, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # 学习率曲线
    if 'learning_rates' in history and len(history['learning_rates']) > 0:
        axes[2].plot(history['learning_rates'], linewidth=2, color='green')
        axes[2].set_xlabel('Epoch', fontsize=11)
        axes[2].set_ylabel('Learning Rate', fontsize=11)
        axes[2].set_title('Learning Rate Schedule', fontsize=12, fontweight='bold')
        axes[2].set_yscale('log')
        axes[2].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


def plot_class_distribution(labels: np.ndarray, class_names: List[str],
                           title: str = "Class Distribution",
                           figsize: tuple = (10, 6),
                           save_path: Optional[str] = None):
    """
    绘制类别分布

    Args:
        labels: 标签数组
        class_names: 类别名称列表
        title: 图表标题
        figsize: 图表大小
        save_path: 保存路径
    """
    unique, counts = np.unique(labels, return_counts=True)

    plt.figure(figsize=figsize)
    bars = plt.bar(range(len(unique)), counts, color=sns.color_palette("husl", len(unique)))

    # 添加数值标签
    for i, (bar, count) in enumerate(zip(bars, counts)):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(counts) * 0.01,
                str(count), ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.xlabel('Class', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xticks(range(len(unique)), [class_names[i] for i in unique])
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


def plot_prediction_examples(two_theta: np.ndarray, spectra: np.ndarray,
                            true_labels: np.ndarray, pred_labels: np.ndarray,
                            class_names: List[str], n_examples: int = 6,
                            figsize: tuple = (15, 10),
                            save_path: Optional[str] = None):
    """
    绘制预测示例

    Args:
        two_theta: 2θ角度数组
        spectra: 图谱数组
        true_labels: 真实标签
        pred_labels: 预测标签
        class_names: 类别名称列表
        n_examples: 显示的示例数量
        figsize: 图表大小
        save_path: 保存路径
    """
    n_rows = (n_examples + 2) // 3
    n_cols = 3

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten()

    for i in range(min(n_examples, len(spectra))):
        axes[i].plot(two_theta, spectra[i], linewidth=1.5)

        true_class = class_names[true_labels[i]]
        pred_class = class_names[pred_labels[i]]
        is_correct = true_labels[i] == pred_labels[i]

        color = 'green' if is_correct else 'red'
        axes[i].set_title(f"True: {true_class}\nPred: {pred_class}",
                         fontsize=10, fontweight='bold', color=color)
        axes[i].set_xlabel("2θ (degrees)", fontsize=9)
        axes[i].set_ylabel("Intensity", fontsize=9)
        axes[i].grid(True, alpha=0.3)

    # 隐藏多余的子图
    for i in range(n_examples, len(axes)):
        axes[i].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


def plot_feature_importance(feature_importance: np.ndarray,
                           feature_names: Optional[List[str]] = None,
                           top_n: int = 20,
                           title: str = "Feature Importance",
                           figsize: tuple = (10, 8),
                           save_path: Optional[str] = None):
    """
    绘制特征重要性

    Args:
        feature_importance: 特征重要性数组
        feature_names: 特征名称列表
        top_n: 显示前N个最重要的特征
        title: 图表标题
        figsize: 图表大小
        save_path: 保存路径
    """
    # 排序
    sorted_idx = np.argsort(feature_importance)[::-1][:top_n]
    sorted_importance = feature_importance[sorted_idx]

    if feature_names is None:
        feature_names = [f"Feature {i}" for i in range(len(feature_importance))]

    sorted_names = [feature_names[i] for i in sorted_idx]

    plt.figure(figsize=figsize)
    plt.barh(range(len(sorted_importance)), sorted_importance,
            color=sns.color_palette("viridis", len(sorted_importance)))
    plt.yticks(range(len(sorted_importance)), sorted_names)
    plt.xlabel('Importance', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


if __name__ == '__main__':
    print("Visualization utilities loaded successfully!")
