"""
评估工具

提供模型评估的各种指标计算功能
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from typing import Dict, List, Optional


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                     class_names: Optional[List[str]] = None) -> Dict:
    """
    计算分类指标

    Args:
        y_true: 真实标签
        y_pred: 预测标签
        class_names: 类别名称列表

    Returns:
        包含各种指标的字典
    """
    # 基本指标
    accuracy = accuracy_score(y_true, y_pred)
    precision_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
    precision_weighted = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
    recall_weighted = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    # 每个类别的指标
    precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)

    # 混淆矩阵
    cm = confusion_matrix(y_true, y_pred)

    metrics = {
        'accuracy': accuracy,
        'precision_macro': precision_macro,
        'precision_weighted': precision_weighted,
        'recall_macro': recall_macro,
        'recall_weighted': recall_weighted,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'precision_per_class': precision_per_class,
        'recall_per_class': recall_per_class,
        'f1_per_class': f1_per_class,
        'confusion_matrix': cm
    }

    if class_names:
        metrics['class_names'] = class_names

    return metrics


def classification_report_dict(y_true: np.ndarray, y_pred: np.ndarray,
                               class_names: Optional[List[str]] = None) -> Dict:
    """
    生成分类报告（字典格式）

    Args:
        y_true: 真实标签
        y_pred: 预测标签
        class_names: 类别名称列表

    Returns:
        分类报告字典
    """
    target_names = class_names if class_names else None
    report = classification_report(y_true, y_pred, target_names=target_names,
                                   output_dict=True, zero_division=0)
    return report


def print_metrics(metrics: Dict, detailed: bool = True):
    """
    打印评估指标

    Args:
        metrics: 指标字典
        detailed: 是否打印详细的每个类别的指标
    """
    print("\n" + "=" * 60)
    print("评估指标")
    print("=" * 60)

    print(f"\n整体指标:")
    print(f"  准确率 (Accuracy):           {metrics['accuracy']:.4f}")
    print(f"  精确率 (Precision - Macro):  {metrics['precision_macro']:.4f}")
    print(f"  召回率 (Recall - Macro):     {metrics['recall_macro']:.4f}")
    print(f"  F1分数 (F1-Score - Macro):   {metrics['f1_macro']:.4f}")

    if detailed and 'class_names' in metrics:
        print(f"\n每个类别的指标:")
        class_names = metrics['class_names']
        precision = metrics['precision_per_class']
        recall = metrics['recall_per_class']
        f1 = metrics['f1_per_class']

        print(f"{'类别':<15} {'精确率':<12} {'召回率':<12} {'F1分数':<12}")
        print("-" * 60)
        for i, name in enumerate(class_names):
            print(f"{name:<15} {precision[i]:<12.4f} {recall[i]:<12.4f} {f1[i]:<12.4f}")

    print("\n混淆矩阵:")
    cm = metrics['confusion_matrix']
    if 'class_names' in metrics:
        # 打印带标签的混淆矩阵
        class_names = metrics['class_names']
        print(f"{'':>10}", end="")
        for name in class_names:
            print(f"{name:>10}", end="")
        print()

        for i, name in enumerate(class_names):
            print(f"{name:>10}", end="")
            for j in range(len(class_names)):
                print(f"{cm[i, j]:>10}", end="")
            print()
    else:
        print(cm)

    print("=" * 60)


def calculate_per_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray,
                                 num_classes: int) -> np.ndarray:
    """
    计算每个类别的准确率

    Args:
        y_true: 真实标签
        y_pred: 预测标签
        num_classes: 类别数量

    Returns:
        每个类别的准确率数组
    """
    per_class_acc = np.zeros(num_classes)

    for i in range(num_classes):
        mask = y_true == i
        if mask.sum() > 0:
            per_class_acc[i] = (y_pred[mask] == i).sum() / mask.sum()

    return per_class_acc


def calculate_top_k_accuracy(y_true: np.ndarray, y_pred_proba: np.ndarray,
                             k: int = 2) -> float:
    """
    计算Top-K准确率

    Args:
        y_true: 真实标签
        y_pred_proba: 预测概率，形状为 (n_samples, n_classes)
        k: K值

    Returns:
        Top-K准确率
    """
    # 获取Top-K预测
    top_k_pred = np.argsort(y_pred_proba, axis=1)[:, -k:]

    # 检查真实标签是否在Top-K中
    correct = np.any(top_k_pred == y_true.reshape(-1, 1), axis=1)
    top_k_acc = correct.sum() / len(y_true)

    return top_k_acc


def cross_validation_summary(cv_results: List[Dict]) -> Dict:
    """
    交叉验证结果汇总

    Args:
        cv_results: 交叉验证结果列表

    Returns:
        汇总统计字典
    """
    metrics_keys = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
    summary = {}

    for key in metrics_keys:
        values = [result[key] for result in cv_results if key in result]
        if values:
            summary[key] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values)
            }

    return summary


def print_cross_validation_summary(summary: Dict):
    """
    打印交叉验证汇总结果

    Args:
        summary: 交叉验证汇总字典
    """
    print("\n" + "=" * 60)
    print("交叉验证结果汇总")
    print("=" * 60)

    for metric_name, stats in summary.items():
        print(f"\n{metric_name}:")
        print(f"  平均值: {stats['mean']:.4f} ± {stats['std']:.4f}")
        print(f"  范围:   [{stats['min']:.4f}, {stats['max']:.4f}]")

    print("=" * 60)


if __name__ == '__main__':
    # 测试示例
    y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 2, 0, 2, 2, 0, 1, 1])
    class_names = ['FCC', 'BCC', 'HCP']

    metrics = calculate_metrics(y_true, y_pred, class_names)
    print_metrics(metrics)
