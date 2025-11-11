"""
训练器模块

提供模型训练、验证和评估的完整流程
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Optional, Tuple, List
from tqdm import tqdm
import time


class XRDTrainer:
    """XRD模型训练器"""

    def __init__(self, model: nn.Module, config=None, device: Optional[torch.device] = None):
        """
        初始化训练器

        Args:
            model: PyTorch模型
            config: 训练配置对象
            device: 计算设备
        """
        self.model = model
        self.config = config

        # 设置设备
        if device is None:
            if config and config.device != 'auto':
                self.device = torch.device(config.device)
            else:
                self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device

        print(f"Using device: {self.device}")

        self.model.to(self.device)

        # 训练历史
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rates': []
        }

        # 最佳模型指标
        self.best_val_acc = 0.0
        self.best_epoch = 0

        # 早停计数器
        self.early_stopping_counter = 0

    def train_epoch(self, train_loader: DataLoader,
                   criterion: nn.Module,
                   optimizer: optim.Optimizer) -> Tuple[float, float]:
        """
        训练一个epoch

        Args:
            train_loader: 训练数据加载器
            criterion: 损失函数
            optimizer: 优化器

        Returns:
            (平均损失, 准确率)
        """
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc='Training', leave=False)
        for batch_idx, (inputs, labels) in enumerate(pbar):
            inputs, labels = inputs.to(self.device), labels.to(self.device)

            # 前向传播
            optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = criterion(outputs, labels)

            # 反向传播
            loss.backward()
            optimizer.step()

            # 统计
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            # 更新进度条
            pbar.set_postfix({
                'loss': f'{running_loss / (batch_idx + 1):.4f}',
                'acc': f'{100. * correct / total:.2f}%'
            })

        avg_loss = running_loss / len(train_loader)
        accuracy = 100. * correct / total

        return avg_loss, accuracy

    def validate(self, val_loader: DataLoader,
                criterion: nn.Module) -> Tuple[float, float]:
        """
        验证模型

        Args:
            val_loader: 验证数据加载器
            criterion: 损失函数

        Returns:
            (平均损失, 准确率)
        """
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            pbar = tqdm(val_loader, desc='Validation', leave=False)
            for inputs, labels in pbar:
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                outputs = self.model(inputs)
                loss = criterion(outputs, labels)

                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                pbar.set_postfix({
                    'loss': f'{running_loss / len(val_loader):.4f}',
                    'acc': f'{100. * correct / total:.2f}%'
                })

        avg_loss = running_loss / len(val_loader)
        accuracy = 100. * correct / total

        return avg_loss, accuracy

    def train(self, train_loader: DataLoader,
             val_loader: Optional[DataLoader] = None,
             num_epochs: Optional[int] = None) -> Dict:
        """
        完整训练流程

        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            num_epochs: 训练轮数

        Returns:
            训练历史字典
        """
        if num_epochs is None:
            num_epochs = self.config.num_epochs if self.config else 50

        # 定义损失函数和优化器
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config.learning_rate if self.config else 0.001,
            weight_decay=self.config.weight_decay if self.config else 1e-4
        )

        # 学习率调度器
        scheduler = None
        if self.config and self.config.use_scheduler:
            if self.config.scheduler_type == 'step':
                scheduler = optim.lr_scheduler.StepLR(
                    optimizer,
                    step_size=self.config.scheduler_step_size,
                    gamma=self.config.scheduler_gamma
                )
            elif self.config.scheduler_type == 'cosine':
                scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=num_epochs
                )
            elif self.config.scheduler_type == 'plateau':
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer,
                    mode='max',
                    factor=0.5,
                    patience=5
                )

        print(f"\nStarting training for {num_epochs} epochs...")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        start_time = time.time()

        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print("-" * 50)

            # 训练
            train_loss, train_acc = self.train_epoch(train_loader, criterion, optimizer)

            # 验证
            if val_loader:
                val_loss, val_acc = self.validate(val_loader, criterion)
            else:
                val_loss, val_acc = 0.0, 0.0

            # 更新学习率
            current_lr = optimizer.param_groups[0]['lr']
            if scheduler:
                if self.config.scheduler_type == 'plateau':
                    scheduler.step(val_acc)
                else:
                    scheduler.step()

            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rates'].append(current_lr)

            # 打印统计信息
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            if val_loader:
                print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            print(f"Learning Rate: {current_lr:.6f}")

            # 保存最佳模型
            if val_loader and val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_epoch = epoch + 1
                self.early_stopping_counter = 0

                if self.config and self.config.save_best_only:
                    self.save_model(os.path.join(
                        self.config.save_dir if self.config else 'models/saved_models',
                        'best_model.pth'
                    ))
                    print(f"✓ Best model saved! (Val Acc: {val_acc:.2f}%)")

            else:
                self.early_stopping_counter += 1

            # 早停
            if (self.config and self.config.use_early_stopping and
                self.early_stopping_counter >= self.config.early_stopping_patience):
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                print(f"Best validation accuracy: {self.best_val_acc:.2f}% at epoch {self.best_epoch}")
                break

        training_time = time.time() - start_time
        print(f"\nTraining completed in {training_time / 60:.2f} minutes")
        print(f"Best validation accuracy: {self.best_val_acc:.2f}% at epoch {self.best_epoch}")

        return self.history

    def evaluate(self, test_loader: DataLoader) -> Dict[str, float]:
        """
        评估模型

        Args:
            test_loader: 测试数据加载器

        Returns:
            评估指标字典
        """
        self.model.eval()
        correct = 0
        total = 0
        all_predictions = []
        all_labels = []

        with torch.no_grad():
            for inputs, labels in tqdm(test_loader, desc='Testing'):
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                outputs = self.model(inputs)
                _, predicted = outputs.max(1)

                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        accuracy = 100. * correct / total
        print(f"\nTest Accuracy: {accuracy:.2f}%")

        return {
            'accuracy': accuracy,
            'predictions': np.array(all_predictions),
            'labels': np.array(all_labels)
        }

    def predict(self, data_loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        """
        预测

        Args:
            data_loader: 数据加载器

        Returns:
            (预测标签, 预测概率)
        """
        self.model.eval()
        all_predictions = []
        all_probabilities = []

        with torch.no_grad():
            for inputs, _ in tqdm(data_loader, desc='Predicting'):
                inputs = inputs.to(self.device)
                outputs = self.model(inputs)
                probabilities = torch.softmax(outputs, dim=1)

                _, predicted = outputs.max(1)

                all_predictions.extend(predicted.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())

        return np.array(all_predictions), np.array(all_probabilities)

    def save_model(self, filepath: str):
        """
        保存模型

        Args:
            filepath: 保存路径
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'history': self.history,
            'best_val_acc': self.best_val_acc,
            'best_epoch': self.best_epoch
        }

        torch.save(checkpoint, filepath)

    def load_model(self, filepath: str):
        """
        加载模型

        Args:
            filepath: 模型文件路径
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.history = checkpoint.get('history', self.history)
        self.best_val_acc = checkpoint.get('best_val_acc', 0.0)
        self.best_epoch = checkpoint.get('best_epoch', 0)

        print(f"Model loaded from {filepath}")
