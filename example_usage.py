"""
XRD图谱分析示例脚本

这是一个简单的命令行脚本，展示了如何使用本项目进行XRD图谱分析
"""

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.generator import XRDDataGenerator
from src.data.preprocessing import XRDPreprocessor
from src.data.dataset import XRDDataset
from src.models.cnn_model import XRDCNN
from src.training.trainer import XRDTrainer
from src.training.config import TrainingConfig
from src.utils.evaluation import calculate_metrics, print_metrics


def main():
    """主函数"""
    print("=" * 80)
    print("XRD图谱数据预处理与深度学习 - 示例脚本")
    print("=" * 80)

    # 设置随机种子
    np.random.seed(42)
    torch.manual_seed(42)

    # 检测设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")

    # 1. 生成数据集
    print("\n步骤 1/6: 生成合成XRD数据集...")
    print("-" * 80)
    generator = XRDDataGenerator(two_theta_range=(20, 100), n_points=1000)
    dataset = generator.generate_dataset(
        n_samples_per_class=300,
        noise_level=0.05,
        validation_split=0.2,
        test_split=0.1,
        random_state=42
    )

    X_train, y_train = dataset['train']
    X_val, y_val = dataset['val']
    X_test, y_test = dataset['test']
    class_names = dataset['class_names']

    # 2. 数据预处理
    print("\n步骤 2/6: 预处理数据...")
    print("-" * 80)
    preprocessor = XRDPreprocessor()

    X_train_processed = preprocessor.preprocess(
        X_train, normalize=True, smooth=True, method='savgol'
    )
    X_val_processed = preprocessor.preprocess(
        X_val, normalize=True, smooth=True, method='savgol'
    )
    X_test_processed = preprocessor.preprocess(
        X_test, normalize=True, smooth=True, method='savgol'
    )
    print("预处理完成！")

    # 3. 创建数据加载器
    print("\n步骤 3/6: 创建数据加载器...")
    print("-" * 80)
    train_dataset = XRDDataset(X_train_processed, y_train)
    val_dataset = XRDDataset(X_val_processed, y_val)
    test_dataset = XRDDataset(X_test_processed, y_test)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    print(f"数据加载器创建完成！")
    print(f"  训练样本: {len(train_dataset)}")
    print(f"  验证样本: {len(val_dataset)}")
    print(f"  测试样本: {len(test_dataset)}")

    # 4. 创建和配置模型
    print("\n步骤 4/6: 创建CNN模型...")
    print("-" * 80)
    config = TrainingConfig(
        model_type='cnn',
        num_classes=3,
        input_size=1000,
        num_epochs=20,
        learning_rate=0.001,
        use_scheduler=True,
        scheduler_type='step',
        use_early_stopping=True,
        early_stopping_patience=10,
        save_dir='models/saved_models'
    )

    model = XRDCNN(
        num_classes=config.num_classes,
        input_size=config.input_size,
        dropout_rate=0.5
    )

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型创建完成！")
    print(f"  可训练参数数量: {total_params:,}")

    # 5. 训练模型
    print("\n步骤 5/6: 训练模型...")
    print("-" * 80)
    trainer = XRDTrainer(model, config, device)
    history = trainer.train(train_loader, val_loader, num_epochs=config.num_epochs)

    # 6. 评估模型
    print("\n步骤 6/6: 评估模型...")
    print("-" * 80)
    test_results = trainer.evaluate(test_loader)

    # 计算详细指标
    metrics = calculate_metrics(
        test_results['labels'],
        test_results['predictions'],
        class_names
    )

    # 打印结果
    print_metrics(metrics)

    # 保存模型
    print("\n保存模型...")
    trainer.save_model('models/saved_models/xrd_cnn_model.pth')
    print("模型已保存到: models/saved_models/xrd_cnn_model.pth")

    print("\n" + "=" * 80)
    print("训练和评估完成！")
    print("=" * 80)
    print(f"\n最终测试准确率: {metrics['accuracy'] * 100:.2f}%")
    print(f"最佳验证准确率: {trainer.best_val_acc:.2f}% (Epoch {trainer.best_epoch})")

    # 7. 示例预测
    print("\n" + "=" * 80)
    print("示例预测")
    print("=" * 80)

    # 生成新的图谱进行预测
    for crystal_type in class_names:
        new_spectrum = generator.generate_spectrum(crystal_type, noise_level=0.05)
        new_spectrum_processed = preprocessor.preprocess(
            new_spectrum, normalize=True, smooth=True, method='savgol'
        )

        # 预测
        new_spectrum_tensor = torch.FloatTensor(new_spectrum_processed).unsqueeze(0).unsqueeze(0).to(device)
        model.eval()
        with torch.no_grad():
            output = model(new_spectrum_tensor)
            probabilities = torch.softmax(output, dim=1)
            prediction = output.argmax(1).item()

        print(f"\n真实类别: {crystal_type}")
        print(f"预测类别: {class_names[prediction]}")
        print(f"预测概率:")
        for i, name in enumerate(class_names):
            print(f"  {name}: {probabilities[0, i].item() * 100:.2f}%")

    print("\n" + "=" * 80)
    print("示例脚本执行完成！")
    print("=" * 80)


if __name__ == '__main__':
    main()
