import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from dataset import AirQualityDataset
from model import LSTMPredictor, MLPRegressor
from trainer import LSTMTrainer, MLPTrainer
from utils import calculate_metrics, plot_training_curves, plot_predictions, plot_error_distribution, \
    plot_feature_importance
import torch
# 创建结果保存目录
os.makedirs('results', exist_ok=True)


def main():
    print("=" * 60)
    print("空气质量(PM2.5)预测项目 - 模块化实现")
    print("=" * 60)

    # 1. 数据准备
    print("[1] 数据准备")
    features = ['TEMP', 'DEWP', 'HUMI', 'PRES', 'Iws', 'precipitation', 'Iprec', 'pm10']
    target = 'pm2.5'

    dataset = AirQualityDataset(features=features, target=target, time_steps=10)
    df = dataset.generate_sample_data(n_samples=5000)

    X_train, y_train, X_test, y_test = dataset.prepare_data(df)
    train_loader = dataset.get_dataloader(X_train, y_train)
    test_loader = dataset.get_dataloader(X_test, y_test, shuffle=False)

    print(f"数据准备完成 - 训练集: {X_train.shape}, 测试集: {X_test.shape}")

    # 2. 模型初始化
    print("\n[2] 模型初始化")
    input_size = len(features)

    # LSTM模型
    lstm_model = LSTMPredictor(input_size=input_size)
    lstm_trainer = LSTMTrainer(lstm_model)

    # MLP模型 - 修正输入维度
    mlp_input_size = input_size * 10  # 展平序列长度
    mlp_model = MLPRegressor(input_size=mlp_input_size)
    mlp_trainer = MLPTrainer(mlp_model)

    print("模型初始化完成")

    # 3. 训练LSTM模型
    print("\n[3] 训练LSTM模型")
    lstm_train_losses, lstm_val_losses = lstm_trainer.train(
        train_loader, test_loader, num_epochs=100
    )

    # 4. 训练MLP模型 - 修正数据处理
    print("\n[4] 训练MLP模型")
    # 准备MLP数据（展平序列）
    X_train_mlp = X_train.reshape(X_train.size(0), -1)
    X_test_mlp = X_test.reshape(X_test.size(0), -1)
    train_loader_mlp = dataset.get_dataloader(X_train_mlp, y_train)
    test_loader_mlp = dataset.get_dataloader(X_test_mlp, y_test, shuffle=False)

    mlp_train_losses, mlp_val_losses = mlp_trainer.train(
        train_loader_mlp, test_loader_mlp, num_epochs=50
    )

    # 5. 模型评估
    print("\n[5] 模型评估")

    # LSTM预测
    lstm_train_pred = lstm_trainer.predict(X_train)
    lstm_test_pred = lstm_trainer.predict(X_test)

    # MLP预测
    mlp_train_pred = mlp_trainer.predict(X_train_mlp)
    mlp_test_pred = mlp_trainer.predict(X_test_mlp)

    # 反标准化
    y_train_orig = dataset.scaler_y.inverse_transform(y_train.numpy().reshape(-1, 1)).flatten()
    y_test_orig = dataset.scaler_y.inverse_transform(y_test.numpy().reshape(-1, 1)).flatten()
    lstm_train_pred_orig = dataset.scaler_y.inverse_transform(lstm_train_pred.reshape(-1, 1)).flatten()
    lstm_test_pred_orig = dataset.scaler_y.inverse_transform(lstm_test_pred.reshape(-1, 1)).flatten()
    mlp_train_pred_orig = dataset.scaler_y.inverse_transform(mlp_train_pred.reshape(-1, 1)).flatten()
    mlp_test_pred_orig = dataset.scaler_y.inverse_transform(mlp_test_pred.reshape(-1, 1)).flatten()

    # 计算指标
    lstm_train_metrics = calculate_metrics(y_train_orig, lstm_train_pred_orig)
    lstm_test_metrics = calculate_metrics(y_test_orig, lstm_test_pred_orig)
    mlp_train_metrics = calculate_metrics(y_train_orig, mlp_train_pred_orig)
    mlp_test_metrics = calculate_metrics(y_test_orig, mlp_test_pred_orig)

    print("LSTM模型性能:")
    print(f"  训练集 - {lstm_train_metrics}")
    print(f"  测试集 - {lstm_test_metrics}")

    print("\nMLP模型性能:")
    print(f"  训练集 - {mlp_train_metrics}")
    print(f"  测试集 - {mlp_test_metrics}")

    # 6. 结果可视化
    print("\n[6] 结果可视化")
    plot_training_curves(lstm_train_losses, lstm_val_losses, mlp_train_losses, mlp_val_losses)
    plot_predictions(y_test_orig, lstm_test_pred_orig, mlp_test_pred_orig)
    plot_error_distribution(
        y_test_orig - lstm_test_pred_orig,
        y_test_orig - mlp_test_pred_orig
    )

    # 7. 特征重要性分析 - 修复版本
    print("\n[7] 特征重要性分析")
    lstm_model.eval()  # 确保模型在评估模式
    with torch.enable_grad():  # 启用梯度计算
        X_sample = X_test[:100].clone().detach().requires_grad_(True)
        lstm_model.zero_grad()  # 清零梯度
        output = lstm_model(X_sample).sum()
        output.backward()

        feature_importance = X_sample.grad.abs().mean(dim=0).mean(dim=0).cpu().numpy()
        importance_df = plot_feature_importance(feature_importance, features)
        print(importance_df)

    # 8. 保存结果
    print("\n[8] 保存结果")
    results_df = pd.DataFrame({
        'Model': ['LSTM', 'MLP'],
        'Train_RMSE': [lstm_train_metrics['RMSE'], mlp_train_metrics['RMSE']],
        'Test_RMSE': [lstm_test_metrics['RMSE'], mlp_test_metrics['RMSE']],
        'Train_MAE': [lstm_train_metrics['MAE'], mlp_train_metrics['MAE']],
        'Test_MAE': [lstm_test_metrics['MAE'], mlp_test_metrics['MAE']],
        'Train_R²': [lstm_train_metrics['R²'], mlp_train_metrics['R²']],
        'Test_R²': [lstm_test_metrics['R²'], mlp_test_metrics['R²']]
    })

    results_df.to_csv('results/model_comparison.csv', index=False)

    predictions_df = pd.DataFrame({
        'actual': y_test_orig,
        'lstm_prediction': lstm_test_pred_orig,
        'mlp_prediction': mlp_test_pred_orig
    })
    predictions_df.to_csv('results/predictions.csv', index=False)

    # 保存模型
    torch.save(lstm_model.state_dict(), 'results/lstm_model.pth')
    torch.save(mlp_model.state_dict(), 'results/mlp_model.pth')

    print("\n项目完成！所有结果已保存至 'results/' 目录。")
    print(f"LSTM测试RMSE: {lstm_test_metrics['RMSE']:.2f}")
    print(f"MLP测试RMSE: {mlp_test_metrics['RMSE']:.2f}")
    print(f"改进幅度: {(mlp_test_metrics['RMSE'] - lstm_test_metrics['RMSE']) / mlp_test_metrics['RMSE'] * 100:.1f}%")


if __name__ == "__main__":
    main()