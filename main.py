# import torch
# import torch.nn as nn
#
#
# class LSTMPredictor(nn.Module):
#     def __init__(self, input_size, hidden_size=128, num_layers=3, output_size=1, dropout=0.3, bidirectional=False):
#         super(LSTMPredictor, self).__init__()
#         self.hidden_size = hidden_size
#         self.num_layers = num_layers
#         self.bidirectional = bidirectional
#         lstm_directions = 2 if bidirectional else 1
#
#         self.lstm = nn.LSTM(
#             input_size=input_size,
#             hidden_size=hidden_size,
#             num_layers=num_layers,
#             batch_first=True,
#             dropout=dropout if num_layers > 1 else 0,
#             bidirectional=bidirectional
#         )
#
#         self.dropout = nn.Dropout(dropout)
#         self.fc = nn.Linear(hidden_size * lstm_directions, output_size)
#         self.layer_norm = nn.LayerNorm(hidden_size * lstm_directions)
#
#     def forward(self, x):
#         lstm_out, _ = self.lstm(x)
#         last_output = lstm_out[:, -1, :]  # 取最后一个时间步
#         last_output = self.layer_norm(last_output)  # 层归一化
#         output = self.dropout(last_output)
#         output = self.fc(output)
#         return output
#
#
# class GRUPredictor(nn.Module):
#     """GRU变体，有时比LSTM表现更好"""
#
#     def __init__(self, input_size, hidden_size=128, num_layers=3, output_size=1, dropout=0.3):
#         super(GRUPredictor, self).__init__()
#         self.hidden_size = hidden_size
#         self.num_layers = num_layers
#
#         self.gru = nn.GRU(
#             input_size=input_size,
#             hidden_size=hidden_size,
#             num_layers=num_layers,
#             batch_first=True,
#             dropout=dropout if num_layers > 1 else 0
#         )
#
#         self.dropout = nn.Dropout(dropout)
#         self.fc = nn.Linear(hidden_size, output_size)
#         self.layer_norm = nn.LayerNorm(hidden_size)
#
#     def forward(self, x):
#         gru_out, _ = self.gru(x)
#         last_output = gru_out[:, -1, :]
#         last_output = self.layer_norm(last_output)
#         output = self.dropout(last_output)
#         output = self.fc(output)
#         return output
#
#
# class TransformerPredictor(nn.Module):
#     """Transformer架构用于时间序列预测"""
#
#     def __init__(self, input_size, d_model=64, nhead=8, num_layers=3, output_size=1, dropout=0.1):
#         super(TransformerPredictor, self).__init__()
#
#         # 输入投影层
#         self.input_projection = nn.Linear(input_size, d_model)
#
#         # 位置编码
#         self.pos_encoding = nn.Parameter(torch.zeros(1, 10, d_model))  # 假设时间步长为10
#
#         # Transformer编码器
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=d_model,
#             nhead=nhead,
#             dim_feedforward=d_model * 4,
#             dropout=dropout,
#             batch_first=True
#         )
#         self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
#
#         # 输出层
#         self.fc = nn.Linear(d_model, output_size)
#         self.dropout = nn.Dropout(dropout)
#
#     def forward(self, x):
#         # 输入投影
#         x = self.input_projection(x)
#
#         # 添加位置编码
#         x = x + self.pos_encoding[:, :x.size(1), :]
#
#         # Transformer编码
#         x = self.transformer(x)
#
#         # 使用最后一个时间步的输出
#         output = self.dropout(x[:, -1, :])
#         output = self.fc(output)
#         return output
#
#
# class AdvancedMLPRegressor(nn.Module):
#     """更复杂的MLP，带残差连接"""
#
#     def __init__(self, input_size, hidden_sizes=[256, 128, 64], output_size=1, dropout=0.2):
#         super(AdvancedMLPRegressor, self).__init__()
#
#         layers = []
#         prev_size = input_size
#
#         for i, hidden_size in enumerate(hidden_sizes):
#             layers.extend([
#                 nn.Linear(prev_size, hidden_size),
#                 nn.BatchNorm1d(hidden_size),
#                 nn.ReLU(),
#                 nn.Dropout(dropout)
#             ])
#             prev_size = hidden_size
#
#         layers.append(nn.Linear(prev_size, output_size))
#
#         self.network = nn.Sequential(*layers)
#
#     def forward(self, x):
#         # 对于序列数据，展平处理
#         if x.dim() == 3:
#             batch_size, seq_len, features = x.size()
#             x = x.view(batch_size, -1)  # 展平为二维
#
#         return self.network(x)
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from dataset import AirQualityDataset
from model import LSTMPredictor, AdvancedMLPRegressor, GRUPredictor, TransformerPredictor
from trainer import LSTMTrainer, MLPTrainer
from utils import calculate_metrics, plot_training_curves, plot_predictions, plot_error_distribution, \
    plot_feature_importance
import torch
# 创建结果保存目录
os.makedirs('results_advanced', exist_ok=True)


def main():
    print("=" * 60)
    print("空气质量(PM2.5)预测项目 - 优化版")
    print("=" * 60)

    # 1. 数据准备
    print("[1] 数据准备")
    features = ['TEMP', 'DEWP', 'HUMI', 'PRES', 'Iws', 'precipitation', 'Iprec', 'pm10']
    target = 'pm2.5'

    dataset = AirQualityDataset(features=features, target=target, time_steps=10)
    df = dataset.generate_sample_data(n_samples=8000)  # 增加数据量

    # 使用标准缩放器替代最小最大缩放器
    X_train, y_train, X_test, y_test = dataset.prepare_data(df, test_ratio=0.15)  # 减少测试比例
    train_loader = dataset.get_dataloader(X_train, y_train, batch_size=128)
    test_loader = dataset.get_dataloader(X_test, y_test, batch_size=128, shuffle=False)

    print(f"数据准备完成 - 训练集: {X_train.shape}, 测试集: {X_test.shape}")

    # 2. 模型初始化 - 尝试多种架构
    print("\n[2] 模型初始化")
    input_size = len(features)

    # LSTM模型（优化版）
    lstm_model = LSTMPredictor(
        input_size=input_size,
        hidden_size=128,
        num_layers=3,
        dropout=0.2
    )
    lstm_trainer = LSTMTrainer(lstm_model, learning_rate=0.001, weight_decay=1e-5)

    # 高级MLP模型
    mlp_input_size = input_size * 10
    mlp_model = AdvancedMLPRegressor(
        input_size=mlp_input_size,
        hidden_sizes=[256, 128, 64],
        dropout=0.2
    )
    mlp_trainer = MLPTrainer(mlp_model, learning_rate=0.001, weight_decay=1e-5)

    # GRU模型（备用）
    gru_model = GRUPredictor(
        input_size=input_size,
        hidden_size=128,
        num_layers=3,
        dropout=0.2
    )
    gru_trainer = LSTMTrainer(gru_model, learning_rate=0.001, weight_decay=1e-5)

    print("模型初始化完成")

    # 3. 训练LSTM模型
    print("\n[3] 训练LSTM模型")
    lstm_train_losses, lstm_val_losses = lstm_trainer.train(
        train_loader, test_loader, num_epochs=150  # 增加训练轮数
    )

    # 4. 训练高级MLP模型
    print("\n[4] 训练高级MLP模型")
    X_train_mlp = X_train.reshape(X_train.size(0), -1)
    X_test_mlp = X_test.reshape(X_test.size(0), -1)
    train_loader_mlp = dataset.get_dataloader(X_train_mlp, y_train, batch_size=128)
    test_loader_mlp = dataset.get_dataloader(X_test_mlp, y_test, batch_size=128, shuffle=False)

    mlp_train_losses, mlp_val_losses = mlp_trainer.train(
        train_loader_mlp, test_loader_mlp, num_epochs=100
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

    print("\n高级MLP模型性能:")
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

    # 7. 特征重要性分析
    print("\n[7] 特征重要性分析")
    lstm_model.eval()
    with torch.enable_grad():
        X_sample = X_test[:100].clone().detach().requires_grad_(True)
        lstm_model.zero_grad()
        output = lstm_model(X_sample).sum()
        output.backward()

        feature_importance = X_sample.grad.abs().mean(dim=0).mean(dim=0).cpu().numpy()
        importance_df = plot_feature_importance(feature_importance, features)
        print(importance_df)

    # 8. 保存结果
    print("\n[8] 保存结果")
    results_df = pd.DataFrame({
        'Model': ['LSTM', 'Advanced_MLP'],
        'Train_RMSE': [lstm_train_metrics['RMSE'], mlp_train_metrics['RMSE']],
        'Test_RMSE': [lstm_test_metrics['RMSE'], mlp_test_metrics['RMSE']],
        'Train_MAE': [lstm_train_metrics['MAE'], mlp_train_metrics['MAE']],
        'Test_MAE': [lstm_test_metrics['MAE'], mlp_test_metrics['MAE']],
        'Train_R²': [lstm_train_metrics['R²'], mlp_train_metrics['R²']],
        'Test_R²': [lstm_test_metrics['R²'], mlp_test_metrics['R²']]
    })

    results_df.to_csv('results_advanced/model_comparison_optimized.csv', index=False)

    predictions_df = pd.DataFrame({
        'actual': y_test_orig,
        'lstm_prediction': lstm_test_pred_orig,
        'mlp_prediction': mlp_test_pred_orig
    })
    predictions_df.to_csv('results_advanced/predictions_optimized.csv', index=False)

    # 保存模型
    torch.save(lstm_model.state_dict(), 'results_advanced/optimized_lstm_model.pth')
    torch.save(mlp_model.state_dict(), 'results_advanced/optimized_mlp_model.pth')

    print("\n优化版项目完成！所有结果已保存至 'results_advanced/' 目录。")
    print(f"LSTM测试RMSE: {lstm_test_metrics['RMSE']:.2f}")
    print(f"MLP测试RMSE: {mlp_test_metrics['RMSE']:.2f}")

    if lstm_test_metrics['RMSE'] < mlp_test_metrics['RMSE']:
        improvement = ((mlp_test_metrics['RMSE'] - lstm_test_metrics['RMSE']) / mlp_test_metrics['RMSE']) * 100
        print(f"LSTM相对MLP改进: {improvement:.2f}%")
    else:
        improvement = ((lstm_test_metrics['RMSE'] - mlp_test_metrics['RMSE']) / lstm_test_metrics['RMSE']) * 100
        print(f"MLP相对LSTM改进: {abs(improvement):.2f}%")


if __name__ == "__main__":
    main()