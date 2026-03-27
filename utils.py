import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import torch
import pandas as pd


def calculate_metrics(y_true, y_pred):
    """计算评估指标"""
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'R²': r2}


def plot_training_curves(train_losses, val_losses, mlp_train_losses=None, mlp_val_losses=None):
    """绘制训练曲线"""
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='LSTM Training Loss', color='blue')
    plt.plot(val_losses, label='LSTM Validation Loss', color='orange')
    if mlp_train_losses and mlp_val_losses:
        plt.plot(mlp_train_losses, label='MLP Training Loss', color='green', linestyle='--')
        plt.plot(mlp_val_losses, label='MLP Validation Loss', color='red', linestyle='--')
    plt.title('Training & Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/training_curves.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_predictions(y_true, lstm_pred, mlp_pred, title="Prediction Comparison"):
    """绘制预测结果对比图"""
    plt.figure(figsize=(12, 6))
    plt.plot(y_true[-200:], label='Actual', color='black', linewidth=2)
    plt.plot(lstm_pred[-200:], label='LSTM Prediction', color='blue', alpha=0.8)
    plt.plot(mlp_pred[-200:], label='MLP Prediction', color='red', alpha=0.8)
    plt.title(title)
    plt.xlabel('Time Points')
    plt.ylabel('PM2.5 Concentration')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('results/prediction_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_error_distribution(errors_lstm, errors_mlp):
    """绘制误差分布图"""
    plt.figure(figsize=(10, 6))
    plt.hist(errors_lstm, bins=50, alpha=0.6, label='LSTM Errors', color='blue', density=True)
    plt.hist(errors_mlp, bins=50, alpha=0.6, label='MLP Errors', color='red', density=True)
    plt.title('Error Distribution Comparison')
    plt.xlabel('Error (Actual - Predicted)')
    plt.ylabel('Density')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('results/error_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_feature_importance(importance_scores, feature_names):
    """绘制特征重要性图"""
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance_scores
    }).sort_values(by='Importance', ascending=False)

    plt.figure(figsize=(10, 6))
    sns.barplot(data=importance_df, x='Importance', y='Feature', palette='viridis')
    plt.title('Feature Importance Analysis')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig('results/feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()

    return importance_df