import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import math


class CosineAnnealingWarmUpScheduler(optim.lr_scheduler._LRScheduler):
    """余弦退火学习率调度器，带预热"""

    def __init__(self, optimizer, T_max, eta_min=0, last_epoch=-1, warmup_epochs=5):
        self.T_max = T_max
        self.eta_min = eta_min
        self.warmup_epochs = warmup_epochs
        super(CosineAnnealingWarmUpScheduler, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            # 预热阶段：线性增长
            return [base_lr * (self.last_epoch + 1) / self.warmup_epochs
                    for base_lr in self.base_lrs]
        else:
            # 余弦退火阶段
            progress = (self.last_epoch - self.warmup_epochs) / (self.T_max - self.warmup_epochs)
            cosine_factor = 0.5 * (1 + math.cos(math.pi * progress))
            return [self.eta_min + (base_lr - self.eta_min) * cosine_factor
                    for base_lr in self.base_lrs]


class ModelTrainer:
    def __init__(self, model, criterion, optimizer, scheduler=None, device='cpu'):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device

    def train_epoch(self, dataloader):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0

        for batch_x, batch_y in dataloader:
            batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)

            self.optimizer.zero_grad()
            predictions = self.model(batch_x)
            loss = self.criterion(predictions.squeeze(), batch_y)
            loss.backward()

            # 梯度裁剪防止爆炸
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            total_loss += loss.item()

        # 更新学习率
        if self.scheduler:
            self.scheduler.step()

        return total_loss / len(dataloader)

    def evaluate(self, X_tensor, y_tensor):
        """评估模型"""
        self.model.eval()
        with torch.no_grad():
            X_tensor, y_tensor = X_tensor.to(self.device), y_tensor.to(self.device)
            predictions = self.model(X_tensor)
            loss = self.criterion(predictions.squeeze(), y_tensor)
        return loss.item()

    def predict(self, X_tensor):
        """预测"""
        self.model.eval()
        with torch.no_grad():
            X_tensor = X_tensor.to(self.device)
            predictions = self.model(X_tensor)
        return predictions.cpu().numpy()


class LSTMTrainer(ModelTrainer):
    def __init__(self, model, learning_rate=0.001, weight_decay=1e-5, device='cpu'):
        criterion = nn.MSELoss()
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        scheduler = CosineAnnealingWarmUpScheduler(optimizer, T_max=100, warmup_epochs=5)
        super().__init__(model, criterion, optimizer, scheduler, device)

    def train(self, train_loader, val_loader, num_epochs=100, patience=15):
        """训练LSTM模型"""
        train_losses = []
        val_losses = []
        best_val_loss = float('inf')
        patience_counter = 0

        for epoch in range(num_epochs):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.evaluate(val_loader.dataset.tensors[0], val_loader.dataset.tensors[1])

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # 保存最佳模型
                torch.save(self.model.state_dict(), 'results/best_lstm_model.pth')
            else:
                patience_counter += 1

            if (epoch + 1) % 20 == 0:
                current_lr = self.optimizer.param_groups[0]['lr']
                print(f'Epoch [{epoch + 1}/{num_epochs}], LR: {current_lr:.6f}, '
                      f'Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')

            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

        return train_losses, val_losses


class MLPTrainer(ModelTrainer):
    def __init__(self, model, learning_rate=0.001, weight_decay=1e-5, device='cpu'):
        criterion = nn.MSELoss()
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        scheduler = CosineAnnealingWarmUpScheduler(optimizer, T_max=50, warmup_epochs=3)
        super().__init__(model, criterion, optimizer, scheduler, device)

    def train(self, train_loader, val_loader, num_epochs=50):
        """训练MLP模型"""
        train_losses = []
        val_losses = []

        for epoch in range(num_epochs):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.evaluate(val_loader.dataset.tensors[0], val_loader.dataset.tensors[1])

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            if (epoch + 1) % 10 == 0:
                current_lr = self.optimizer.param_groups[0]['lr']
                print(f'MLP Epoch [{epoch + 1}/{num_epochs}], LR: {current_lr:.6f}, '
                      f'Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')

        return train_losses, val_losses