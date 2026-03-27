import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


class ModelTrainer:
    def __init__(self, model, criterion, optimizer, device='cpu'):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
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
            self.optimizer.step()

            total_loss += loss.item()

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
    def __init__(self, model, learning_rate=0.001, device='cpu'):
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        super().__init__(model, criterion, optimizer, device)

    def train(self, train_loader, val_loader, num_epochs=100, patience=10):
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
            else:
                patience_counter += 1

            if (epoch + 1) % 20 == 0:
                print(f'LSTM Epoch [{epoch + 1}/{num_epochs}], Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')

            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

        return train_losses, val_losses


class MLPTrainer(ModelTrainer):
    def __init__(self, model, learning_rate=0.001, device='cpu'):
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        super().__init__(model, criterion, optimizer, device)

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
                print(f'MLP Epoch [{epoch + 1}/{num_epochs}], Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')

        return train_losses, val_losses