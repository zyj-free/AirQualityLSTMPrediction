import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset
import torch


class AirQualityDataset:
    def __init__(self, features, target, time_steps=10):
        self.features = features
        self.target = target
        self.time_steps = time_steps
        self.scaler_X = MinMaxScaler()
        self.scaler_y = MinMaxScaler()

    def generate_sample_data(self, n_samples=5000):
        """生成模拟空气质量数据"""
        dates = pd.date_range(start='2010-01-01', periods=n_samples, freq='D')

        # 模拟真实的气象和污染数据模式
        temp = 20 + 15 * np.sin(np.arange(n_samples) * 2 * np.pi / 365) + np.random.normal(0, 5, n_samples)
        humidity = 60 + 20 * np.cos(np.arange(n_samples) * 2 * np.pi / 365) + np.random.normal(0, 10, n_samples)
        wind_speed = 3 + 2 * np.random.exponential(1, n_samples)
        pressure = 1013 + 10 * np.sin(np.arange(n_samples) * 2 * np.pi / 180) + np.random.normal(0, 5, n_samples)

        # PM2.5计算
        pm25_trend = 50 + 30 * np.sin(np.arange(n_samples) * 2 * np.pi / 365 * 2)
        pm25_seasonal = 20 * np.sin(np.arange(n_samples) * 2 * np.pi / 365)
        pm25_weather_effect = -0.3 * temp + 0.5 * humidity - 5 * wind_speed
        pm25_noise = np.random.normal(0, 15, n_samples)
        pm25 = pm25_trend + pm25_seasonal + pm25_weather_effect + pm25_noise
        pm25 = np.clip(pm25, 0, 500)

        pm10 = pm25 * 1.5 + np.random.normal(0, 10, n_samples)
        pm10 = np.clip(pm10, 0, 600)

        df = pd.DataFrame({
            'date': dates,
            'pm2.5': pm25,
            'pm10': pm10,
            'TEMP': temp,
            'DEWP': temp - 5 + np.random.normal(0, 2, n_samples),
            'HUMI': humidity,
            'PRES': pressure,
            'Iws': wind_speed * 10,
            'precipitation': np.random.exponential(2, n_samples),
            'Iprec': np.random.exponential(1, n_samples)
        })

        return df

    def create_sequences(self, X, y):
        """创建时间序列数据"""
        X_seq, y_seq = [], []
        for i in range(len(X) - self.time_steps):
            X_seq.append(X[i:(i + self.time_steps)])
            y_seq.append(y[i + self.time_steps])
        return np.array(X_seq), np.array(y_seq)

    def prepare_data(self, df, test_ratio=0.2):
        """准备训练和测试数据"""
        X = df[self.features].values
        y = df[self.target].values

        # 标准化
        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

        # 创建序列
        X_seq, y_seq = self.create_sequences(X_scaled, y_scaled)

        # 划分数据
        split_idx = int((1 - test_ratio) * len(X_seq))
        X_train, X_test = X_seq[:split_idx], X_seq[split_idx:]
        y_train, y_test = y_seq[:split_idx], y_seq[split_idx:]

        # 转换为Tensor
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.FloatTensor(y_train)
        X_test_tensor = torch.FloatTensor(X_test)
        y_test_tensor = torch.FloatTensor(y_test)

        return X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor

    def get_dataloader(self, X_tensor, y_tensor, batch_size=64, shuffle=True):
        """创建DataLoader"""
        dataset = TensorDataset(X_tensor, y_tensor)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)