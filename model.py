import torch
import torch.nn as nn


class LSTMPredictor(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=3, output_size=1, dropout=0.3, bidirectional=False):
        super(LSTMPredictor, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        lstm_directions = 2 if bidirectional else 1

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * lstm_directions, output_size)
        self.layer_norm = nn.LayerNorm(hidden_size * lstm_directions)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]  # 取最后一个时间步
        last_output = self.layer_norm(last_output)  # 层归一化
        output = self.dropout(last_output)
        output = self.fc(output)
        return output


class GRUPredictor(nn.Module):
    """GRU变体，有时比LSTM表现更好"""

    def __init__(self, input_size, hidden_size=128, num_layers=3, output_size=1, dropout=0.3):
        super(GRUPredictor, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, x):
        gru_out, _ = self.gru(x)
        last_output = gru_out[:, -1, :]
        last_output = self.layer_norm(last_output)
        output = self.dropout(last_output)
        output = self.fc(output)
        return output


class TransformerPredictor(nn.Module):
    """Transformer架构用于时间序列预测"""

    def __init__(self, input_size, d_model=64, nhead=8, num_layers=3, output_size=1, dropout=0.1):
        super(TransformerPredictor, self).__init__()

        # 输入投影层
        self.input_projection = nn.Linear(input_size, d_model)

        # 位置编码
        self.pos_encoding = nn.Parameter(torch.zeros(1, 10, d_model))  # 假设时间步长为10

        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 输出层
        self.fc = nn.Linear(d_model, output_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 输入投影
        x = self.input_projection(x)

        # 添加位置编码
        x = x + self.pos_encoding[:, :x.size(1), :]

        # Transformer编码
        x = self.transformer(x)

        # 使用最后一个时间步的输出
        output = self.dropout(x[:, -1, :])
        output = self.fc(output)
        return output


class AdvancedMLPRegressor(nn.Module):
    """更复杂的MLP，带残差连接"""

    def __init__(self, input_size, hidden_sizes=[256, 128, 64], output_size=1, dropout=0.2):
        super(AdvancedMLPRegressor, self).__init__()

        layers = []
        prev_size = input_size

        for i, hidden_size in enumerate(hidden_sizes):
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_size = hidden_size

        layers.append(nn.Linear(prev_size, output_size))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        # 对于序列数据，展平处理
        if x.dim() == 3:
            batch_size, seq_len, features = x.size()
            x = x.view(batch_size, -1)  # 展平为二维

        return self.network(x)