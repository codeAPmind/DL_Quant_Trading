import torch
import torch.nn as nn

class TemporalAttention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.W = nn.Linear(hidden_size, hidden_size)
        self.v = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, x):
        s = self.v(torch.tanh(self.W(x)))
        w = torch.softmax(s, dim=1)
        return (w * x).sum(dim=1)

class LSTMAlphaModel(nn.Module):
    def __init__(self, n_features, hidden_size=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.bn = nn.BatchNorm1d(n_features)
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.attn = TemporalAttention(hidden_size)
        self.head = nn.Sequential(nn.Linear(hidden_size, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x):
        b, s, f = x.shape
        x = self.bn(x.reshape(-1, f)).reshape(b, s, f)
        o, _ = self.lstm(x)
        return self.head(self.attn(o))
