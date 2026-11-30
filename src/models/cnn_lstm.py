"""Compact multichannel temporal CNN followed by a unidirectional LSTM."""
from torch import nn


class CNNLSTM(nn.Module):
    def __init__(self, filters=16, hidden=16, dropout=.5, layers=1, temporal_mean=False):
        super().__init__()
        self.temporal_mean = temporal_mean
        self.features = nn.Sequential(
            nn.Conv1d(22, filters, 15, stride=5, padding=7),
            nn.BatchNorm1d(filters), nn.ELU(), nn.AvgPool1d(3),
        )
        self.sequence = nn.LSTM(filters, hidden, num_layers=layers, batch_first=True)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 4))

    def forward(self, x):
        features = self.features(x.squeeze(1)).transpose(1, 2)
        sequence, (hidden, _) = self.sequence(features)
        return self.classifier(sequence.mean(dim=1) if self.temporal_mean else hidden[-1])
