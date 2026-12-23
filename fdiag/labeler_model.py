"""Labeling-machine network: per-position 1D-CNN-BiLSTM on raw 3-axis crops plus an envelope-spectrum branch.

Weights are shared across the three sensor positions, each position has its own linear head, and the fused output is
the masked mean of the per-position log-probabilities. Absent positions are not encoded.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

CONV_K = 420


class Encoder(nn.Module):
    def __init__(self, cin, width=64, conv_k=CONV_K):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(cin, 32, conv_k, stride=8, padding=(conv_k - 8) // 2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, width, 8), nn.BatchNorm1d(width), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(width, width, 8), nn.BatchNorm1d(width), nn.ReLU(), nn.MaxPool1d(2))
        self.lstm = nn.LSTM(width, 64, batch_first=True, bidirectional=True)

    def forward(self, x):                                   # (B, C, L) -> (B, 128)
        h, _ = self.lstm(self.conv(x).transpose(1, 2))
        return h.mean(1)


class SpecEncoder(nn.Module):
    """3 axis spectra -> 64-d with LayerNorm, so AdaBN only acts on the raw branch."""

    def __init__(self, d=64, n_axes=3):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(n_axes, 32, 9, stride=2), nn.ReLU(), nn.MaxPool1d(2),
                                 nn.Conv1d(32, d, 9, stride=2), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
        self.norm = nn.LayerNorm(d)

    def forward(self, s):
        return self.norm(self.net(s).squeeze(-1))


class LabNet(nn.Module):
    def __init__(self, n_out, n_axes=3):
        super().__init__()
        self.enc = Encoder(n_axes)
        self.spec = SpecEncoder(n_axes=n_axes)
        self.heads = nn.ModuleList([nn.Linear(192, n_out) for _ in range(3)])

    def forward(self, x, mask, sp):
        """x (B, 3 positions, 3 axes, L), mask (B, 3) present positions, sp (B, 3, 3, 2048).
        Returns fused and per-position log-probabilities and the per-position features."""
        B = x.shape[0]
        m = mask.flatten() > 0
        z = x.new_zeros(B * 3, 128); z[m] = self.enc(x.flatten(0, 1)[m])
        zs = x.new_zeros(B * 3, 64); zs[m] = self.spec(sp.flatten(0, 1)[m])
        h = torch.cat([z.view(B, 3, -1), zs.view(B, 3, -1)], -1)
        per = F.log_softmax(torch.stack([hd(h[:, i]) for i, hd in enumerate(self.heads)], 1), -1)
        mk = mask[:, :, None]
        fused = F.log_softmax((per * mk).sum(1) / mk.sum(1).clamp(min=1), -1)
        return dict(out=fused, per=per, h=h)
