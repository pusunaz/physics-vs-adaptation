"""Paths, deterministic mode, WDCNN, AdaBN and spectrum interpolation shared by the three datasets.

Import this module before torch initializes CUDA, since it sets CUBLAS_WORKSPACE_CONFIG.
"""
import copy
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np   # noqa: E402
import torch         # noqa: E402
import torch.nn as nn            # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.environ.get("FDIAG_DATA", os.path.join(ROOT, "data"))
OUT = os.environ.get("FDIAG_OUT", os.path.join(ROOT, "outputs"))
DEV = "cuda"
CELLS = ("o0s0", "o1s0", "o0s1", "o1s1")


def set_deterministic():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)   # warns for ops without a deterministic kernel (median)


def parse(cell):
    """'o1s0' -> order normalization on, simulated faults off."""
    return dict(o=cell[1] == "1", s=cell[3] == "1")


def check_loss(loss):
    if not bool(torch.isfinite(loss).all()):
        raise FloatingPointError("non-finite loss")


# ---------------------------------------------------------------- WDCNN (Zhang et al., Sensors 2017)
class ConvBnPool1D(nn.Module):
    def __init__(self, cin, cout, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm1d(cout)
        self.pool = nn.MaxPool1d(2, stride=2)

    def forward(self, x):
        return F.relu(self.pool(self.bn(self.conv(x))))


class WDCNN(nn.Module):
    """WDCNN in the configuration of Vieira et al. (MSSP 2026), modules built in their order."""

    def __init__(self, in_channels, n_class):
        super().__init__()
        self.conv_layers = nn.Sequential(
            ConvBnPool1D(in_channels, 16, kernel_size=64, stride=16, padding=24),
            ConvBnPool1D(16, 32), ConvBnPool1D(32, 64), ConvBnPool1D(64, 64), ConvBnPool1D(64, 64, padding=0))
        self.bn = nn.BatchNorm1d(100)
        self.fc = nn.LazyLinear(100)
        self.out = nn.Linear(100, n_class)   # not used in the forward pass, its random initialization is part of the seeded draw

    def features(self, x):
        return F.relu(self.bn(self.fc(torch.flatten(self.conv_layers(x), 1))))


# ---------------------------------------------------------------- AdaBN (Li et al., Pattern Recognit. 2018)
def bn_batches(n, seed, sort=False):
    """Fixed shuffled calibration batches of 512, a final batch < 256 merged into the previous one."""
    order = np.random.default_rng(seed).permutation(n)
    b = [order[i:i + 512] for i in range(0, n, 512)]
    if len(b) > 1 and len(b[-1]) < 256:
        b[-2] = np.concatenate([b[-2], b[-1]]); b = b[:-1]
    return [np.sort(x) for x in b] if sort else b


def adabn_copy(model, forward, n, seed, sort=False):
    """Copy of the model with BN statistics re-estimated on n calibration items. forward(model, idx) runs one batch."""
    m = copy.deepcopy(model)
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm1d):
            mod.reset_running_stats(); mod.momentum = None
    m.train()
    with torch.no_grad():
        for b in bn_batches(n, seed, sort):
            forward(m, b)
    m.eval()
    return m


# ---------------------------------------------------------------- spectra
def sample_spectrum(sp, df, f):
    """Linear interpolation of spectra sp (N, bins, spacing df Hz) at frequencies f (N, G) Hz, zero beyond the last bin."""
    x = f / df
    i0 = x.floor().long()
    w = (x - i0).clamp(0, 1)
    nb = sp.shape[-1]
    valid = (i0 < nb - 1).float()
    i0c = i0.clamp(0, nb - 2)
    return (torch.gather(sp, -1, i0c) * (1 - w) + torch.gather(sp, -1, i0c + 1) * w) * valid


def save_predictions(fn, **arrs):
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    np.savez_compressed(fn, **arrs)
