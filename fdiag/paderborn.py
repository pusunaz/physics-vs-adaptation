"""Paderborn bearing data (Lessmeier et al., PHME 2016) on the bearing-wise splits of Vieira et al. (MSSP 2026).

Input: envelope order spectrum of 1 s crops, WDCNN, two sigmoid outputs (inner race, outer race).
O: spectrum sampled on the shaft-order grid at the record's speed (o0: at the source speed).
S: simulated BPFO / BPFI pulse trains added to healthy source crops with p = 0.25.
"""
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import DATA, DEV, OUT, WDCNN, adabn_copy, check_loss, parse, sample_spectrum, save_predictions

RAW = os.path.join(DATA, "paderborn", "raw")
CACHE = os.path.join(DATA, "paderborn", "cache")
SPLITS = os.environ.get("FDIAG_PU_SPLITS", os.path.join(DATA, "bearing-data-leakage", "data", "splits", "paderborn", "eval"))
RECORDS = os.path.join(os.path.dirname(__file__), "..", "data", "paderborn_records.txt")
FS, CROP, NBIN = 42000, 42000, 21000           # envelope rate, 1 s crops, one-sided spectrum length (1 Hz bins)
GRID = torch.arange(1600) * 0.025              # input grid [0, 40) shaft orders
BPFO, BPFI = 3.0704, 4.9296                    # shaft orders
DIRECTIONS = {"N15toN09": ("N15_M07_F10", "N09_M07_F10"), "N09toN15": ("N09_M07_F10", "N15_M07_F10")}
P_SIM, EPOCHS, BS = 0.25, 30, 32


# ---------------------------------------------------------------- data preparation
def bandpass(x, fs, lo, hi, order=12):
    from scipy import signal
    sos = signal.butter(order, np.asarray([lo, hi], dtype=np.float64) / (0.5 * fs), btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, x, padlen=int(order / 2), padtype="even")


def record(wid):
    """One recording -> envelope (4 FS,), 2560 Hz signal (10 240,), stats (3,), metadata."""
    import soxr
    from scipy import signal as ss
    from scipy.io import loadmat
    speed, load, force, bearing, _ = wid.split("_")
    x = np.asarray(loadmat(os.path.join(RAW, bearing, wid + ".mat"))[wid]["Y"][0, 0][0, 6]["Data"][0], np.float64)
    stats = [x.sum(), (x ** 2).sum(), len(x)]
    e = np.abs(ss.hilbert(bandpass(soxr.resample(x - x.mean(), in_rate=64000, out_rate=FS), FS, 500, 10000)))
    env = np.full(4 * FS, e[min(len(e), 4 * FS) - 1], np.float32)
    env[:min(len(e), 4 * FS)] = e[:4 * FS]
    sens = ss.butter(4, [10, 1000], btype="band", fs=2560, output="sos")
    y = ss.sosfiltfilt(sens, soxr.resample(x - np.mean(x), in_rate=64000, out_rate=2560))[:4 * 2560]
    raw = np.pad(y, (0, 4 * 2560 - len(y)), mode="edge").astype(np.float32)
    meta = dict(waveform_id=wid, bearing_id=bearing, rotational_speed=1500 if speed == "N15" else 900,
                load_torque=0.7 if load == "M07" else 0.1, radial_force=1000 if force == "F10" else 400,
                inner=int(bearing[1] in "IB"), outer=int(bearing[1] in "AB"))
    return env, raw, stats, meta


def prepare():
    """Reads the .mat files in the order of data/paderborn_records.txt and writes
    env.npy     Hilbert envelope of the 500 to 10 000 Hz band at 42 kHz, first 4 s (network input),
    stats.npy   sum, sum of squares and length of the raw 64 kHz signal,
    raw2560.npy first 4 s resampled to 2560 Hz, 10 to 1000 Hz (data properties only),
    meta.csv."""
    ids = open(RECORDS).read().split()
    os.makedirs(CACHE, exist_ok=True)
    env = np.lib.format.open_memmap(os.path.join(CACHE, "env.npy"), mode="w+", dtype=np.float32, shape=(len(ids), 4 * FS))
    raw = np.zeros((len(ids), 4 * 2560), np.float32)
    stats = np.zeros((len(ids), 3))
    meta = []
    for k, wid in enumerate(ids):
        env[k], raw[k], stats[k], m = record(wid)
        meta.append(m)
    env.flush()
    np.save(os.path.join(CACHE, "stats.npy"), stats)
    np.save(os.path.join(CACHE, "raw2560.npy"), raw)
    pd.DataFrame(meta).to_csv(os.path.join(CACHE, "meta.csv"), index=False)


def load_cache():
    meta = pd.read_csv(os.path.join(CACHE, "meta.csv"))
    env = np.load(os.path.join(CACHE, "env.npy"), mmap_mode="r")
    stats = np.load(os.path.join(CACHE, "stats.npy"))
    codes = meta.waveform_id.str[:11].values
    return meta, env, stats, codes


def select(meta, codes, run, src, tgt):
    """Training bearings at the source condition and test bearings at the target condition of split `run`."""
    sp = pd.read_parquet(os.path.join(SPLITS, f"run_{run}.parquet"))
    trb, teb = list(sp.iloc[0, 0]), list(sp.iloc[0, 1])
    tr = np.where(meta.bearing_id.isin(trb).values & (codes == src))[0]
    te = np.where(meta.bearing_id.isin(teb).values & (codes == tgt))[0]
    assert not set(meta.bearing_id.values[tr]) & set(meta.bearing_id.values[te])
    return tr, te


def halves(units, run):
    """Random halves of the target bearings for AdaBN (each half calibrates, the other is scored)."""
    u = sorted(units)
    perm = np.random.default_rng(1000 + run).permutation(len(u))
    return sorted(u[i] for i in perm[:len(u) // 2]), sorted(u[i] for i in perm[len(u) // 2:])


def envelope_spectrum(e):
    """One-sided amplitude spectrum of de-meaned envelope crops e (B, CROP), 1 Hz bins."""
    e = e - e.mean(-1, keepdim=True)
    sp = torch.fft.rfft(e, dim=-1).abs()[:, :NBIN] / e.shape[-1]
    sp[:, 1:] = sp[:, 1:] * 2
    return sp


def synth_fault(e, fr, bpfo, bpfi, gen, force_inner=None):
    """S: decaying pulses (tau 1 to 5 ms) at the BPFO or BPFI period with 1 % jitter, amplitude 0.5 to 3 times the
    envelope std, inner-race pulses modulated by the shaft rotation. force_inner fixes the fault type (data
    properties only). Returns the envelopes and the (inner, outer) labels."""
    B, L = e.shape
    t = torch.arange(L, device=e.device) / FS
    inner = (torch.rand(B, generator=gen, device=e.device) < 0.5).float()
    if force_inner is not None:
        inner = torch.full_like(inner, float(force_inner))
    period = 1.0 / (torch.where(inner > 0, bpfi, bpfo) * fr)
    tau = 1e-3 + 4e-3 * torch.rand(B, generator=gen, device=e.device)
    amp = e.std(-1) * (0.5 + 2.5 * torch.rand(B, generator=gen, device=e.device))
    phase = torch.rand(B, generator=gen, device=e.device) * period
    jit = 1 + 0.01 * torch.randn(B, generator=gen, device=e.device)
    tt = (t[None, :] - phase[:, None]) % (period * jit)[:, None]
    pulses = torch.exp(-tt / tau[:, None])
    mod = torch.where(inner[:, None] > 0, 0.5 + 0.5 * torch.cos(2 * np.pi * fr[:, None] * t[None, :]), torch.ones_like(pulses))
    return e + amp[:, None] * pulses * mod, inner, 1 - inner


# ---------------------------------------------------------------- model and training
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = WDCNN(in_channels=1, n_class=2)
        self.head = nn.Linear(100, 2)

    def forward(self, x):
        f = self.w.features(x[:, None])
        return self.head(f), f


class Split:
    """Envelopes of one split on the GPU, scaled by the global std of the source signals."""

    def __init__(self, src, tgt, run, meta, codes, env, stats):
        tr, te = select(meta, codes, run, src, tgt)
        s = stats[tr]; N = s[:, 2].sum(); mu = s[:, 0].sum() / N
        gstd = float(np.sqrt(s[:, 1].sum() / N - mu ** 2))
        idx = np.concatenate([tr, te])
        self.pos = {g: i for i, g in enumerate(idx)}
        self.E = torch.from_numpy(np.ascontiguousarray(env[idx])).to(DEV) / gstd
        self.fr = torch.tensor(meta.rotational_speed.values / 60.0, dtype=torch.float32, device=DEV)
        self.f_src = float(self.fr[tr[0]])
        Y = meta[["inner", "outer"]].values.astype(np.float32)
        self.y = torch.tensor(Y, device=DEV)
        self.healthy = torch.tensor(Y.sum(1) == 0, device=DEV)
        self.tr, self.te, self.run = tr, te, run
        units = meta.bearing_id.values
        self.ha, _ = halves(set(units[te]), run)
        self.win_te = np.array([(i, k) for i in te for k in range(4)])          # 4 non-overlapping 1 s windows
        self.mA = np.isin(units[self.win_te[:, 0]], self.ha)
        self.unit_te = units[self.win_te[:, 0]]
        self.y_te = Y[self.win_te[:, 0]]
        self.ar = torch.arange(CROP, device=DEV)

    def view(self, e, b, o):
        """Envelope crops (B, CROP) of records b -> 1600-point spectrum on the order grid."""
        fa = self.fr[b]
        fv = fa if o else torch.full_like(fa, self.f_src)
        return sample_spectrum(envelope_spectrum(e), 1.0, GRID.to(DEV)[None] * fv[:, None])

    def crops(self, recs, st):
        rows = torch.tensor([self.pos[int(i)] for i in recs], device=DEV)
        return self.E[rows[:, None], st[:, None] + self.ar[None]]

    def win_input(self, W, o):
        e = self.crops(W[:, 0], torch.tensor(W[:, 1] * CROP, device=DEV))
        return self.view(e, torch.tensor(W[:, 0], device=DEV), o)

    def train(self, cell):
        c = parse(cell)
        torch.manual_seed(0); np.random.seed(0); random.seed(0)
        gen = torch.Generator(device=DEV); gen.manual_seed(0)
        model = Net().to(DEV)
        with torch.no_grad():
            model(self.win_input(np.array([(self.tr[0], 0), (self.tr[0], 1)]), c["o"]))   # materialize the lazy layer
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        tr_t = torch.tensor(self.tr, device=DEV)
        for ep in range(EPOCHS):
            model.train()
            for b in tr_t[torch.randperm(len(tr_t), device=DEV, generator=gen)].split(BS):
                if len(b) < 2:
                    continue
                st = torch.randint(0, 4 * FS - CROP + 1, (len(b),), device=DEV, generator=gen)
                e = self.crops(b.tolist(), st)
                e = e * torch.normal(1.0, 0.3, (len(b), 1), device=DEV, generator=gen).abs()
                y = self.y[b].clone()
                if c["s"]:
                    m = self.healthy[b] & (torch.rand(len(b), device=DEV, generator=gen) < P_SIM)
                    if m.any():
                        k = int(m.sum())
                        e2, inn, out = synth_fault(e[m], self.fr[b][m], torch.full((k,), BPFO, device=DEV),
                                                   torch.full((k,), BPFI, device=DEV), gen)
                        e = e.clone(); e[m] = e2; y[m, 0], y[m, 1] = inn, out
                loss = F.binary_cross_entropy_with_logits(model(self.view(e, b, c["o"]))[0], y)
                check_loss(loss)
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        return model

    def score(self, model, W, o):
        with torch.no_grad():
            return torch.cat([torch.sigmoid(model(self.win_input(W[i:i + 256], o))[0]).cpu()
                              for i in range(0, len(W), 256)]).numpy()

    def run_cell(self, cell):
        """Scores of the target windows with frozen BN (P_F) and after AdaBN (P_A)."""
        o = parse(cell)["o"]
        model = self.train(cell)
        PF = self.score(model, self.win_te, o)
        PA = np.zeros_like(PF)
        for cal, sc in ((self.mA, ~self.mA), (~self.mA, self.mA)):
            Wc = self.win_te[cal]
            m2 = adabn_copy(model, lambda m, bi, Wc=Wc: m(self.win_input(Wc[bi], o)), len(Wc), seed=self.run)
            PA[sc] = self.score(m2, self.win_te[sc], o)
        return PF, PA


def run(direction, reps, cells):
    """reps: Vieira split numbers (5 to 104 in the paper)."""
    src, tgt = DIRECTIONS[direction]
    meta, env, stats, codes = load_cache()
    for r in reps:
        S = Split(src, tgt, r, meta, codes, env, stats)
        for cell in cells:
            PF, PA = S.run_cell(cell)
            save_predictions(os.path.join(OUT, "predictions", "PU", direction, f"{cell}_run{r}.npz"),
                             P_F=PF, P_A=PA, unit=S.unit_te, y=S.y_te)
            print("PU", direction, cell, f"run{r}", flush=True)
