"""Fraunhofer EAS unbalance data (Mey et al., ETFA 2020), sensor Vibration_1, 4096 Hz.

Binary unbalance detection (level > 0) on 1 s windows. Input: |rfft(Hann x)| sampled on a 1600-point grid of shaft
orders [0, 40), WDCNN.
O: grid at the window's plateau speed (o0: at the mean source speed).
S: a 1x sinusoid with amplitude U(0.5, 3) x healthy RMS x (f / f_ref)^2 added to healthy source windows with p = 0.25.
"""
import math
import os
import random
import zipfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import DATA, DEV, OUT, WDCNN, adabn_copy, check_loss, parse, save_predictions

ZIP = os.path.join(DATA, "fraunhofer", "fraunhofer_eas_dataset_for_unbalance_detection_v1.zip")
CACHE = os.path.join(DATA, "fraunhofer", "cache")
FS, NB = 4096, 2049
GRID = torch.arange(1600) * 0.025
BANDS = {"L": (1050.0, 1250.0), "H": (1750.0, 1950.0)}
DIRECTIONS = {"LH": ("D", "L", "E", "H"), "HL": ("D", "H", "E", "L")}   # train on D (development), test on E
P_SIM, EPOCHS, BS = 0.25, 30, 32


# ---------------------------------------------------------------- cleaning (after Iunusova & Archenti, 2025)
def plateaus(v):
    ch = np.where(np.abs(np.diff(v)) > 1e-3)[0] + 1
    b = np.concatenate([[0], ch, [len(v)]])
    return [(int(b[i]), int(b[i + 1])) for i in range(len(b) - 1)]


def clean(df):
    """Sample mask of removed data, plateaus of the input voltage and cycle index per sample.
    Removed: unstable start, +-1 s around voltage steps, the settling after a cycle change, invalid RPM and 1 s blocks
    deviating > 10 % from the plateau median, and the run-down at the end of the recording."""
    v = df["V_in"].values; rpm = df["Measured_RPM"].values; n = len(v)
    bad = np.zeros(n, bool)
    pl = plateaus(v)
    med = np.zeros(n)
    for s, e in pl:
        ok = (rpm[s:e] > 100) & (rpm[s:e] < 3000)
        med[s:e] = np.median(rpm[s:e][ok]) if ok.any() else 0
    sec = n // FS
    rpm_s = np.array([np.median(rpm[i * FS:(i + 1) * FS]) for i in range(sec)])
    med_s = np.array([med[i * FS] for i in range(sec)])
    valid = (rpm > 100) & (rpm < 3000) & (v > 0.5)
    ok_s = (np.abs(rpm_s - med_s) <= 0.10 * np.maximum(med_s, 1)) & np.array([valid[i * FS:(i + 1) * FS].all() for i in range(sec)])

    def settled(start):
        run = 0
        for i in range(start, sec):
            run = run + 1 if ok_s[i] else 0
            if run >= 5:
                return i - 4
        return sec
    bad[:settled(0) * FS] = True
    for s, _ in pl[1:]:
        bad[max(0, s - FS):min(n, s + FS)] = True
    drops = [i for i in range(1, len(pl)) if v[pl[i][0]] - v[pl[i - 1][0]] < -1.0 and v[pl[i][0]] > 0.5]
    end_drop = drops[1] if len(drops) >= 2 else None
    cyc_start = []
    for i in drops[:1]:
        s = pl[i][0]
        bad[s:settled(s // FS) * FS] = True; cyc_start.append(s)
    bad |= ~((rpm > 100) & (rpm < 3000))
    for i in range(sec):
        if abs(rpm_s[i] - med_s[i]) > 0.10 * max(med_s[i], 1):
            bad[i * FS:(i + 1) * FS] = True
    if end_drop is not None:
        bad[pl[end_drop][0]:] = True
        pl = pl[:end_drop]
    s_last, e_last = pl[-1]
    if len(rpm[s_last:]) > 20 * FS:
        bad[s_last + 20 * FS:] = True
    lm = np.median(rpm[s_last:min(e_last, s_last + 10 * FS)])
    low = np.where(rpm[s_last:] < 0.9 * lm)[0]
    if len(low):
        bad[s_last + low[0]:] = True
    cycle = np.zeros(n, int)
    for s in cyc_start:
        cycle[s:] += 1
    return bad, pl, cycle


def prepare():
    """clean_<level><rec>.npz: clean 1 s windows inside one plateau with plateau, cycle and plateau-median RPM."""
    import pandas as pd
    os.makedirs(CACHE, exist_ok=True)
    with zipfile.ZipFile(ZIP) as z:
        for nm in sorted(n for n in z.namelist() if n.endswith(".csv")):
            tag = os.path.basename(nm)[:-4]
            with z.open(nm) as f:
                df = pd.read_csv(f, dtype=np.float32)
            vib = df["Vibration_1"].values; rpm = df["Measured_RPM"].values
            bad, pl, cycle = clean(df)
            valid = (rpm > 100) & (rpm < 3000)
            X, meta = [], []
            for pi, (s, e) in enumerate(pl):
                rp = float(np.median(rpm[s:e][valid[s:e]])) if valid[s:e].any() else np.nan
                for st in range(s, e - FS + 1, FS):
                    if not bad[st:st + FS].any():
                        X.append(vib[st:st + FS]); meta.append((pi, int(cycle[st]), rp))
            M = np.array(meta)
            np.savez(os.path.join(CACHE, f"clean_{tag}.npz"), X=np.stack(X).astype(np.float32), unit=M[:, 0].astype(int),
                     cycle=M[:, 1].astype(int), rpm_plateau=M[:, 2])


def select(rec, band):
    """Windows of recording D or E in a speed band, all unbalance levels. Units are plateau x cycle."""
    lo, hi = BANDS[band]
    out = {k: [] for k in ("X", "level", "unit_id", "cycle", "rpm_plateau", "plateau")}
    for lv in range(5):
        d = np.load(os.path.join(CACHE, f"clean_{lv}{rec}.npz"))
        m = (d["rpm_plateau"] >= lo) & (d["rpm_plateau"] < hi)
        out["X"].append(d["X"][m]); out["level"].append(np.full(m.sum(), lv))
        out["unit_id"].append(np.array([f"{lv}{rec}_p{p}_c{c}" for p, c in zip(d["unit"][m], d["cycle"][m])]))
        out["cycle"].append(d["cycle"][m]); out["rpm_plateau"].append(d["rpm_plateau"][m]); out["plateau"].append(d["unit"][m])
    return {k: np.concatenate(v) for k, v in out.items()}


def direction_data(name):
    s_rec, s_band, t_rec, t_band = DIRECTIONS[name]
    return select(s_rec, s_band), select(t_rec, t_band)


HALF_SEED = {"LH": 60165847, "HL": 1620512714}


def halves(unit_ids, name):
    """Random halves of the target units for AdaBN."""
    u = sorted(set(unit_ids))
    perm = np.random.default_rng(HALF_SEED[name]).permutation(len(u))
    return set(u[i] for i in perm[:len(u) // 2]), set(u[i] for i in perm[len(u) // 2:])


# ---------------------------------------------------------------- spectra and simulated unbalance
_HANN = {}


def spectrum(x):
    """|rfft(hann x)| / 4096, bin k = k Hz."""
    if x.device not in _HANN:
        _HANN[x.device] = torch.hann_window(FS, periodic=True, device=x.device)
    return torch.fft.rfft(x * _HANN[x.device], dim=-1).abs() / FS


def sample(sp, f):
    """Linear interpolation of sp (B, 2049) at f (B, G) Hz, zero outside [0, 2048] Hz."""
    x = f.clamp(min=0)
    i0 = x.floor().long().clamp(0, NB - 2)
    w = (x - i0).clamp(0, 1)
    v = torch.gather(sp, 1, i0) * (1 - w) + torch.gather(sp, 1, i0 + 1) * w
    return v * ((f >= 0) & (f <= NB - 1)).float()


def sim_unbalance(x, f, s0, f_ref, gsim):
    k = len(f)
    t = torch.arange(FS, device=x.device) / FS
    kap = 0.5 + 2.5 * torch.rand(k, device=x.device, generator=gsim)
    f1 = f * 1.0 * (1 + 0.01 * torch.randn(k, device=x.device, generator=gsim))
    ph = 2 * math.pi * torch.rand(k, device=x.device, generator=gsim)
    A = kap * s0 * (f / f_ref) ** 2
    return x + A[:, None] * torch.sin(2 * math.pi * f1[:, None] * t[None] + ph[:, None])


def batches(n, bs, gen):
    """Every index once per epoch, a final singleton merged into the previous batch."""
    perm = torch.randperm(n, generator=gen).numpy()
    b = [perm[i:i + bs] for i in range(0, n, bs)]
    if len(b) > 1 and len(b[-1]) == 1:
        b[-2] = np.concatenate([b[-2], b[-1]]); b = b[:-1]
    return b


# ---------------------------------------------------------------- model and training
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = WDCNN(in_channels=1, n_class=1)
        self.head = nn.Linear(100, 1)

    def forward(self, x):
        f = self.w.features(x[:, None])
        return self.head(f), f


class Job:
    """Source windows with labels and target windows of one direction, scaled by the source RMS."""

    def __init__(self, name, data=None):
        src, tgt = data if data is not None else direction_data(name)
        self.src, self.tgt = src, tgt
        self.rms = float(np.sqrt((src["X"].astype(np.float64) ** 2).mean()))
        self.Xs = torch.tensor(src["X"] / self.rms, device=DEV)
        self.Xt = torch.tensor(tgt["X"] / self.rms, device=DEV)
        self.fs_ = torch.tensor(src["rpm_plateau"] / 60.0, dtype=torch.float32, device=DEV)
        self.ft = torch.tensor(tgt["rpm_plateau"] / 60.0, dtype=torch.float32, device=DEV)
        self.f_ref = float(src["rpm_plateau"].mean() / 60.0)
        lv = src["level"]
        self.ys = torch.tensor((lv > 0).astype(np.float32), device=DEV)
        self.s0 = float(np.sqrt((src["X"][lv == 0].astype(np.float64) ** 2).mean()) / self.rms)
        self.healthy = torch.tensor(lv == 0, device=DEV)
        ha, _ = halves(tgt["unit_id"], name)
        self.mA = np.isin(tgt["unit_id"], list(ha))

    def view(self, x, f, o):
        fv = f if o else torch.full_like(f, self.f_ref)
        return sample(spectrum(x), GRID.to(DEV)[None] * fv[:, None])

    def train(self, cell, seed):
        c = parse(cell)
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        gen = torch.Generator(); gen.manual_seed(seed)
        gsim = torch.Generator(device=DEV); gsim.manual_seed(10_000 + seed)
        model = Net().to(DEV)
        n = len(self.ys)
        n0 = float((self.ys == 0).sum()); n1 = float(n - n0)
        p = P_SIM if c["s"] else 0.0
        n0e, n1e = n0 * (1 - p), n1 + n0 * p                                                 # expected counts after S
        wcls = torch.tensor([n / (2 * n0e), n / (2 * n1e)], device=DEV)
        with torch.no_grad():
            model(self.view(self.Xs[:2], self.fs_[:2], c["o"]))                                # materialize the lazy layer
        opt = torch.optim.Adam(model.parameters(), 1e-3)
        for ep in range(EPOCHS):
            model.train()
            for b in batches(n, BS, gen):
                bi = torch.tensor(b, device=DEV)
                x = self.Xs[bi]; f = self.fs_[bi]; y = self.ys[bi].clone()
                if c["s"]:
                    m = self.healthy[bi] & (torch.rand(len(b), device=DEV, generator=gsim) < P_SIM)
                    if m.any():
                        x = x.clone(); x[m] = sim_unbalance(x[m], f[m], self.s0, self.f_ref, gsim)
                        y[m] = 1.0
                out = model(self.view(x, f, c["o"]))[0]
                loss = F.binary_cross_entropy_with_logits(out[:, 0], y, weight=wcls[y.long()])
                check_loss(loss)
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        return model

    def predict(self, model, X, f, o):
        with torch.no_grad():
            return torch.cat([torch.sigmoid(model(self.view(X[i:i + 512], f[i:i + 512], o))[0][:, 0]).cpu()
                              for i in range(0, len(X), 512)]).numpy()

    def run_cell(self, cell, seed):
        o = parse(cell)["o"]
        model = self.train(cell, seed)
        PF = self.predict(model, self.Xt, self.ft, o)
        PA = np.zeros_like(PF)
        for cal in (self.mA, ~self.mA):
            idx = np.where(cal)[0]

            def fwd(m, b, idx=idx):
                j = torch.tensor(idx[b], device=DEV)
                m(self.view(self.Xt[j], self.ft[j], o))
            m2 = adabn_copy(model, fwd, len(idx), seed, sort=True)
            sc = np.where(~cal)[0]; j = torch.tensor(sc, device=DEV)
            PA[sc] = self.predict(m2, self.Xt[j], self.ft[j], o)
        return PF, PA


def run(direction, reps, cells):
    """reps: seeds (0 to 9 in the paper)."""
    job = Job(direction)
    for seed in reps:
        for cell in cells:
            PF, PA = job.run_cell(cell, seed)
            save_predictions(os.path.join(OUT, "predictions", "FH", direction, f"{cell}_s{seed}.npz"), P_F=PF, P_A=PA,
                             unit=job.tgt["unit_id"], y=job.tgt["level"])
            print("FH", direction, cell, f"s{seed}", flush=True)
