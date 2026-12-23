"""Carton labeling machine (NERI BL 400), three wireless 3-axis sensors at 2560 Hz, 75 and 120 pcs/min.

Classes BL (healthy), BD1 (bearing damage), TA1 (tension arm), TL3 (belt tension). The sensor positions are not
time-synchronized, so they are never aligned sample by sample. A session is one recording run of up to three
positions. Inputs per position: the raw 1 s crop and the log envelope spectrum (500 to 1000 Hz band) on a grid of
2048 orders of the belt-1 pulley rotation frequency OmegaRef.
O: grid at the session's speed (o0: at the source speed).
S: simulated BD1, TA1 or TL3 faults added to healthy source windows at the nearest position with p = 0.25.
"""
import datetime
import math
import os
import random
import re
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from .common import DATA, DEV, OUT, adabn_copy, check_loss, parse, sample_spectrum, save_predictions
from .labeler_model import LabNet

DS = os.environ.get("FDIAG_LAB", os.path.join(DATA, "labeler"))
FS = 2560
WIN, HOP_TR, CTX = 2560, 256, 4 * 2560          # 1 s windows, training hop, 10 240-sample spectrum context
SPEEDS = ("75 PPM", "120 PPM")
OMEGA = {"75 PPM": 0.44625, "120 PPM": 0.71875}  # measured OmegaRef (Hz)
FOLDERS = {"B1": "BL", "B1_BD1": "BD1", "B1_TA1": "TA1", "B1_TL3": "TL3"}
DIRECTIONS = {"B1_75to120": ("75 PPM", "120 PPM"), "B1_120to75": ("120 PPM", "75 PPM")}
GRID = torch.arange(2048) * (200.0 / 2048)      # [0, 200) OmegaRef orders
KIN = {"sgp1": 3.057, "lgp1": 1.529, "mesh": 61.1, "belt3_tp": 27.4, "bpfo": 7.81, "bpfi": 13.59}
BELT3_REV = 0.356
SIM_POSITION = {"BD1": 1, "TA1": 1, "TL3": 3}    # simulated class -> nearest sensor position
P_SIM, EPOCHS, BS = 0.25, 40, 64


# ---------------------------------------------------------------- session assembly
def _parse(lines):
    vals, date = [], None
    for l in lines:
        if l.startswith("%"):
            m = re.search(r"Date:\s*(.+)", l)
            date = m.group(1).strip() if m else date
        elif l.strip():
            vals.append(float(l))
    return np.asarray(vals, np.float32), date


def _ts(d):
    try:
        return datetime.datetime.strptime(d, "%d-%b-%y %H:%M:%S") if d else None
    except ValueError:
        return None


def _assemble(raw, tol=120.0):
    """Positions 2 and 3 are matched to the position-1 recording with the nearest header time within 120 s (greedy,
    one to one); recordings without a time stamp fall back to the file index; unmatched recordings form own sessions."""
    rec = {}
    for (i, p, a), (x, d) in raw.items():
        rec.setdefault(p, {}).setdefault(i, {})[a] = (x, d)
    R = {}
    for p, byi in rec.items():
        for i, axes in byi.items():
            if len(axes) != 3:
                continue
            n = min(len(v[0]) for v in axes.values())
            tss = [t for t in (_ts(v[1]) for v in axes.values()) if t]
            R[(p, i)] = {"sig": np.stack([axes[a][0][:n] for a in "XYZ"], 1), "ts": min(tss) if tss else None}
    sessions, used = {}, set()
    anchors = sorted([k for k in R if k[0] == 1], key=lambda k: k[1])
    for k in anchors:
        sessions[f"s{k[1]}"] = {1: k}; used.add(k)
    for p in (2, 3):
        cands = []
        for k in [k for k in R if k[0] == p]:
            for a_ in anchors:
                t1, tp = R[a_]["ts"], R[k]["ts"]
                if t1 is not None and tp is not None:
                    dt = abs((tp - t1).total_seconds())
                    if dt <= tol:
                        cands.append((dt, a_, k))
                elif a_[1] == k[1]:
                    cands.append((1e9, a_, k))
        for dt, a_, k in sorted(cands, key=lambda c: c[0]):
            sid = f"s{a_[1]}"
            if k not in used and p not in sessions[sid]:
                sessions[sid][p] = k; used.add(k)
    for k in sorted(k for k in R if k not in used):
        if k in used:
            continue
        sid = f"p{k[0]}i{k[1]}"; sessions[sid] = {k[0]: k}; used.add(k)
        if k[0] == 2:
            for k3 in sorted(k3 for k3 in R if k3[0] == 3 and k3 not in used):
                t2, t3 = R[k]["ts"], R[k3]["ts"]
                if t2 is not None and t3 is not None and abs((t3 - t2).total_seconds()) <= tol:
                    sessions[sid][3] = k3; used.add(k3); break
    return [{"sess": sid, "sig": {p: (R[pk[p]]["sig"] if p in pk else None) for p in (1, 2, 3)}} for sid, pk in sessions.items()]


def sessions():
    """All sessions, with label, speed and session id."""
    out = []
    for folder, label in FOLDERS.items():
        for sp in SPEEDS:
            raw = {}
            for p in (1, 2, 3):
                for a in "XYZ":
                    d = os.path.join(DS, "Baseline_1", folder, sp, f"Position {p}", f"{a}-axis")
                    if not os.path.isdir(d):
                        continue
                    for f in sorted(os.listdir(d)):
                        m = re.match(r"(\d+)", f) or re.search(r"_(\d+)\.txt$", f)
                        if m is None:
                            continue
                        with open(os.path.join(d, f), encoding="latin1") as h:
                            raw[(int(m.group(1)), p, a)] = _parse(h)
            for s in _assemble(raw):
                s.update(label=label, speed=sp, sid=f"B1_{label}_{sp[:3].strip()}_{s['sess']}")
                out.append(s)
    return out


# ---------------------------------------------------------------- signal processing and simulated faults
_BP = {}


def bandpass_response(n=CTX, lo=500.0, hi=1000.0, order=4):
    """|H(f)|^2 of a 4th-order Butterworth band-pass on the rfft grid, i.e. zero-phase forward-backward filtering.
    Stored as bp_500_1000_n10240.npy."""
    from scipy import signal
    b, a = signal.butter(order, [lo, hi], btype="bandpass", fs=FS)
    _, h = signal.freqz(b, a, worN=np.fft.rfftfreq(n, 1 / FS), fs=FS)
    return (np.abs(h) ** 2).astype(np.float32)


def _bandpass_sq(n, device):
    assert n == CTX
    if str(device) not in _BP:
        _BP[str(device)] = torch.tensor(np.load(os.path.join(os.path.dirname(__file__), "bp_500_1000_n10240.npy")), device=device)
    return _BP[str(device)]


def envelope_spectrum(x):
    """x (N, L) -> magnitude spectrum of the Hann-tapered, de-meaned Hilbert envelope of the 500 to 1000 Hz band,
    spacing FS / L (0.25 Hz)."""
    n = x.shape[-1]
    X = torch.fft.rfft(x, dim=-1) * _bandpass_sq(n, x.device)
    full = torch.zeros(x.shape[0], n, dtype=X.dtype, device=x.device)
    full[:, :X.shape[1]] = X
    full[:, 1:(n + 1) // 2] *= 2
    if n % 2 == 0:
        full[:, n // 2] = X[:, -1]
    env = torch.fft.ifft(full, dim=-1).abs()
    env = (env - env.mean(-1, keepdim=True)) * torch.hann_window(n, device=x.device)[None]
    return torch.fft.rfft(env, dim=-1).abs() / n


def bandpass(x):
    n = x.shape[-1]
    return torch.fft.irfft(torch.fft.rfft(x, dim=-1) * _bandpass_sq(n, x.device), n=n, dim=-1)


def _pulse_train(L, rate, gen, device, mod=None):
    """Decaying sinusoids at rate (B,) Hz, carrier U(600, 1000) Hz, tau U(1, 5) ms, 1 % jitter."""
    B = rate.shape[0]
    t = torch.arange(L, device=device) / FS
    period = 1.0 / rate
    jit = 1 + 0.01 * torch.randn(B, generator=gen, device=device)
    phase = torch.rand(B, generator=gen, device=device) * period
    tau = 1e-3 + 4e-3 * torch.rand(B, generator=gen, device=device)
    fc = 600 + 400 * torch.rand(B, generator=gen, device=device)
    tt = (t[None] - phase[:, None]) % (period * jit)[:, None]
    p = torch.exp(-tt / tau[:, None]) * torch.sin(2 * math.pi * fc[:, None] * tt)
    return p * mod if mod is not None else p


def simulate(ctx, cls, omega, gen, force_bd=None):
    """Adds a simulated fault to ctx (B, 3 axes, L). BD1 impulses at BPFO or BPFI, TL3 belt-3 tooth-pass impulses
    modulated at the belt-3 revolution, TA1 band-passed signal modulated at SGP1 harmonics. Amplitude 0.5 to 3 times
    the per-axis std. force_bd fixes the BD1 order (data properties only)."""
    B, A, L = ctx.shape
    dev = ctx.device
    std = ctx.std(-1, keepdim=True)
    amp = (0.5 + 2.5 * torch.rand(B, 1, 1, generator=gen, device=dev)) * std
    t = torch.arange(L, device=dev) / FS
    if cls == "BD1":
        order = torch.where(torch.rand(B, generator=gen, device=dev) < 0.5, KIN["bpfo"], KIN["bpfi"]) * 1.0
        if force_bd is not None:
            order = torch.full_like(order, KIN[force_bd])
        return ctx + amp * _pulse_train(L, order * omega, gen, dev)[:, None]
    if cls == "TL3":
        d = 0.1 + 0.2 * torch.rand(B, 1, generator=gen, device=dev)
        mod = 1 + d * torch.cos(2 * math.pi * (BELT3_REV * 1.0 * omega)[:, None] * t[None])
        return ctx + amp * _pulse_train(L, KIN["belt3_tp"] * 1.0 * omega, gen, dev, mod)[:, None]
    if cls == "TA1":
        depth = 0.1 + 0.2 * torch.rand(B, 1, generator=gen, device=dev)
        w = torch.rand(B, 3, generator=gen, device=dev)
        w = w / w.sum(1, keepdim=True)
        ph = 2 * math.pi * torch.rand(B, 3, generator=gen, device=dev)
        fs = KIN["sgp1"] * 1.0 * omega
        m = sum(w[:, h, None] * torch.cos(2 * math.pi * (h + 1) * fs[:, None] * t[None] + ph[:, h, None]) for h in range(3))
        return ctx + (depth * m)[:, None] * bandpass(ctx)
    raise ValueError(cls)


# ---------------------------------------------------------------- windows
class Pool:
    """Sessions on the GPU, R (n, 3 positions, 3 axes, Lmax) de-meaned signals, L (n, 3) lengths (0 = absent)."""

    def __init__(self, S):
        self.s = S
        Lmax = max(v.shape[0] for s in S for v in s["sig"].values() if v is not None)
        R = np.zeros((len(S), 3, 3, Lmax), np.float32); L = np.zeros((len(S), 3), np.int64)
        for i, s in enumerate(S):
            for p in (1, 2, 3):
                v = s["sig"][p]
                if v is not None:
                    R[i, p - 1, :v.shape[1], :len(v)] = (v - v.mean(0)).T; L[i, p - 1] = len(v)
        self.R, self.L = torch.tensor(R, device=DEV), torch.tensor(L, device=DEV)
        self.omega = torch.tensor([OMEGA[s["speed"]] for s in S], dtype=torch.float32, device=DEV)

    def windows(self, idx, hop, positions=(1, 2, 3)):
        """(session, start) pairs, offsets common to the present positions of a session."""
        W = []
        for i in idx:
            pres = [p for p in positions if self.L[i, p - 1] > 0]
            if pres:
                Lm = int(min(self.L[i, p - 1] for p in pres))
                W += [(i, st) for st in range(0, Lm - WIN + 1, hop)]
        return np.array(W, dtype=np.int64)

    def context(self, W):
        """Context (B, 3, 3, CTX) around each window (shifted inward at record ends, zero-padded for short records) and
        the crop offset rel (B, 3) inside it."""
        si = torch.tensor(W[:, 0], device=DEV); st = torch.tensor(W[:, 1], device=DEV)
        Lp = self.L[si]
        cs = (st[:, None] + WIN // 2 - CTX // 2).clamp(min=0)
        cs = torch.minimum(cs, (Lp - CTX).clamp(min=0))
        s0 = torch.where(Lp >= CTX, cs, -((CTX - Lp) // 2))
        idx = s0[..., None] + torch.arange(CTX, device=DEV)
        valid = (idx >= 0) & (idx < Lp[..., None])
        g = self.R[si].gather(3, idx.clamp(0, self.R.shape[-1] - 1)[:, :, None, :].expand(-1, -1, 3, -1))
        rel = (st[:, None] - s0).clamp(0, CTX - WIN)
        return g * valid[:, :, None, :].float(), rel

    def present(self, W):
        return (self.L[torch.tensor(W[:, 0], device=DEV)] > 0).float()


def crop(ctx, rel):
    idx = rel[..., None] + torch.arange(WIN, device=DEV)
    x = ctx.gather(3, idx[:, :, None, :].expand(-1, -1, 3, -1))
    return x - x.mean(-1, keepdim=True)


def halves(sids, direction):
    """Random halves of the target sessions for AdaBN."""
    u = sorted(sids)
    perm = np.random.default_rng(zlib.crc32(direction.encode())).permutation(len(u))
    return set(u[i] for i in perm[:len(u) // 2]), set(u[i] for i in perm[len(u) // 2:])


# ---------------------------------------------------------------- training
class Job:
    def __init__(self, direction, S=None):
        src, tgt = DIRECTIONS[direction]
        S = S if S is not None else sessions()
        has = lambda i: any(S[i]["sig"][p] is not None for p in (1, 2, 3))
        tr = [i for i, s in enumerate(S) if s["speed"] == src and has(i)]
        te = [i for i, s in enumerate(S) if s["speed"] == tgt and has(i)]
        self.classes = sorted({S[i]["label"] for i in tr})
        self.n_cls, self.healthy = len(self.classes), self.classes.index("BL")
        self.label = {i: self.classes.index(s["label"]) for i, s in enumerate(S)}
        self.pool = pool = Pool(S)
        self.src_omega = OMEGA[src]
        self.halves = halves({S[i]["sid"] for i in te}, direction)
        self.Wtr, self.Wte = pool.windows(tr, HOP_TR), pool.windows(te, WIN)
        with torch.no_grad():                    # source RMS per position and axis, source median spectrum
            ss = torch.zeros(3, 3, device=DEV); nn_ = torch.zeros(3, device=DEV)
            for i in range(0, len(self.Wtr), 256):
                ctx, rel = pool.context(self.Wtr[i:i + 256])
                pm = pool.present(self.Wtr[i:i + 256])
                ss += ((crop(ctx, rel) ** 2).mean(-1) * pm[..., None]).sum(0); nn_ += pm.sum(0)
            sc = torch.ones(3, 3, device=DEV)
            for p in range(3):
                if nn_[p] > 0:
                    sc[p] = (ss[p] / nn_[p]).sqrt() + 1e-8
            self.scale = sc
            meds = []
            for i in range(0, len(self.Wtr), 256):
                c_, _ = pool.context(self.Wtr[i:i + 256])
                spc = self.raw_spectra(c_ / sc[None, :, :, None])
                n = len(c_)
                g = GRID.to(DEV)[None, None, None] * self.src_omega
                meds.append((sample_spectrum(spc.flatten(0, 2), 0.25, g.expand(n, 3, 3, -1).flatten(0, 2)).view(n, 3, 3, -1),
                             pool.present(self.Wtr[i:i + 256])))
            Sp = torch.cat([m[0] for m in meds]); P = torch.cat([m[1] for m in meds])
            self.med = torch.stack([Sp[:, :, a][P > 0].median(0).values for a in range(3)]).clamp(min=1e-8)

    @staticmethod
    def raw_spectra(ctx):
        return envelope_spectrum(ctx.flatten(0, 2)).view(ctx.shape[0], 3, 3, -1)

    def inputs(self, ctx, rel, omega, o):
        """Raw crops (B, 3, 3, WIN) and log-normalized envelope spectra (B, 3, 3, 2048)."""
        ctx = ctx / self.scale[None, :, :, None]
        x = crop(ctx, rel)
        spc = self.raw_spectra(ctx)
        B = ctx.shape[0]
        om = omega if o else torch.full_like(omega, self.src_omega)
        g = GRID.to(DEV)[None] * om[:, None]
        sp = sample_spectrum(spc.flatten(0, 2), 0.25, g.repeat_interleave(9, 0)).view(B, 3, 3, -1)
        return x, torch.log1p(sp / self.med[None, None])

    def batch_inputs(self, W, o):
        ctx, rel = self.pool.context(W)
        return self.inputs(ctx, rel, self.pool.omega[torch.tensor(W[:, 0], device=DEV)], o)

    def train(self, cell, seed):
        c = parse(cell)
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        gen = torch.Generator(device=DEV); gen.manual_seed(seed)
        model = LabNet(n_out=self.n_cls).to(DEV)
        Ytr = torch.tensor(np.array([self.label[i] for i in self.Wtr[:, 0]]), device=DEV, dtype=torch.long)
        Ptr = self.pool.present(self.Wtr)
        elig = []                                # classes that S may inject into each healthy training window
        for k in range(len(self.Wtr)):
            cl = [cn for cn, ps in SIM_POSITION.items() if cn in self.classes and Ptr[k, ps - 1] > 0] if c["s"] else []
            elig.append(cl if int(Ytr[k]) == self.healthy else [])
        cnt = np.bincount(Ytr.cpu().numpy(), minlength=self.n_cls).astype(float)
        for cl in elig:                          # expected class counts after S
            if cl:
                cnt[self.healthy] -= P_SIM
                for cn in cl:
                    cnt[self.classes.index(cn)] += P_SIM / len(cl)
        w = torch.tensor(len(Ytr) / (self.n_cls * np.clip(cnt, 1e-3, None)), dtype=torch.float32, device=DEV)
        opt = torch.optim.AdamW(list(model.parameters()), 1e-3, weight_decay=1e-4)
        for ep in range(EPOCHS):
            model.train()
            for bi in torch.randperm(len(self.Wtr), device=DEV, generator=gen).split(BS):
                if len(bi) < 2:
                    continue
                bn = bi.cpu().numpy(); W = self.Wtr[bn]
                ctx, rel = self.pool.context(W)
                om = self.pool.omega[torch.tensor(W[:, 0], device=DEV)]
                y = Ytr[bi].clone(); m = Ptr[bi].clone()
                inj = torch.full((len(bn),), -1, device=DEV, dtype=torch.long)
                if c["s"]:
                    r = torch.rand(len(bn), device=DEV, generator=gen)
                    for k, j in enumerate(bn):
                        if elig[j] and r[k] < P_SIM:
                            cn = elig[j][int(torch.randint(0, len(elig[j]), (1,), device=DEV, generator=gen))]
                            ps = SIM_POSITION[cn] - 1
                            ctx[k, ps] = simulate(ctx[k:k + 1, ps] / self.scale[ps, :, None], cn, om[k:k + 1], gen)[0] * self.scale[ps, :, None]
                            y[k] = self.classes.index(cn); inj[k] = ps
                x, sp = self.inputs(ctx, rel, om, c["o"])
                drop = (torch.rand(m.shape, device=DEV, generator=gen) < 0.2) & (m > 0)   # position dropout
                rows = torch.where(inj >= 0)[0]
                drop[rows, inj[rows]] = False                                         # never the injected position
                keep = (m * ~drop).sum(1) > 0
                m[keep] = m[keep] * (~drop[keep]).float()
                o = model(x, m, sp)
                loss = F.nll_loss(o["out"], y, weight=w)
                perl = torch.stack([F.nll_loss(o["per"][:, i], y, weight=w, reduction="none") for i in range(3)], 1)
                am = m.clone()
                if len(rows):                                                         # per-position loss only at the injected position
                    am[rows] = 0
                    am[rows, inj[rows]] = 1
                loss = loss + 0.5 * (perl * am).sum() / am.sum().clamp(min=1)
                check_loss(loss)
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        return model

    def score(self, model, W, o):
        P = []
        with torch.no_grad():
            for i in range(0, len(W), 128):
                x, sp = self.batch_inputs(W[i:i + 128], o)
                P.append(model(x, self.pool.present(W[i:i + 128]), sp)["out"].exp().cpu())
        return torch.cat(P).numpy()

    def run_cell(self, cell, seed):
        o = parse(cell)["o"]
        model = self.train(cell, seed)
        sid = np.array([self.pool.s[i]["sid"] for i in self.Wte[:, 0]])
        PF = self.score(model, self.Wte, o)
        PA = np.zeros_like(PF)
        for cal_set, sc_set in (self.halves, self.halves[::-1]):
            cal, sc = np.isin(sid, list(cal_set)), np.isin(sid, list(sc_set))
            Wc = self.Wte[cal]
            m2 = adabn_copy(model, lambda m, b, Wc=Wc: m(*self._fwd(Wc[b], o)), len(Wc), seed, sort=True)
            PA[sc] = self.score(m2, self.Wte[sc], o)
        return PF, PA, sid

    def _fwd(self, W, o):
        x, sp = self.batch_inputs(W, o)
        return x, self.pool.present(W), sp


def run(direction, reps, cells):
    """reps: seeds (0 to 9 in the paper)."""
    job = Job(direction)
    y = np.array([job.label[i] for i in job.Wte[:, 0]])
    for seed in reps:
        for cell in cells:
            PF, PA, sid = job.run_cell(cell, seed)
            save_predictions(os.path.join(OUT, "predictions", "LAB", direction, f"{cell}_s{seed}.npz"), P_F=PF, P_A=PA,
                             unit=sid, y=y, classes=np.array(job.classes))
            print("LAB", direction, cell, f"s{seed}", flush=True)
