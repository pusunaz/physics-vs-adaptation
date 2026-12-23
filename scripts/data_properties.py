"""Data properties (Table 4, Fig. 5), computed from the data without the diagnostic network.

  rho, rho_sim  peak ratio of the real and of the simulated faults at the characteristic orders (source domain)
  J             Fisher observability index of fixed band features at the characteristic orders (source domain)
  G, SH         global and shape shift of the healthy one-third-octave spectrum, 100 to 1000 Hz, with unit bootstrap

Usage: python scripts/data_properties.py PU | FH | LAB [--out results]  ->  <out>/properties_<ds>.json (needs CUDA)
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fdiag.common import DEV, ROOT, sample_spectrum, set_deterministic   # noqa: E402  (first: CUBLAS_WORKSPACE_CONFIG)
import numpy as np                                                        # noqa: E402
import torch                                                              # noqa: E402

EDGES = [100 * 2 ** (k / 3) for k in range(20) if 100 * 2 ** (k / 3) < 1000] + [1000.0]
geo = lambda v: float(np.exp(np.mean(np.log(v))))


# ---------------------------------------------------------------- healthy-spectrum shift G, SH
def band_logpow(W, fs):
    """log10 PSD averaged in one-third-octave bands, per window (rows of W)."""
    N = W.shape[1]
    w = np.hanning(N + 1)[:-1]
    P = np.abs(np.fft.rfft((W - W.mean(1, keepdims=True)) * w, axis=1)) ** 2 / (fs * (w ** 2).sum())
    if N % 2 == 0:
        P[:, 1:-1] *= 2
    else:
        P[:, 1:] *= 2
    f = np.fft.rfftfreq(N, 1 / fs)
    nb = len(EDGES) - 1
    B = np.stack([P[:, (f >= lo) & ((f <= hi) if i == nb - 1 else (f < hi))].mean(1) for i, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:]))], 1)
    return np.log10(B + 1e-20)


def unit_means(L, units):
    return np.array([L[units == u].mean(0) for u in sorted(set(units))])


def gsh(S, T):
    d = T.mean(0) - S.mean(0); G = d.mean()
    return G, float(np.sqrt(((d - G) ** 2).mean()))


def shift(S, T, rng, nb=1000):
    """G and SH between source units S and target units T, 95 % intervals from resampling both independently."""
    G, SH = gsh(S, T)
    bs = np.array([gsh(S[rng.integers(0, len(S), len(S))], T[rng.integers(0, len(T), len(T))]) for _ in range(nb)])
    rng.permutation(len(S))                      # keeps the random stream of the published values
    return dict(G=float(G), G_ci=np.percentile(bs[:, 0], [2.5, 97.5]).tolist(), SH=SH, SH_ci=np.percentile(bs[:, 1], [2.5, 97.5]).tolist())


# ---------------------------------------------------------------- observability J and peak ratio
def band_features(spec, grid, centres, sig):
    """log of the mean amplitude in a Gaussian window at each centre over the median amplitude of the spectrum."""
    lo, hi, init = sig
    th = torch.full((centres.shape[1],), math.log((init - lo) / (hi - init)), device=spec.device)
    s = (lo + (hi - lo) * torch.sigmoid(th))[None, :, None, None]
    g = grid.to(spec.device)
    w = torch.exp(-0.5 * ((g[None, None, None, :] - centres[..., None]) / s) ** 2)
    amp = (w * spec[:, None, None, :]).sum(-1) / (w.sum(-1) + 1e-8)
    ref = spec.median(-1, keepdim=True).values[:, :, None] + 1e-8
    return torch.log(amp / ref + 1e-8).flatten(1)


def fisher_index(feat, y, healthy):
    h = feat[y == healthy]
    return float(np.mean([(feat[y == k].mean(0) - h.mean(0)) ** 2 / (feat[y == k].var(0) + h.var(0) + 1e-6)
                          for k in np.unique(y) if k != healthy]))


def ratio_at(order, m_num, m_h, t, half=0.1):
    """Peak ratio of two mean order spectra within +-0.1 order of the target order t."""
    near = np.abs(order - t) <= half
    return float(m_num[near].max() / m_h[near].max())


# ---------------------------------------------------------------- datasets
def paderborn():
    from fdiag import paderborn as D
    meta, env, _, codes = D.load_cache()
    inner, outer = meta.inner.values, meta.outer.values
    healthy = (inner + outer) == 0
    res = {}
    rng = np.random.default_rng(404)
    raw = np.load(os.path.join(D.CACHE, "raw2560.npy"), mmap_mode="r")
    for d, (a, b) in D.DIRECTIONS.items():
        out = []
        for c in (a, b):
            idx = np.where(healthy & (codes == c))[0]
            W = np.asarray(raw[idx], np.float64).reshape(len(idx) * 4, 2560)
            out.append(unit_means(band_logpow(W, 2560), np.repeat(idx, 4)))
        res[f"shift {d}"] = shift(*out, rng)
    comb = torch.arange(2400) * 0.025
    for d, (src, tgt) in D.DIRECTIONS.items():
        vals = []
        for r in range(5, 25):
            tr, _ = D.select(meta, codes, r, src, tgt)
            F_ = []
            with torch.no_grad():
                for i in range(0, len(tr), 32):
                    b_ = tr[i:i + 32]
                    e = torch.tensor(np.ascontiguousarray(env[b_]), device=DEV)
                    fr = torch.tensor(meta.rotational_speed.values[b_] / 60.0, dtype=torch.float32, device=DEV)
                    base = torch.stack([torch.full_like(fr, D.BPFO), torch.full_like(fr, D.BPFI), torch.ones_like(fr)], 1)
                    cen = base[:, :, None] * torch.arange(1, 6, device=DEV, dtype=base.dtype)[None, None, :]
                    f = 0
                    for k in range(4):
                        cs = sample_spectrum(D.envelope_spectrum(e[:, k * D.CROP:(k + 1) * D.CROP]), 1.0, comb.to(DEV)[None] * fr[:, None])
                        f = f + band_features(cs, comb, cen, (0.02, 0.15, 0.05)) / 4
                    F_.append(f.cpu().numpy())
            F_ = np.concatenate(F_)
            units = meta.bearing_id.values[tr]; us = sorted(set(units))
            Fu = np.array([F_[units == u].mean(0) for u in us])
            st = [tuple(meta[["inner", "outer"]].values[tr][units == u][0]) for u in us]
            states = sorted(set(st))
            vals.append(fisher_index(Fu, np.array([states.index(x) for x in st]), states.index((0, 0))))
        res[f"J {d}"] = float(np.mean(vals))
    grid = D.GRID.to(DEV)
    for c in ("N15_M07_F10", "N09_M07_F10"):
        def load(sel):
            idx = np.where(sel & (codes == c))[0]
            e = torch.tensor(np.ascontiguousarray(env[idx]), device=DEV).reshape(len(idx) * 4, D.CROP)
            fr = torch.tensor(np.repeat(meta.rotational_speed.values[idx] / 60.0, 4), dtype=torch.float32, device=DEV)
            return e, fr
        view = lambda x, fr: sample_spectrum(D.envelope_spectrum(x), 1.0, grid[None] * fr[:, None]).mean(0).cpu().numpy()
        e, fr = load(healthy)
        m_h = view(e, fr)
        real, sim = {}, {}
        for nm, force, t, sel in (("outer", False, D.BPFO, (outer > 0) & (inner == 0)), ("inner", True, D.BPFI, (inner > 0) & (outer == 0))):
            g = torch.Generator(device=DEV); g.manual_seed(777)
            e2, _, _ = D.synth_fault(e, fr, torch.full_like(fr, D.BPFO), torch.full_like(fr, D.BPFI), g, force_inner=force)
            sim[nm] = ratio_at(grid.cpu().numpy(), view(e2, fr), m_h, t)
            real[nm] = ratio_at(grid.cpu().numpy(), view(*load(sel)), m_h, t)
        res[f"peak {c[:3]}"] = dict(rho=geo(list(real.values())), rho_sim=geo(list(sim.values())), real=real, sim=sim)
    return res


def fraunhofer():
    from fdiag import fraunhofer as FH
    res = {}
    rng = np.random.default_rng(404)
    for name in ("LH", "HL"):
        src, tgt = FH.direction_data(name)
        hs, ht = src["level"] == 0, tgt["level"] == 0
        S = unit_means(band_logpow(src["X"][hs].astype(np.float64), 4096), src["unit_id"][hs])
        T = unit_means(band_logpow(tgt["X"][ht].astype(np.float64), 4096), tgt["unit_id"][ht])
        res[f"shift {name}"] = shift(S, T, rng)
    for name in ("LH", "HL"):
        src, _ = FH.direction_data(name)
        X = src["X"].astype(np.float64); f = src["rpm_plateau"] / 60.0
        Sp = np.abs(np.fft.rfft(X * np.hanning(4097)[:-1], axis=1)) / 4096
        grid = np.arange(2400) * 0.025; ax = np.arange(2049.0)
        cs = np.array([np.interp(grid * fi, ax, si, left=0, right=0) for si, fi in zip(Sp, f)])
        cen = torch.arange(1, 6, dtype=torch.float32)[None, None, :].expand(len(cs), 1, 5)
        with torch.no_grad():
            feat = band_features(torch.tensor(cs, dtype=torch.float32), torch.tensor(grid, dtype=torch.float32), cen,
                                 (0.02, 0.15, 0.05)).numpy().astype(np.float64)
        us = sorted(set(src["unit_id"]))
        Fu = np.array([feat[src["unit_id"] == u].mean(0) for u in us]); yu = np.array([src["level"][src["unit_id"] == u][0] for u in us])
        res[f"J {name}"] = fisher_index(Fu, yu, 0)
    for name, speed in (("LH", "L"), ("HL", "H")):
        job = FH.Job(name)
        grid = FH.GRID.to(DEV)
        view = lambda z, f: FH.sample(FH.spectrum(z), grid[None] * f[:, None]).mean(0).cpu().numpy()
        lv = job.src["level"]
        idx = torch.tensor(np.where(lv == 0)[0], device=DEV)
        x, f = job.Xs[idx], job.fs_[idx]
        m_h = view(x, f)
        g = torch.Generator(device=DEV); g.manual_seed(777)
        sim = ratio_at(grid.cpu().numpy(), view(FH.sim_unbalance(x, f, job.s0, job.f_ref, g), f), m_h, 1.0)
        ii = torch.tensor(np.where(lv >= 1)[0], device=DEV)
        real = ratio_at(grid.cpu().numpy(), view(job.Xs[ii], job.fs_[ii]), m_h, 1.0)
        res[f"peak {speed}"] = dict(rho=real, rho_sim=sim)
    return res


def labeler():
    from fdiag import labeler as LB
    S = LB.sessions()
    res = {}
    rng = np.random.default_rng(404)
    BL = [s for s in S if s["label"] == "BL"]
    for d, (a, b) in LB.DIRECTIONS.items():
        for p in (1, 2, 3):
            out = []
            for sp in (a, b):
                L, U = [], []
                for s in BL:
                    v = s["sig"][p]
                    if s["speed"] != sp or v is None:
                        continue
                    n = len(v) // 2560
                    W = v[:n * 2560].T.reshape(3, n, 2560).astype(np.float64)
                    L.append(np.log10(np.mean([10 ** band_logpow(W[ax], 2560) for ax in range(3)], 0))); U += [s["sid"]] * n
                out.append(unit_means(np.concatenate(L), np.array(U)))
            res[f"shift {d} S{p}"] = shift(*out, rng)
    pool = LB.Pool(S)
    comb = torch.arange(3000) * 0.1
    kin = torch.tensor([LB.KIN[k] for k in ("sgp1", "lgp1", "mesh", "belt3_tp", "bpfo", "bpfi")], device=DEV)
    cen1 = kin[:, None] * torch.arange(1, 4, device=DEV)[None, :]
    for d, (src, _) in LB.DIRECTIONS.items():
        for p in (1, 2, 3):
            tr = [i for i, s in enumerate(S) if s["speed"] == src and s["sig"][p] is not None]
            classes = sorted({S[i]["label"] for i in tr})
            Wtr = pool.windows(tr, LB.HOP_TR, (p,))
            with torch.no_grad():
                ss = torch.zeros(3, device=DEV); n_ = 0.0
                for i in range(0, len(Wtr), 256):
                    ctx, rel = pool.context(Wtr[i:i + 256])
                    x = LB.crop(ctx, rel)[:, p - 1]
                    ss += (x ** 2).mean(-1).sum(0); n_ += len(x)
                scale = (ss / n_).sqrt() + 1e-8
                W = pool.windows(tr, LB.WIN, (p,)); feats = []
                for i in range(0, len(W), 128):
                    ctx, _ = pool.context(W[i:i + 128])
                    om = pool.omega[torch.tensor(W[i:i + 128, 0], device=DEV)]
                    c = ctx[:, p - 1] / scale[None, :, None]
                    spc = LB.envelope_spectrum(c.flatten(0, 1)).view(len(c), 3, -1).mean(1)
                    cs = sample_spectrum(spc, 0.25, comb.to(DEV)[None] * om[:, None])
                    feats.append(band_features(cs, comb, cen1[None].expand(len(c), -1, -1), (0.1, 0.5, 0.3)).cpu().numpy())
            Fw = np.concatenate(feats); sess = sorted(set(W[:, 0]))
            Fu = np.array([Fw[W[:, 0] == s].mean(0) for s in sess]); yu = np.array([classes.index(S[s]["label"]) for s in sess])
            res[f"J {d} S{p}"] = fisher_index(Fu, yu, classes.index("BL"))
    targets = {("BD1", "bpfo"): 7.81, ("BD1", "bpfi"): 13.59, ("TA1", None): 3.057, ("TL3", None): 27.4}
    for sp in LB.SPEEDS:
        real, sim = {}, {}

        def view(z):
            om = torch.full((len(z),), LB.OMEGA[sp], device=DEV)
            spc = LB.envelope_spectrum(z.flatten(0, 1))
            g = (LB.GRID.to(DEV)[None] * om[:, None]).repeat_interleave(3, 0)
            return sample_spectrum(spc, 0.25, g).view(len(z), 3, -1).mean(1).mean(0).cpu().numpy()
        for (cls, force), t in targets.items():
            ps = LB.SIM_POSITION[cls]
            key = f"{cls}{'-' + force if force else ''}"
            hl = [i for i, s in enumerate(S) if s["label"] == "BL" and s["speed"] == sp and s["sig"][ps] is not None]
            ctx, _ = pool.context(pool.windows(hl, LB.WIN, (ps,))); c = ctx[:, ps - 1]
            om = torch.full((len(c),), LB.OMEGA[sp], device=DEV)
            g = torch.Generator(device=DEV); g.manual_seed(777)
            with torch.no_grad():
                m_h = view(c)
                sim[key] = ratio_at(LB.GRID.numpy(), view(LB.simulate(c, cls, om, g, force_bd=force)), m_h, t)
                fl = [i for i, s in enumerate(S) if s["label"] == cls and s["speed"] == sp and s["sig"][ps] is not None]
                cf, _ = pool.context(pool.windows(fl, LB.WIN, (ps,)))
                real[key] = ratio_at(LB.GRID.numpy(), view(cf[:, ps - 1]), m_h, t)
        res[f"peak {sp[:-4]}"] = dict(rho=geo(list(real.values())), rho_sim=geo(list(sim.values())), real=real, sim=sim)
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=("PU", "FH", "LAB"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()
    set_deterministic()
    r = {"PU": paderborn, "FH": fraunhofer, "LAB": labeler}[a.dataset]()
    os.makedirs(a.out, exist_ok=True)
    json.dump(r, open(os.path.join(a.out, f"properties_{a.dataset}.json"), "w"), indent=1)
    print(json.dumps(r, indent=1))
