import argparse, os, sys, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import unseen, seen_fit as sf
from scipy.optimize import minimize

DS = 3.0
P0 = np.array([22.0, 0.0085, 11.0, 1250.0, 0.0011, 16.0, 0.0090, 92.0])
try:
    from numba import njit
except Exception:
    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]


def curvature(mp, win=18.0):
    sg = np.arange(0, mp.L, DS); h = np.deg2rad(mp.head(np.r_[sg, mp.L + sg[:8]]))
    k = np.gradient(h, DS)[:len(sg)]; w = max(1, int(round(win / DS)))
    kp = np.r_[k[-w:], k, k[:w]]
    return sg, np.convolve(kp, np.ones(w) / w, mode='same')[w:-w]


@njit(cache=True)
def _sim(k, a0, a1, ax0, pw, cd, b0, b1, vtop, ds):
    n = len(k); vl = np.empty(n)
    for i in range(n):
        kk = abs(k[i])
        vl[i] = vtop if kk <= a1 + 1e-5 else min(vtop, np.sqrt(a0 / (kk - a1)))
    v = vl.copy()
    for lap in range(2):
        for i in range(n):
            j = (i + 1) % n; vi = v[i]; aym = a0 + a1 * vi * vi; r = vi * vi * abs(k[i]) / aym
            f = np.sqrt(max(0.0, 1.0 - min(r, 1.0) ** 2))
            ax = min(ax0, pw / max(vi, 10.0)) * f - cd * vi * vi
            vj = np.sqrt(max(vi * vi + 2.0 * ax * ds, 1.0))
            if vj < v[j]:
                v[j] = vj
    for lap in range(2):
        for i in range(n - 1, -1, -1):
            j = (i - 1) % n; vi = v[i]; aym = a0 + a1 * vi * vi; r = vi * vi * abs(k[i]) / aym
            f = np.sqrt(max(0.0, 1.0 - min(r, 1.0) ** 2))
            ab = (b0 + b1 * vi * vi) * f + cd * vi * vi
            vj = np.sqrt(vi * vi + 2.0 * ab * ds)
            if vj < v[j]:
                v[j] = vj
    return v


def sim(k, p):
    return _sim(np.asarray(k, float), *[float(x) for x in p], DS)


def targets(maps):
    tracks = sf.load_tracks(); prof = sf.speed_profiles(tracks)
    truth = pd.read_parquet(os.path.join(ROOT, 'data/meta/train_truth.parquet')); truth['track'] = truth.track.map(sf.nfc)
    out = {}
    for name, (p, tau, v) in prof.items():
        mp = maps[name]; sg, k = curvature(mp)
        vt = np.interp(sg, p[:-1] + 1.0, v)
        g = truth[truth.track == name]; cov = np.zeros(len(sg))
        for a, b in zip(g.fraction_start.values * mp.L, g.fraction_end.values * mp.L):
            cov[int(a / DS):int(b / DS) + 1] += 1
        out[name] = (k, vt, cov >= 4)
    return out


def loss(p, tg, names, detail=False):
    if p[0] <= 5 or p[1] < 0 or p[2] <= 2 or p[3] <= 100 or p[4] < 0 or p[5] <= 3 or p[6] < 0 or p[7] < 60:
        return 9.0
    e = []
    for n in names:
        k, vt, m = tg[n]; v = sim(k, p); d = np.log(v[m] / vt[m]); e.append((np.sqrt((d ** 2).mean()), d.mean(), np.sqrt(((d - d.mean()) ** 2).mean())))
    e = np.array(e)
    return e if detail else float(e[:, 0].mean())


def fit(tg, names, p0=P0):
    best = minimize(loss, p0, args=(tg, names), method='Nelder-Mead', options=dict(maxiter=2500, xatol=1e-3, fatol=1e-5, adaptive=True))
    return best.x, best.fun


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--holdout', default=''); ap.add_argument('--out', default=os.path.join(ROOT, 'data/meta/sim_profile.npz'))
    a = ap.parse_args(); maps = unseen.load_maps(); tg = targets(maps)
    ho = [n for n in tg if any(h and h in n for h in a.holdout.split(','))]; tr = [n for n in tg if n not in ho]
    print('start loss', round(loss(P0, tg, tr), 4), flush=True)
    p, f = fit(tg, tr); print('params', np.round(p, 5).tolist(), 'train rms log error', round(f, 4))
    for nm, grp in (('train', tr), ('held-out', ho)):
        if grp:
            e = loss(p, tg, grp, detail=True)
            print(f'{nm}: rms {e[:, 0].mean():.4f}, per-track bias sd {e[:, 1].std():.4f} (mean {e[:, 1].mean():+.4f}), shape rms {e[:, 2].mean():.4f}')
            if nm == 'held-out':
                for n, r in zip(grp, e): print('   ', n, np.round(r, 4).tolist())
    d = {'names': np.array(sorted(maps)), 'params': p}
    for n in sorted(maps):
        sg, k = curvature(maps[n]); v = sim(k, p); edges = np.r_[sg, sg[-1] + DS]
        d[n + '|p'] = edges; d[n + '|v'] = v; d[n + '|tau'] = np.r_[0, np.cumsum(DS / v)]
    np.savez(a.out, **d); print('wrote', a.out)
