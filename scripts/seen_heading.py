import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seen_fit as sf
from ego_io import load_ego
from scorer import PCT

def track_heading(tk, step=1.0):
    L = tk['L']; s = np.arange(0, L + step, step)
    x = np.interp(s / L, tk['frac'], tk['px']); y = np.interp(s / L, tk['frac'], tk['py'])
    h = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
    k = 7
    h = np.convolve(np.pad(h, k, mode='edge'), np.ones(2 * k + 1) / (2 * k + 1), mode='valid')
    return s, np.rad2deg(h)

def clip_shift(t, yaw, pfun, s, h, L, grid=np.arange(-60, 60.5, 1.0), gain=False):
    he = np.r_[0.0, np.cumsum((yaw[1:] + yaw[:-1]) / 2 * np.diff(t))]
    p = pfun(t)
    best = None; costs = []
    for d in grid:
        hm = np.interp(np.clip(p + d, 0, L), s, h)
        a = hm - hm.mean(); b = he - he.mean()
        g = 1.0
        if gain:
            g = float(np.clip((a * b).sum() / max((a * a).sum(), 1e-6), 0.7, 1.3))
        r = b - g * a
        c = float(np.sqrt((r * r).mean()))
        costs.append(c)
        if best is None or c < best[1]:
            best = (d, c, g)
    costs = np.array(costs)
    j = int(costs.argmin())
    lo, hi = max(0, j - 10), min(len(grid) - 1, j + 10)
    sharp = float((costs[lo] + costs[hi]) / 2 - costs[j])
    turn = float(np.ptp(he))
    return best[0], sharp, best[1], best[2], turn


def track_heading_tel(tracks, step=1.0, cache=None):
    cache = cache or os.path.join(sf.META, 'heading_profile.npz')
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return {k: (z[k + '|s'], z[k + '|h']) for k in z['names']}
    tel = pd.read_parquet(os.path.join(sf.META, 'train_telemetry.parquet'), columns=['clip_id', 't_s', 'speed_mps', 'heading_deg', 'track_fraction'])
    trk = pd.read_csv(os.path.join(sf.META, 'train.csv')).set_index('clip_id').track.map(sf.nfc)
    out = {}
    first = tel.groupby('clip_id', sort=False).cumcount().values == 0
    h = np.deg2rad(tel.heading_deg.values)
    dh = np.diff(h, prepend=h[0]); dh = (dh + np.pi) % (2 * np.pi) - np.pi; dh[first] = 0
    ds = np.diff(tel.track_fraction.values, prepend=tel.track_fraction.values[0]); ds[first] = 0
    tel['dh'] = np.rad2deg(dh); tel['track'] = trk.reindex(tel.clip_id.values).values
    for name, g in tel.groupby('track'):
        L = tracks[name]['L']; nb = int(np.ceil(L / step))
        b = np.minimum((g.track_fraction.values * L / step).astype(int), nb - 1)
        dsm = np.diff(g.track_fraction.values, prepend=g.track_fraction.values[0]) * L
        ok = (dsm > 0.05) & (dsm < 5)
        k = pd.Series((g.dh.values / np.where(ok, dsm, np.nan))).groupby(b).median().reindex(np.arange(nb))
        k = k.interpolate(limit_direction='both').rolling(5, center=True, min_periods=1).mean().values
        s = np.arange(nb + 1) * step
        out[name] = (s, np.r_[0.0, np.cumsum(k * step)])
    d = {'names': np.array(list(out))}
    for kk, (s, hh) in out.items():
        d[kk + '|s'] = s; d[kk + '|h'] = hh
    np.savez(cache, **d)
    return out


def clip_shift2(t, yaw, pfun, s, h, L, grid=np.arange(-60, 60.5, 1.0), eps=np.arange(-0.05, 0.0501, 0.01), pen=0.0):
    he = np.r_[0.0, np.cumsum((yaw[1:] + yaw[:-1]) / 2 * np.diff(t))]; b = he - he.mean()
    p = pfun(t); pm = p[len(p) // 2]
    best = (0.0, 0.0, 1e9); c0 = None
    for e in eps:
        pe = pm + (1 + e) * (p - pm)
        for d in grid:
            hm = np.interp(np.clip(pe + d, 0, L), s, h)
            r = b - (hm - hm.mean())
            c = float(np.sqrt((r * r).mean())) + pen * abs(e)
            if c < best[2]:
                best = (d, e, c)
    return best
