import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seen_fit as sf
from seen_links import fit_all, score6
from scorer import PCT, XY

def get_ego(src, clip_ids):
    if src == 'telemetry':
        tel = pd.read_parquet(os.path.join(sf.META, 'train_telemetry.parquet'), columns=['clip_id', 't_s', 'speed_mps', 'heading_deg', 'x_m', 'y_m'])
        tel = tel[tel.clip_id.isin(set(clip_ids))]
        ego = {}
        for cid, g in tel.groupby('clip_id', sort=False):
            t = g.t_s.values[::4]; h = np.unwrap(np.deg2rad(g.heading_deg.values))[::4]
            v = g.speed_mps.values[::4]
            if os.environ.get('XYSPEED'):
                d = np.r_[0.0, np.cumsum(np.hypot(np.diff(g.x_m.values), np.diff(g.y_m.values)))][::4]
                v = np.gradient(d, t)
            ego[cid] = (t, v, np.rad2deg(np.gradient(h, t)))
        return ego
    from ego_io import load_ego
    return load_ego(src)

def ego_refit(obs, ego, T, L, h_res=None, robust=True):
    to, po, wo = obs
    t, v, _ = ego
    t = np.asarray(t, float); v = np.asarray(v, float)
    te = np.r_[min(0.0, t[0] - 1e-3), t, max(T, t[-1] + 1e-3)]; ve = np.r_[v[0], v, v[-1]]
    D = np.r_[0.0, np.cumsum((ve[1:] + ve[:-1]) / 2 * np.diff(te))]
    d = lambda q: np.interp(q, te, D)
    X = np.stack([np.ones(len(to)), d(to)], 1); w = wo.copy()
    for _ in range(4 if robust else 1):
        W = np.sqrt(w)[:, None]
        beta, *_ = np.linalg.lstsq(X * W, po * W[:, 0], rcond=None)
        r = po - X @ beta
        sc = max(1.4826 * np.median(np.abs(r)), 1.0)
        w = wo / (1 + (r / (2.5 * sc)) ** 2)
    a = float(beta[1])
    if not (0.6 < a < 1.6):
        return None
    if h_res:
        fr = sf.loess(to, r, wo, h_res)
        return (lambda q: beta[0] + a * d(np.asarray(q, float)) + fr(np.asarray(q, float))), a
    return (lambda q: beta[0] + a * d(np.asarray(q, float))), a
