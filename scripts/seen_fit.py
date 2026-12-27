import os, sys, unicodedata
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scorer import PCT, XY, clip_scores, leaderboard

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
META = os.path.join(ROOT, 'data', 'meta')
P = dict(ts=0.03, tol=(0.5, 0.3, 0.2), topv=5, pace=(0.25, 1.45), slack=0.12, skip=0.3, maxskip=6, h0=3.0, h=5.0)


def nfc(s):
    return unicodedata.normalize('NFC', s)


def load_tracks(use_driven=True):
    tr = {}
    for f in os.listdir(os.path.join(META, 'tracks')):
        t = pd.read_csv(os.path.join(META, 'tracks', f))
        name = nfc(str(t.track.iloc[0]))
        L = float(np.hypot(np.diff(t.x_m), np.diff(t.y_m)).sum())
        tr[name] = dict(frac=t.fraction.values, x=t.x_m.values, y=t.y_m.values, L=L, px=t.x_m.values, py=t.y_m.values)
    f = os.path.join(META, 'driven_line.npz')
    if use_driven and os.path.exists(f):
        z = np.load(f)
        for k in z['names']:
            tr[str(k)]['px'] = z[k + '|x']; tr[str(k)]['py'] = z[k + '|y']
    return tr


def speed_profiles(tracks, step=2.0):
    f = os.path.join(META, 'speed_profile.npz')
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True)
        return {k: (z[k + '|p'], z[k + '|tau'], z[k + '|v']) for k in z['names']}
    tel = pd.read_parquet(os.path.join(META, 'train_telemetry.parquet'), columns=['clip_id', 'speed_mps', 'track_fraction'])
    trk = pd.read_csv(os.path.join(META, 'train.csv')).set_index('clip_id').track.map(nfc)
    tel['track'] = trk.reindex(tel.clip_id.values).values
    out = {}
    for name, g in tel.groupby('track'):
        L = tracks[name]['L']
        nb = int(np.ceil(L / step))
        b = np.minimum((g.track_fraction.values * L / step).astype(int), nb - 1)
        v = pd.Series(g.speed_mps.values).groupby(b).median().reindex(np.arange(nb))
        v = v.interpolate(limit_direction='both').rolling(5, center=True, min_periods=1).mean().clip(lower=8).values
        p = np.arange(nb + 1) * step
        tau = np.r_[0, np.cumsum(step / v)]
        out[name] = (p, tau, v)
    d = {'names': np.array(list(out))}
    for k, (p, tau, v) in out.items():
        d[k + '|p'] = p; d[k + '|tau'] = tau; d[k + '|v'] = v
    np.savez(f, **d)
    return out


def loess(t, u, w, h, minpts=6):
    t = np.asarray(t, float); u = np.asarray(u, float); w = np.asarray(w, float)

    def f(q):
        q = np.atleast_1d(np.asarray(q, float))
        d = np.abs(q[:, None] - t[None, :])
        k = min(minpts, len(t)) - 1
        hq = np.maximum(h, np.partition(d, k, axis=1)[:, k] * 1.001)[:, None]
        kw = np.clip(1 - (d / hq) ** 3, 0, 1) ** 3 * w[None, :]
        sw = kw.sum(1); mt = (kw * t).sum(1) / sw; mu = (kw * u).sum(1) / sw
        dt = t[None, :] - mt[:, None]
        var = (kw * dt * dt).sum(1)
        slope = np.where(var > 1e-9, (kw * dt * (u[None, :] - mu[:, None])).sum(1) / np.maximum(var, 1e-9), 0.0)
        return mu + slope * (q - mt)
    return f


def dp_path(t, u, w, ok, P):
    n, K = u.shape
    lo, hi = P['pace']; slack = P['slack']
    score = np.where(ok, w, -np.inf)
    back = np.full((n, K, 2), -1, int)
    best = score.copy()
    for i in range(1, n):
        for j in range(max(0, i - P['maxskip'] - 1), i):
            dt = t[i] - t[j]
            du = u[i][None, :] - u[j][:, None]
            valid = (du >= lo * dt - slack) & (du <= hi * dt + slack) & ok[j][:, None] & ok[i][None, :]
            cand = np.where(valid, best[j][:, None], -np.inf) - P['skip'] * (i - j - 1)
            kj = cand.argmax(0); val = cand[kj, np.arange(K)] + score[i]
            upd = val > best[i]
            best[i] = np.where(upd, val, best[i])
            back[i, upd, 0] = j; back[i, upd, 1] = kj[upd]
    i, k = np.unravel_index(np.argmax(best), best.shape)
    chain = []
    while i >= 0:
        chain.append((i, k)); i, k = back[i, k]
    chain = chain[::-1]
    return np.array([c[0] for c in chain]), np.array([c[1] for c in chain])


def fit_clip(t, pos, w, prof, T, P=P):
    p_grid, tau, _ = prof
    ok = np.isfinite(pos) & (w > 0)
    u = np.interp(np.nan_to_num(pos), p_grid, tau)
    if ok.sum() < 3:
        return None, dict(n_in=0, resid=np.nan, pace=np.nan)
    fi, fk = dp_path(t, u, w, ok, P)
    if len(fi) < 3:
        return None, dict(n_in=len(fi), resid=np.nan, pace=np.nan)
    f = loess(t[fi], u[fi, fk], w[fi, fk], P['h0'])
    est = wt = None
    for tol in P['tol']:
        r = u - f(t)[:, None]
        a = np.where(ok & (np.abs(r) < tol), w * np.exp(-0.5 * (r / (0.5 * tol)) ** 2), 0.0)
        wt = a.sum(1)
        m = wt > 0
        if m.sum() < 3:
            break
        est = (a * u).sum(1) / np.maximum(wt, 1e-12)
        f = loess(t[m], est[m], wt[m] / wt[m].max(), P['h'])
    m = wt > 0
    resid = float(np.sqrt(np.average((est[m] - f(t[m])) ** 2, weights=wt[m]))) if m.sum() > 2 else np.nan
    pace = float((f(t[-1]) - f(t[0]))[0] / max(t[-1] - t[0], 1e-3))
    slow = P.get('slow_pace') and pace < P['slow_pace'] and m.sum() >= 6
    if slow:
        f = loess(t[m], est[m], wt[m] / wt[m].max(), P['h_slow'])

    def pfun(q):
        uq = np.maximum.accumulate(f(np.asarray(q, float)))
        return np.interp(uq, tau, p_grid)
    pfun.path = pfun
    pfun.obs = (t[m], np.interp(est[m], tau, p_grid), wt[m] / wt[m].max())
    if P.get('h_path') and m.sum() >= 3:
        f2 = loess(t[m], est[m], wt[m] / wt[m].max(), P.get('h_path_slow', P['h_path']) if slow else P['h_path'])

        def ppath(q):
            return np.interp(np.maximum.accumulate(f2(np.asarray(q, float))), tau, p_grid)
        pfun.path = ppath
    return pfun, dict(n_in=int(m.sum()), resid=resid, pace=pace)


def predict(z, clip_ids, durations, tracks, prof, P=P, only=None):
    tr_track = np.array([nfc(s) for s in z['tr_track']])
    names = np.array(sorted(set(tr_track)))
    tidx = {n: i for i, n in enumerate(names)}
    cl_track = np.array([tidx[s] for s in tr_track])
    top = z['top_id']; sim = z['top_sim'].astype(np.float32); frac = z['top_frac']
    valid = top >= 0
    cand_track = np.where(valid, cl_track[z['tf_clip'][np.maximum(top, 0)]], -1)
    qc = z['q_clip']; qt = z['q_t']
    order = np.argsort(qc, kind='stable')
    bounds = np.searchsorted(qc[order], np.arange(len(clip_ids) + 1))
    rows = []
    for ci in range(len(clip_ids)):
        idx = order[bounds[ci]:bounds[ci + 1]]
        if len(idx) == 0 or (only is not None and ci not in only):
            continue
        s = sim[idx]; ct = cand_track[idx]; t = qt[idx].astype(float)
        w = np.where(ct >= 0, np.exp((s - s[:, :1]) / P['ts']), 0.0)
        vote = np.bincount(ct[:, :P['topv']][ct[:, :P['topv']] >= 0], weights=(w * np.maximum(s, 0))[:, :P['topv']][ct[:, :P['topv']] >= 0],
                           minlength=len(names))
        k = int(vote.argmax()); name = names[k]
        margin = float(vote[k] / max(vote.sum(), 1e-9))
        L = tracks[name]['L']
        pos = np.where(ct == k, frac[idx] * L, np.nan)
        T = float(durations[ci])
        pf, d = fit_clip(t, pos, np.where(ct == k, w, 0.0), prof[name], T, P)
        r = dict(clip_id=clip_ids[ci], track=name, margin=margin, seen_score=float(np.median(s[:, 0])), n_frames=len(idx), **d)
        r['inlier_frac'] = r['n_in'] / max(len(idx), 1)
        r['route_hint'] = 'seen' if (r['inlier_frac'] >= 0.8 and margin >= 0.9 and 0.3 <= (d.get('pace') or 0) <= 1.5) else 'unseen?'
        if pf is None:
            p0, p1, p6 = 0.0, 0.05 * L, np.linspace(0.0125, 0.0375, 6) * L
        else:
            pp = pf(np.r_[0.0, T]); p0, p1 = pp[0], pp[1]; p6 = pf.path(PCT * T)
        p0 = float(np.clip(p0, 0, L)); p1 = float(np.clip(max(p1, p0 + 1.0), 0, L))
        r['fraction_start'] = p0 / L; r['fraction_end'] = p1 / L
        tk = tracks[name]
        x = np.interp(p6 / L, tk['frac'], tk['px']); y = np.interp(p6 / L, tk['frac'], tk['py'])
        for i in range(6):
            r[f'x{i + 1}'] = float(x[i]); r[f'y{i + 1}'] = float(y[i]); r[f'pf{i + 1}'] = float(p6[i] / L)
        rows.append(r)
    return pd.DataFrame(rows)


def val_durations(clip_ids, nframes5):
    f = os.path.join(META, 'validation_durations.csv')
    est = (np.asarray(nframes5, float) - 1) / 5 + 0.18
    if os.path.exists(f):
        d = pd.read_csv(f).set_index('clip_id').duration_s.reindex(clip_ids).values
        print(f'exact durations for {np.isfinite(d).sum()} of {len(d)} clips (rest estimated from 5 fps frame count)')
        return np.where(np.isfinite(d), d, est)
    print('WARNING: no validation_durations.csv, durations estimated from the 5 fps frame count (+-0.1 s)')
    return est


def run_cv(path, P=P, verbose=True):
    z = dict(np.load(path, allow_pickle=False))
    tracks = load_tracks(); prof = speed_profiles(tracks)
    truth = pd.read_parquet(os.path.join(META, 'train_truth.parquet'))
    truth['track'] = truth.track.map(nfc)
    ids = z['tr_clip_ids']
    dur = truth.set_index('clip_id').duration_s.reindex(ids).values
    q = set(np.unique(z['q_clip']).tolist())
    pred = predict(z, ids, dur, tracks, prof, P, only=q)
    tr = truth[truth.clip_id.isin(pred.clip_id)]
    cs = clip_scores(pred[['clip_id', 'track', 'fraction_start', 'fraction_end'] + XY], tr, {k: v['L'] for k, v in tracks.items()})
    V = leaderboard(cs)
    if verbose:
        g = cs.groupby('track').agg(n=('S', 'size'), S=('S', 'mean'), ok=('ok', 'mean'), e_start_med=('e_start', 'median'),
                                    e_start_mean=('e_start', 'mean'), e_span_med=('e_span', 'median'),
                                    e_span_mean=('e_span', 'mean'), s_path=('s_path', 'mean'))
        print(g.round(3).to_string())
        o = cs[cs.ok]
        for c in ('e_start', 'e_span'):
            print(c, 'quantiles 50/75/90/95/99 (m):', np.round(np.quantile(o[c], [.5, .75, .9, .95, .99]), 1),
                  'mean', round(o[c].mean(), 2))
        print(f'circuit accuracy {cs.ok.mean():.4f}   s_start {cs.s_start.mean():.4f}  s_span {cs.s_span.mean():.4f}  '
              f's_path {cs.s_path.mean():.4f}')
        print(f'V (track-weighted mean clip score, {len(cs)} clips, {cs.track.nunique()} tracks) = {V:.4f}')
    return V, cs, pred


def run_pred(path):
    z = dict(np.load(path, allow_pickle=False))
    tracks = load_tracks(); prof = speed_profiles(tracks)
    ids = z['val_clip_ids']
    dur = val_durations(ids, z['val_nframes'])
    pred = predict(z, ids, dur, tracks, prof)
    pred['seen_score'] = pd.Series(z['seen_score'], index=ids).reindex(pred.clip_id).values
    pred['seen_thr'] = float(z['seen_thr'])
    pred['duration_s'] = pd.Series(dur, index=ids).reindex(pred.clip_id).values
    os.makedirs(os.path.join(ROOT, 'data', 'pred'), exist_ok=True)
    out = os.path.join(ROOT, 'data', 'pred', 'seen_pred.parquet')
    pred.to_parquet(out)
    print(f'wrote {out}: {len(pred)} clips; seen_score threshold {float(z["seen_thr"]):.3f}, '
          f'{(pred.seen_score < float(z["seen_thr"])).sum()} below it')
    print(pred.groupby('track').agg(n=('clip_id', 'size'), seen=('seen_score', 'median'), resid=('resid', 'median'),
                                    margin=('margin', 'median'), inlier=('inlier_frac', 'median')).round(3).to_string())
    print('route_hint:', pred.route_hint.value_counts().to_dict(), '| by seen_score threshold:',
          pd.crosstab(pred.route_hint, pred.seen_score < float(z['seen_thr'])).to_dict())
    low = pred.seen_score < float(z['seen_thr'])
    print('below threshold: n', int(low.sum()), 'median margin', round(pred.margin[low].median(), 3), 'median inlier_frac',
          round(pred.inlier_frac[low].median(), 3), '| above: margin', round(pred.margin[~low].median(), 3), 'inlier_frac',
          round(pred.inlier_frac[~low].median(), 3))
    return pred


def tune(path):
    base = dict(P)
    grid = [dict()] + [dict(ts=v) for v in (0.01, 0.02, 0.05, 0.1)] + [dict(h=v) for v in (1.5, 2.0, 3.5, 5.0)] + \
           [dict(tol=v) for v in ((0.5, 0.25, 0.12), (0.6, 0.4, 0.3))] + [dict(slack=v) for v in (0.06, 0.25)] + \
           [dict(skip=v) for v in (0.1, 0.6)]
    for g in grid:
        V, cs, _ = run_cv(path, {**base, **g}, verbose=False)
        o = cs[cs.ok]
        print(f'{str(g):38s} V={V:.4f} ok={cs.ok.mean():.4f} start mean {o.e_start.mean():6.2f} med {o.e_start.median():5.2f} '
              f'span mean {o.e_span.mean():6.2f} med {o.e_span.median():5.2f} s_path {cs.s_path.mean():.4f}', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'cv':
        run_cv(sys.argv[2])
    elif sys.argv[1] == 'tune':
        tune(sys.argv[2])
    else:
        run_pred(sys.argv[2])
