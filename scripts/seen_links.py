import sys, os, numpy as np, pandas as pd, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seen_fit as sf
from scorer import clip_scores, leaderboard, XY, PCT

def fit_all(z, clip_ids, durations, tracks, prof, P, frac, sim, cand_track, wmul=None, only=None, tgrid=0.2, grp=None):
    names = np.array(sorted(set(sf.nfc(s) for s in z['tr_track'])))
    qc = z['q_clip']; qt = z['q_t']
    order = np.argsort(qc, kind='stable')
    bounds = np.searchsorted(qc[order], np.arange(len(clip_ids) + 1))
    rows = []; fits = {}
    for ci in range(len(clip_ids)):
        idx = order[bounds[ci]:bounds[ci + 1]]
        if len(idx) == 0 or (only is not None and ci not in only):
            continue
        s = sim[idx]; ct = cand_track[idx]; t = qt[idx].astype(float)
        if grp is None:
            smax = np.where(ct >= 0, s, -9).max(1, keepdims=True)
            w = np.where(ct >= 0, np.exp((s - smax) / P['ts']), 0.0)
        else:
            g = grp[idx]
            w = np.zeros_like(s, dtype=float)
            for gv in (0, 1):
                mk = (ct >= 0) & (g == gv)
                smax = np.where(mk, s, -9).max(1, keepdims=True)
                w = np.where(mk, np.exp((s - smax) / P['ts']), w)
        if wmul is not None:
            w = w * wmul[idx]
        tv = P['topv']
        o = np.argsort(-w, axis=1)[:, :tv]
        cto = np.take_along_axis(ct, o, 1); wo = np.take_along_axis(w * np.maximum(s, 0), o, 1)
        vote = np.bincount(cto[cto >= 0], weights=wo[cto >= 0], minlength=len(names))
        k = int(vote.argmax()); name = names[k]
        margin = float(vote[k] / max(vote.sum(), 1e-9))
        L = tracks[name]['L']
        pos = np.where(ct == k, frac[idx] * L, np.nan)
        T = float(durations[ci])
        pf, d = sf.fit_clip(t, pos, np.where(ct == k, w, 0.0), prof[name], T, P)
        r = dict(clip_id=clip_ids[ci], track=name, margin=margin, seen_score=float(np.median(s[:, 0])), n_cand=float((np.where(ct == k, w, 0.0) > 0.05).sum(1).mean()), n_frames=len(idx), duration_s=T, **d)
        r['inlier_frac'] = r['n_in'] / max(len(idx), 1)
        r['route_hint'] = 'seen' if (r['inlier_frac'] >= 0.8 and margin >= 0.9 and 0.3 <= (d.get('pace') or 0) <= 1.5) else 'unseen?'
        if pf is None:
            p0, p1, p6 = 0.0, 0.05 * L, np.linspace(0.0125, 0.0375, 6) * L
        else:
            pp = pf(np.r_[0.0, T]); p0, p1 = pp[0], pp[1]; p6 = pf.path(PCT * T)
            tk = np.arange(0, T + tgrid, tgrid)
            fits[ci] = (k, tk, pf(tk), pf.obs)
        p0 = float(np.clip(p0, 0, L)); p1 = float(np.clip(max(p1, p0 + 1.0), 0, L))
        r['fraction_start'] = p0 / L; r['fraction_end'] = p1 / L
        tkk = tracks[name]
        x = np.interp(p6 / L, tkk['frac'], tkk['px']); y = np.interp(p6 / L, tkk['frac'], tkk['py'])
        for i in range(6):
            r[f'x{i + 1}'] = float(x[i]); r[f'y{i + 1}'] = float(y[i]); r[f'pf{i + 1}'] = float(p6[i] / L)
        rows.append(r)
    return pd.DataFrame(rows), fits, names


def score6(pred, truth, tracks, tag=''):
    tr = truth[truth.clip_id.isin(pred.clip_id)]
    c = clip_scores(pred[['clip_id', 'track', 'fraction_start', 'fraction_end'] + XY], tr, {k: v['L'] for k, v in tracks.items()}, len_mode='six')
    o = c[c.ok]
    print(f'{tag:40s} V6 {leaderboard(c):.4f} ok {c.ok.mean():.4f} s_start {c.s_start.mean():.4f} s_span {c.s_span.mean():.4f} s_path {c.s_path.mean():.4f} | '
          f'start mean {o.e_start.mean():5.2f} med {o.e_start.median():4.2f} >25m {(o.e_start > 25).mean():.3f} span mean {o.e_span.mean():5.2f} med {o.e_span.median():4.2f}', flush=True)
    return c
