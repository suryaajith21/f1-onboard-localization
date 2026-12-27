import argparse, os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seen_fit as sf
from seen_links import fit_all, score6
from seen_heading import track_heading, track_heading_tel, clip_shift
from seen_ego import ego_refit, get_ego
from scorer import PCT, XY

P2 = dict(sf.P, ts=0.1, tol=(0.6, 0.4, 0.3), h_path=1.8)


def base_arrays(z):
    tr_track = np.array([sf.nfc(s) for s in z['tr_track']]); names = np.array(sorted(set(tr_track)))
    tidx = {n: i for i, n in enumerate(names)}; cl_track = np.array([tidx[s] for s in tr_track])
    top = z['top_id']; sim = z['top_sim'].astype(np.float32); frac = z['top_frac'].astype(np.float64)
    cand_track = np.where(top >= 0, cl_track[z['tf_clip'][np.maximum(top, 0)]], -1)
    return names, frac, sim, cand_track


def seen_like(p):
    good = (p.inlier_frac >= 0.6) & (p.margin >= 0.7)
    un = ((p.seen_score < 0.80) & ~good) | ((p.seen_score >= 0.80) & (p.seen_score < 0.83) & (p.inlier_frac < 0.5) & (p.margin < 0.6))
    return ~un


def add_extra(extra, names, frac, sim, ct, wm, lam):
    e = np.load(extra, allow_pickle=True)
    ef = np.asarray(e['frac'], float)
    assert len(ef) == len(frac), 'extra estimates do not line up with the retrieval frames'
    et = e['track']
    if et.dtype.kind in 'US':
        tix = {n: i for i, n in enumerate(names)}
        et = np.vectorize(lambda s: tix.get(sf.nfc(s), -1))(et)
    et = np.where(np.isfinite(ef), et.astype(int), -1)
    ew = np.asarray(e['w'], float) if 'w' in e.files else np.ones_like(ef)
    smax = np.where(ct >= 0, sim, -9).max(1, keepdims=True).astype(np.float32)
    return (np.concatenate([frac, np.nan_to_num(ef)], 1), np.concatenate([sim, np.broadcast_to(smax, ef.shape)], 1),
            np.concatenate([ct, et], 1), np.concatenate([wm, lam * ew], 1))


def add_head(head, z, names, frac, sim, ct, wm, lam, conf_min=0.05):
    e = np.load(head, allow_pickle=True)
    assert len(e['h_frac']) == len(frac) and np.array_equal(e['q_clip'], z['q_clip']), 'head estimates do not line up with the retrieval frames'
    tix = {n: i for i, n in enumerate(names)}
    hmap = np.array([tix.get(sf.nfc(str(n)), -1) for n in e['h_tracks']])
    hf = np.asarray(e['h_frac'], float); hc = np.asarray(e['h_conf'], float)
    ht = np.broadcast_to(hmap[np.asarray(e['h_trk']).astype(int)].reshape(len(hf), -1)[:, :1], hf.shape).copy()
    ht = np.where(np.isfinite(hf) & (hc >= conf_min), ht, -1)
    smax = np.where(ct >= 0, sim, -9).max(1, keepdims=True).astype(np.float32)
    return (np.concatenate([frac, np.nan_to_num(hf)], 1), np.concatenate([sim, np.broadcast_to(smax, hf.shape)], 1),
            np.concatenate([ct, ht], 1), np.concatenate([wm, lam * hc], 1))


def post(p, fits, ids, tracks, ego=None, ego_fit=False, ego_shift=0.0, sharp_min=1.0, hres_max=99.0, gain=False, fit_ends_only=False,
         span_blend=0.0, pace_band=(0.93, 1.07), fit_mode='both', gate=(1.3, 1.0), skip=(), calib=False):
    fit_mode = 'ends' if fit_ends_only else fit_mode
    """Ego-motion post-processing of the fitted position curves. Returns a new prediction frame."""
    if ego is None or not (ego_fit or ego_shift or span_blend):
        return p

    def ego_dist(e, T):
        t = np.asarray(e[0], float); v = np.asarray(e[1], float)
        te = np.r_[min(0.0, t[0] - 1e-3), t, max(T, t[-1] + 1e-3)]; ve = np.r_[v[0], v, v[-1]]
        return float(np.sum((ve[1:] + ve[:-1]) / 2 * np.diff(te)))
    if calib:
        cidx0 = {c: i for i, c in enumerate(ids)}; acc = {}
        for r in p.itertuples():
            f = fits.get(cidx0[r.clip_id])
            if f is None or r.clip_id not in ego or r.inlier_frac < 0.95 or len(f[3][0]) < 10:
                continue
            t = np.asarray(ego[r.clip_id][0], float); v = np.asarray(ego[r.clip_id][1], float)
            m = (t > 0.6) & (t < r.duration_s - 0.6)
            vf = (np.interp(t[m] + 0.4, f[1], f[2]) - np.interp(t[m] - 0.4, f[1], f[2])) / 0.8
            acc.setdefault(r.track, []).append(np.stack([v[m], vf], 1))
        gcal = {}
        for trk, a_ in acc.items():
            a_ = np.concatenate(a_); a_ = a_[(a_[:, 0] > 3) & (a_[:, 1] > 3)]
            if len(a_) < 3000:
                continue
            edges = np.unique(np.quantile(a_[:, 0], np.linspace(0, 1, 15)))
            b = np.clip(np.digitize(a_[:, 0], edges[1:-1]), 0, len(edges) - 2)
            xs_ = np.array([np.median(a_[b == i, 0]) for i in range(len(edges) - 1)])
            ys_ = np.array([np.median(a_[b == i, 1] / a_[b == i, 0]) for i in range(len(edges) - 1)])
            gcal[trk] = (xs_, ys_)
        print('ego speed recalibration (ratio fitted/ego at low, mid, high speed):',
              {k: tuple(np.round(np.interp([20, 50, 80], v[0], v[1]), 2)) for k, v in gcal.items()})
        ego = dict(ego)
        for r in p.itertuples():
            if r.clip_id in ego and r.track in gcal:
                t, v, w = ego[r.clip_id]; v = np.asarray(v, float)
                ego[r.clip_id] = (t, v * np.interp(v, *gcal[r.track]), w)
    kcal = {}
    if span_blend:
        rr = [(r.track, (r.fraction_end - r.fraction_start) * tracks[r.track]['L'] / max(ego_dist(ego[r.clip_id], r.duration_s), 1.0))
              for r in p.itertuples() if r.clip_id in ego and pace_band[0] <= (r.pace or 0) <= pace_band[1] and r.inlier_frac >= 0.9]
        rr = pd.DataFrame(rr, columns=['track', 'k'])
        g = rr.groupby('track').k
        mad = g.apply(lambda x: 1.4826 * np.median(np.abs(np.log(x) - np.log(x).median())))
        kcal = {t: (float(m), float(mad[t])) for t, m in g.median().items() if g.size()[t] >= 20}
        print('span blend: per-track ratio fit/ego (median, MAD of log):', {k: (round(v[0], 3), round(v[1], 3)) for k, v in kcal.items()})
    H = track_heading_tel(tracks) if os.environ.get('HEAD', 'map') == 'tel' else {k: track_heading(v) for k, v in tracks.items()}
    cidx = {c: i for i, c in enumerate(ids)}
    p = p.copy(); nfit = nsh = nbl = nrej = 0; dl = []; span_blend_mad = float(os.environ.get('BLEND_MAD', 0.06))
    for j, r in enumerate(p.itertuples()):
        f = fits.get(cidx[r.clip_id])
        if f is None or r.clip_id not in ego or r.track in skip:
            continue
        k, tk, pk, obs = f; L = tracks[r.track]['L']; T = r.duration_s; tkk = tracks[r.track]
        e = ego[r.clip_id]
        ends = lambda q: np.interp(q, tk, pk)
        p0, p1 = r.fraction_start * L, r.fraction_end * L
        p6 = np.array([getattr(r, f'pf{i}') for i in range(1, 7)]) * L
        curve = ends
        if ego_fit and len(obs[0]) >= 6:
            res = ego_refit(obs, e, T, L)
            if res is not None:
                to, po, wo = obs
                r_ego = np.sqrt(np.average((po - res[0](to)) ** 2, weights=wo)); r_lo = np.sqrt(np.average((po - ends(to)) ** 2, weights=wo))
                if r_ego > gate[0] * r_lo + gate[1]:
                    res = None; nrej += 1
            if res is not None:
                nfit += 1
                if fit_mode in ('both', 'ends'):
                    p0, p1 = res[0](np.r_[0.0, T])
                if fit_mode in ('both', 'path'):
                    p6 = res[0](PCT * T)
                if fit_mode == 'both':
                    curve = res[0]
                elif fit_mode == 'path':
                    p6 = p6 + (ends(T / 2) - res[0](T / 2))
        if ego_shift:
            s, h = H[r.track]
            d, sharp, hres, g, turn = clip_shift(np.asarray(e[0], float), np.asarray(e[2], float), curve, s, h, L, gain=gain)
            if sharp > sharp_min and abs(d) < 59 and hres < hres_max:
                sh = ego_shift * d; p0 += sh; p1 += sh; p6 = p6 + sh; nsh += 1; dl.append(d)
        if span_blend and r.track in kcal and pace_band[0] <= (r.pace or 0) <= pace_band[1] and kcal[r.track][1] < span_blend_mad:
            sp_e = kcal[r.track][0] * ego_dist(e, T); sp = p1 - p0
            if sp > 5 and 0.85 < sp_e / sp < 1.15:
                sc_ = (span_blend * sp_e + (1 - span_blend) * sp) / sp
                pm = (p0 + p1) / 2
                p0 = pm + (p0 - pm) * sc_; p1 = pm + (p1 - pm) * sc_; p6 = pm + (p6 - pm) * sc_; nbl += 1
        p0 = float(np.clip(p0, 0, L)); p1 = float(np.clip(max(p1, p0 + 1.0), 0, L)); p6 = np.clip(p6, 0, L)
        ix = p.index[j]
        p.at[ix, 'fraction_start'] = p0 / L; p.at[ix, 'fraction_end'] = p1 / L
        for i in range(6):
            p.at[ix, f'pf{i + 1}'] = p6[i] / L
            p.at[ix, f'x{i + 1}'] = float(np.interp(p6[i] / L, tkk['frac'], tkk['px'])); p.at[ix, f'y{i + 1}'] = float(np.interp(p6[i] / L, tkk['frac'], tkk['py']))
    print(f'ego post-processing: speed-shaped refit on {nfit} clips ({nrej} rejected by the gate), span blend on {nbl} clips, heading shift on {nsh} clips'
          + (f' (median {np.median(dl):.1f} m, MAD {1.4826 * np.median(np.abs(np.array(dl) - np.median(dl))):.1f} m)' if dl else ''))
    return p


def fit(z, ids, dur, tracks, prof, P, only=None, xmatch=None, lam=1.0, iters=1, extra=None, lam_extra=1.0, seen_score=None, head=None, lam_head=1.0):
    names, frac, sim, ct = base_arrays(z)
    wm = np.ones_like(frac)
    if extra:
        frac, sim, ct, wm = add_extra(extra, names, frac, sim, ct, wm, lam_extra)
    if head:
        frac, sim, ct, wm = add_head(head, z, names, frac, sim, ct, wm, lam_head)
    p, fits, _ = fit_all(z, ids, dur, tracks, prof, P, frac, sim, ct, wmul=wm, only=only)
    if seen_score is not None:
        p['seen_score'] = pd.Series(seen_score, index=ids).reindex(p.clip_id).values
    if xmatch:
        x = np.load(xmatch, allow_pickle=False)
        assert np.array_equal(x['q_clip'], z['q_clip']) and len(x['xm_clip']) == len(frac), 'xmatch frames do not line up with the retrieval file'
        xc = x['xm_clip'].astype(int); xt = x['xm_t'].astype(float); xs = x['xm_sim'].astype(np.float32)
        Lk = np.array([tracks[n]['L'] for n in names])
        for it in range(iters):
            pi = p.set_index('clip_id')
            okc = pd.Series(seen_like(p).values, index=p.clip_id).reindex(ids).fillna(False).values
            inl = pi.inlier_frac.reindex(ids).fillna(0).values
            fx = np.full(xc.shape, np.nan); cx = np.full(xc.shape, -1); wx = np.zeros(xc.shape)
            for b in np.unique(xc[xc >= 0]):
                f = fits.get(int(b))
                if f is None or not okc[b]:
                    continue
                k, tk, pk = f[:3]
                m = xc == b
                fx[m] = np.interp(xt[m], tk, pk) / Lk[k]; cx[m] = k
                wx[m] = lam * (1.0 if inl[b] >= 0.95 else 0.3)
            p, fits, _ = fit_all(z, ids, dur, tracks, prof, P, np.concatenate([frac, np.nan_to_num(fx)], 1), np.concatenate([sim, xs], 1),
                                 np.concatenate([ct, cx], 1), wmul=np.concatenate([wm, wx], 1), only=only)
            if seen_score is not None:
                p['seen_score'] = pd.Series(seen_score, index=ids).reindex(p.clip_id).values
            print(f'links pass {it + 1}: used for {int((cx >= 0).any(1).sum())} of {len(cx)} frames')
    return p, fits


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd'); ap.add_argument('retr'); ap.add_argument('out', nargs='?', default=None)
    ap.add_argument('--xmatch', default=None); ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--iters', type=int, default=1); ap.add_argument('--P', default='dict()')
    ap.add_argument('--extra', default=None); ap.add_argument('--lam-extra', type=float, default=1.0)
    ap.add_argument('--score-from', default=None, help='raw retrieval file whose seen_score / seen_thr are used (when RETR is in another similarity scale)')
    ap.add_argument('--head', default=None, help="position-head file with h_* classifier estimates, same frames as RETR"); ap.add_argument('--lam-head', type=float, default=1.0)
    ap.add_argument('--ego', default=None); ap.add_argument('--ego-fit', action='store_true'); ap.add_argument('--ego-shift', type=float, default=0.0)
    ap.add_argument('--hres-max', type=float, default=99.0); ap.add_argument('--sharp-min', type=float, default=1.0)
    ap.add_argument('--gain', action='store_true'); ap.add_argument('--fit-ends-only', action='store_true')
    ap.add_argument('--span-blend', type=float, default=0.0)
    ap.add_argument('--fit-mode', default='both', choices=['both', 'ends', 'path'])
    ap.add_argument('--calib', action='store_true', help='recalibrate ego speed per track against the fitted curves')
    ap.add_argument('--ego-skip', default='', help='comma-separated tracks on which the ego model is not trusted')
    ap.add_argument('--gate', default='1.3,1.0', help='speed-shaped fit accepted if its residual < A * retrieval-curve residual + B metres')
    a = ap.parse_args()
    P = dict(P2, **eval(a.P))
    z = dict(np.load(a.retr, allow_pickle=False))
    tracks = sf.load_tracks(); prof = sf.speed_profiles(tracks)
    if a.cmd == 'cv':
        truth = pd.read_parquet(os.path.join(sf.META, 'train_truth.parquet')); truth['track'] = truth.track.map(sf.nfc)
        ids = z['tr_clip_ids']; dur = truth.set_index('clip_id').duration_s.reindex(ids).values
        q = set(np.unique(z['q_clip']).tolist())
        p, fits = fit(z, ids, dur, tracks, prof, P, only=q, extra=a.extra, lam_extra=a.lam_extra, head=a.head, lam_head=a.lam_head)
        score6(p, truth, tracks, 'fit')
        if a.ego:
            ego = get_ego(a.ego, p.clip_id)
            p = post(p, fits, ids, tracks, ego, a.ego_fit, a.ego_shift, a.sharp_min, a.hres_max, a.gain, a.fit_ends_only, a.span_blend, fit_mode=a.fit_mode, gate=tuple(float(v) for v in a.gate.split(',')), skip=set(x for x in a.ego_skip.split(',') if x), calib=a.calib)
            score6(p, truth, tracks, f'fit + ego (fit {a.ego_fit}, shift {a.ego_shift})')
    else:
        ids = z['val_clip_ids']; dur = sf.val_durations(ids, z['val_nframes'])
        if a.score_from:
            zr = np.load(a.score_from, allow_pickle=False)
            ss = pd.Series(zr['seen_score'], index=zr['val_clip_ids'].astype(str)).reindex(np.asarray(ids).astype(str))
            assert ss.notna().all(), 'score-from file does not cover every clip'
            z['seen_score'] = ss.values.astype(np.float32); z['seen_thr'] = zr['seen_thr']
        p, fits = fit(z, ids, dur, tracks, prof, P, xmatch=a.xmatch, lam=a.lam, iters=a.iters, extra=a.extra, lam_extra=a.lam_extra, seen_score=z['seen_score'], head=a.head, lam_head=a.lam_head)
        if a.ego:
            from ego_io import load_ego
            p = post(p, fits, ids, tracks, load_ego(a.ego), a.ego_fit, a.ego_shift, a.sharp_min, a.hres_max, a.gain, a.fit_ends_only, a.span_blend, fit_mode=a.fit_mode, gate=tuple(float(v) for v in a.gate.split(',')), skip=set(x for x in a.ego_skip.split(',') if x), calib=a.calib)
        p['seen_thr'] = float(z['seen_thr'])
    if a.out:
        p.to_parquet(a.out)
        print(f'wrote {a.out}: {len(p)} clips; inlier<0.95 share {(p.inlier_frac < 0.95).mean():.3f}; median resid {p.resid.median():.4f}')
