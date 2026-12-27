import sys, os, argparse, numpy as np, pandas as pd
from scipy.interpolate import PchipInterpolator
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import seen_fit as sf
from scorer import PCT, XY, clip_scores, leaderboard

META = os.path.join(ROOT, 'data', 'meta')


def load_tel(clips):
    tel = pd.read_parquet(os.path.join(META, 'train_telemetry.parquet'), columns=['clip_id', 'x_m', 'y_m', 'track_fraction'])
    tel = tel[tel.clip_id.isin(set(clips))]
    return {c: (g.track_fraction.values, np.c_[g.x_m.values, g.y_m.values]) for c, g in tel.groupby('clip_id', sort=False)}


def rigid(P, Q):
    mp, mq = P.mean(0), Q.mean(0); A, B = P - mp, Q - mq
    U, S, Vt = np.linalg.svd(A.T @ B); d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, d]) @ Vt
    t = mq - mp @ R
    return R, t, float(np.sqrt((((P @ R + t) - Q) ** 2).sum(1).mean()))


def train_frames_to_map(tk, frac, xy):
    Q = np.c_[np.interp(frac, tk['frac'], tk['px']), np.interp(frac, tk['frac'], tk['py'])]
    R, tr, rms = rigid(xy, Q)
    return xy @ R + tr, rms


def apply(base, pairs, tracks, truth, tel, verbose=True):
    tr_rows = {r.clip_id: r for r in truth[truth.clip_id.isin(set(pairs.tr))].itertuples()}
    by = {c: g for c, g in pairs.groupby('test')}
    out = base.copy(); stat = []; mapc = {}
    for j, r in enumerate(base.itertuples()):
        if r.clip_id not in by:
            continue
        T = float(r.duration_s); nT = int(round(T * 50)) + 1; tt = np.arange(nT) / 50.0
        kf = np.full(nT, np.nan); kx = np.full((nT, 2), np.nan); trk = None; rms_max = 0.0
        fq_ = PCT * T * 50.0; cands = []
        for q in by[r.clip_id].itertuples():
            if q.tr not in tel or q.tr not in tr_rows:
                continue
            d = int(q.delta); lo, hi = max(0, -d), min(nT - 1, len(tel[q.tr][0]) - 1 - d)
            if hi >= lo:
                cands.append((-int(((fq_ >= lo) & (fq_ <= hi)).sum()), -(hi - lo), q.tr, d, lo, hi))
        for _, _, trc, d, lo, hi in sorted(cands):
            q = type('Q', (), dict(tr=trc, delta=d))
            frac, xy = tel[q.tr]; row = tr_rows[q.tr]
            if q.tr not in mapc:
                mapc[q.tr] = train_frames_to_map(tracks[sf.nfc(row.track)], frac, xy)
            mxy, rms = mapc[q.tr]; rms_max = max(rms_max, rms)
            sl = slice(lo, hi + 1); new = np.isnan(kf[sl])
            kf[sl] = np.where(new, frac[lo + d:hi + 1 + d], kf[sl]); kx[sl] = np.where(new[:, None], mxy[lo + d:hi + 1 + d], kx[sl])
            trk = sf.nfc(row.track)
        cov = np.isfinite(kf)
        if not cov.any():
            continue
        L = tracks[trk]['L']; tk = tracks[trk]
        same_track = (trk == r.track)
        knots_t = np.r_[0.0, PCT * T, T]
        knots_p = np.maximum.accumulate(np.r_[r.fraction_start, [getattr(r, f'pf{k}') for k in range(1, 7)], r.fraction_end] * L)
        knots_p = knots_p + np.arange(8) * 1e-6
        fit = PchipInterpolator(knots_t, knots_p)(tt) if same_track else None
        known = kf * L
        idx = np.flatnonzero(cov)
        if fit is None:
            v0 = (known[idx[min(5, len(idx) - 1)]] - known[idx[0]]) / max((idx[min(5, len(idx) - 1)] - idx[0]) / 50.0, 1e-3)
            v1 = (known[idx[-1]] - known[idx[max(len(idx) - 6, 0)]]) / max((idx[-1] - idx[max(len(idx) - 6, 0)]) / 50.0, 1e-3)
            fit = np.interp(tt, tt[idx], known[idx])
            fit[:idx[0]] = known[idx[0]] - v0 * (tt[idx[0]] - tt[:idx[0]]); fit[idx[-1] + 1:] = known[idx[-1]] + v1 * (tt[idx[-1] + 1:] - tt[idx[-1]])
        corr = np.interp(np.arange(nT), idx, (known - fit)[idx])
        p = np.where(cov, known, fit + corr)
        p = np.maximum.accumulate(p)
        tq = PCT * T; fq = tq * 50.0
        p6 = np.interp(fq, np.arange(nT), p)
        lo_i = np.floor(fq).astype(int); hi_i = np.minimum(lo_i + 1, nT - 1)
        c6 = cov[lo_i] & cov[hi_i]
        xy_line = np.c_[np.interp(p6 / L % 1.0, tk['frac'], tk['px']), np.interp(p6 / L % 1.0, tk['frac'], tk['py'])]
        w = (fq - lo_i)[:, None]
        xy_known = (1 - w) * kx[lo_i] + w * kx[hi_i]
        xy6 = np.where(c6[:, None], xy_known, xy_line)
        if 0 < c6.sum() < 6:
            off = (xy_known - xy_line)[c6]
            near = np.array([np.flatnonzero(c6)[np.argmin(np.abs(np.flatnonzero(c6) - k))] for k in range(6)])
            xy6 = np.where(c6[:, None], xy_known, xy_line + (xy_known - xy_line)[near])
        ix = out.index[j]
        p0 = float(np.clip(p[0], 0, L)); p1 = float(np.clip(max(p[-1], p0 + 1.0), 0, L))
        out.at[ix, 'track'] = trk; out.at[ix, 'fraction_start'] = p0 / L; out.at[ix, 'fraction_end'] = p1 / L
        for k in range(6):
            out.at[ix, f'pf{k + 1}'] = float(p6[k] / L); out.at[ix, f'x{k + 1}'] = float(xy6[k, 0]); out.at[ix, f'y{k + 1}'] = float(xy6[k, 1])
        stat.append(dict(clip_id=r.clip_id, cov=float(cov.mean()), start=bool(cov[0]), end=bool(cov[-1]), six=int(c6.sum()), same_track=same_track,
                         rms=rms_max, d_start=float(p0 - r.fraction_start * L) if same_track else np.nan,
                         d_span=float((p1 - p0) - (r.fraction_end - r.fraction_start) * L) if same_track else np.nan))
    st = pd.DataFrame(stat)
    if verbose and len(st):
        print(f'same-lap transfer: {len(st)} clips touched; mean coverage {st["cov"].mean():.2f}; start exact {int(st.start.sum())}, end exact {int(st.end.sum())}, '
              f'both {int((st.start & st.end).sum())}, all six exact {int((st.six == 6).sum())}, circuit changed {int((~st.same_track).sum())}; '
              f'median |start change| {st.d_start.abs().median():.1f} m, |span change| {st.d_span.abs().median():.1f} m; rigid rms max {st.rms.max():.3f} m')
    return out, st


def sim_pairs(truth, tel, clips):
    rows = []; tix = truth.set_index('clip_id')
    for (trk, lap), g in truth.groupby(['track', 'lap']):
        ids = g.clip_id.tolist()
        for a in ids:
            if a not in clips:
                continue
            fa = tel[a][0]
            for b in ids:
                if b == a:
                    continue
                fb = tel[b][0]; L = tix.L[a]
                if fb[0] <= fa[0] <= fb[-1]:
                    k = int(np.argmin(np.abs(fb - fa[0]))); n = min(len(fa), len(fb) - k)
                    if n >= 25 and np.abs(fb[k:k + n] - fa[:n]).max() * L < 0.5:
                        rows.append((a, b, k))
                elif fa[0] <= fb[0] <= fa[-1]:
                    k = int(np.argmin(np.abs(fa - fb[0]))); n = min(len(fb), len(fa) - k)
                    if n >= 25 and np.abs(fa[k:k + n] - fb[:n]).max() * L < 0.5:
                        rows.append((a, b, -k))
    return pd.DataFrame(rows, columns=['test', 'tr', 'delta'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('base'); ap.add_argument('pairs', nargs='?'); ap.add_argument('out', nargs='?')
    ap.add_argument('--psnr', type=float, default=30.0); ap.add_argument('--ratio', type=float, default=1.5)
    a = ap.parse_args()
    tracks = sf.load_tracks()
    truth = pd.read_parquet(os.path.join(META, 'train_truth.parquet'))
    base = pd.read_parquet(a.base)
    if a.cmd == 'sim':
        truth['track'] = truth.track.map(sf.nfc)
        tel = load_tel(truth.clip_id)
        pairs = sim_pairs(truth, tel, set(base.clip_id))
        print('simulated pairs', len(pairs), 'for', pairs.test.nunique(), 'of', len(base), 'clips')
        out, st = apply(base, pairs, tracks, truth, tel)
        tl = {k: v['L'] for k, v in tracks.items()}; tr = truth[truth.clip_id.isin(base.clip_id)]
        cols = ['clip_id', 'track', 'fraction_start', 'fraction_end'] + XY
        c0 = clip_scores(base[cols], tr, tl, len_mode='six'); c1 = clip_scores(out[cols], tr, tl, len_mode='six')
        for tag, c in (('base', c0), ('with transfer', c1)):
            print(f'{tag:14s} V6 {leaderboard(c):.4f} s_start {c.s_start.mean():.4f} s_span {c.s_span.mean():.4f} s_path {c.s_path.mean():.4f}')
        m = c1.merge(st, on='clip_id', how='left').merge(c0[['clip_id', 'S']].rename(columns={'S': 'S0'}), on='clip_id')
        m['grp'] = np.where(m['cov'].isna(), 'untouched', np.where(m['cov'] > 0.999, 'full', np.where(m.start | m.end, 'partial with an end', 'partial inside')))
        print(m.groupby('grp').agg(n=('S', 'size'), S0=('S0', 'mean'), S=('S', 'mean'), s_start=('s_start', 'mean'), s_span=('s_span', 'mean'), s_path=('s_path', 'mean')).round(4).to_string())
    else:
        pairs = pd.read_parquet(a.pairs)
        pairs = pairs[(pairs.psnr >= a.psnr) & (pairs.mse_side >= a.ratio * pairs.mse)]
        tel = load_tel(pairs.tr)
        out, st = apply(base, pairs, tracks, truth, tel)
        out.to_parquet(a.out); st.to_parquet(a.out.replace('.parquet', '_stat.parquet'))
        print('wrote', a.out)
