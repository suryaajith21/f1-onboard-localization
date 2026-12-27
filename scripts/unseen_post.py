import argparse, os, sys, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import unseen, unseen_chain as U2, corner_refine as CR
from ego_io import load_ego

G = 4.0


def hprof(cons, k=1.0):
    p = cons['p'] - cons['lo']; q = np.arange(0, p[-1] * k, G)
    return np.interp(q / k, p, cons['H'])


def align(ca, cb, minov=75):
    B = hprof(cb); best = None; cB = np.r_[0, np.cumsum(B)]; cB2 = np.r_[0, np.cumsum(B * B)]
    for k in np.arange(0.85, 1.151, 0.01):
        A = hprof(ca, k); na, nb = len(A), len(B); cA = np.r_[0, np.cumsum(A)]; cA2 = np.r_[0, np.cumsum(A * A)]
        cc = np.correlate(B, A, 'full')
        for j in range(len(cc)):
            sh = j - (na - 1); i0 = max(0, -sh); i1 = min(na, nb - sh); n = i1 - i0
            if n < minov:
                continue
            sd = (cA[i1] - cA[i0]) - (cB[i1 + sh] - cB[i0 + sh]); sd2 = (cA2[i1] - cA2[i0]) + (cB2[i1 + sh] - cB2[i0 + sh]) - 2 * cc[j]
            rms = np.sqrt(max(sd2 / n - (sd / n) ** 2, 0))
            if best is None or rms < best[0]:
                best = (rms, k, sh * G, n * G)
    return best


def clip_nodes(r, tb):
    return np.r_[r.x, r.x + r.scale * np.interp(U2.PCT * tb['T'], tb['t'], tb['d']), r.x + r.scale * tb['ell']]


COLS = ['s_start'] + [f'q{k}' for k in range(1, 7)] + ['s_end']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('full'); ap.add_argument('csv'); ap.add_argument('ego'); ap.add_argument('out')
    ap.add_argument('--relabel', default=''); ap.add_argument('--replace', default=''); ap.add_argument('--set', default='')
    ap.add_argument('--no-corner', action='store_true'); ap.add_argument('--sim', default=None, help='lap-simulation speed profiles (lapsim.py)'); ap.add_argument('--sim-w', type=float, default=0.7); ap.add_argument('--blend', type=float, default=None); ap.add_argument('--pin', default='', help='CHAIN:p=s,p=s,...:END_SLOPE (p from the chain start)')
    a = ap.parse_args()
    for kv in [x for x in a.set.split(',') if x]:
        k, v = kv.split('='); CR.R[k] = v if isinstance(CR.R[k], str) else type(CR.R[k])(eval(v))
    out = pd.read_parquet(a.full).reset_index(drop=True); base = pd.read_csv(a.csv)
    ego = load_ego(a.ego); dur = pd.read_csv(os.path.join(ROOT, 'data/meta/validation_durations.csv')).set_index('clip_id').duration_s.to_dict()
    clips = out.clip_id.tolist(); tab = U2.clip_table(ego, clips, dur); maps = unseen.load_maps()
    x = out.x.values; s = out.scale.values
    cons = lambda c: U2.consensus(np.flatnonzero((out.chain == c).values), clips, tab, x, s)
    for spec in [t for t in a.relabel.split(';') if t]:
        c, trk, sibs = spec.split(':'); c = int(c); trk = [k for k in maps if trk in k][0]; ca = cons(c); acc = []
        for b in [int(v) for v in sibs.split(',')]:
            cb = cons(b); rms, k, sh, ov = align(ca, cb); phi = CR.chain_phi(out[out.chain == b], tab)
            print(f'chain {c} -> sibling {b}: heading rms {rms:.1f} deg over {ov:.0f} m, stretch {k:.2f}')
            acc.append(np.array([phi(cb['lo'] + k * (clip_nodes(r, tab[r.clip_id]) - ca['lo']) + sh) for r in out[out.chain == c].itertuples()]))
        new = np.mean(acc, 0); ix = out.index[out.chain == c]
        print(f'chain {c}: {len(ix)} clips {out.track[ix[0]]} {out.s_start[ix].min():.0f}-{out.s_end[ix].max():.0f} -> {trk} {new[:, 0].min():.0f}-{new[:, -1].max():.0f}; sibling spread {np.std(acc, 0).mean():.1f} m')
        out.loc[ix, COLS] = new; out.loc[ix, 'track'] = trk; out.loc[ix, 'conf'] = 0.6
    if not a.no_corner:
        out, rep = CR.refine(out, tab, maps, verbose=True)
    LM = dict(CR.LM)
    for spec in [t for t in a.replace.split(';') if t]:
        c, sibs = spec.split(':'); c = int(c); ca = cons(c); g = out[out.chain == c]; phi = CR.chain_phi(g, tab)
        cc = CR.corners(ca['p'], ca['H'], CR.R['thr'], CR.R['win'], CR.R['mint_chain'], edge=CR.R['edge'])
        tgt = {}
        for b in [int(v) for v in sibs.split(',')]:
            cb = cons(b); phb = CR.chain_phi(out[out.chain == b], tab)
            cbn = CR.corners(cb['p'], cb['H'], CR.R['thr'], CR.R['win'], CR.R['mint_chain'], edge=CR.R['edge'])
            pr = CR.match([(float(phi(p)), t) for p, t, _, _ in cc], [(float(phb(p)), t) for p, t, _, _ in cbn])
            for i, j in pr:
                tgt.setdefault(i, []).append(float(phb(cbn[j][0])))
            print(f'chain {c} vs sibling {b}: ' + ' '.join(f'{cc[i][0]:.0f}->{phb(cbn[j][0]):.0f}' for i, j in pr))
        ii = sorted(tgt); P = np.array([cc[i][0] for i in ii]); M = np.array([np.mean(tgt[i]) for i in ii])
        r = (M[-1] - M[0]) / (P[-1] - P[0])

        def psi(p):
            p = np.asarray(p, float); o = np.interp(p, P, M)
            o = np.where(p < P[0], M[0] + r * (p - P[0]), o); return np.where(p > P[-1], M[-1] + r * (p - P[-1]), o)
        new = np.array([psi(clip_nodes(rw, tab[rw.clip_id])) for rw in g.itertuples()])
        print(f'chain {c}: {len(g)} clips, landmarks {len(P)}, stretch {r:.3f}; {g.s_start.min():.0f}-{g.s_end.max():.0f} -> {new[:, 0].min():.0f}-{new[:, -1].max():.0f}; '
              f'median |start move| {np.median(np.abs(new[:, 0] - g.s_start.values)):.0f} m, span x{np.median((new[:, -1] - new[:, 0]) / (g.s_end.values - g.s_start.values)):.2f}')
        out.loc[g.index, COLS] = new
    for spec in [t for t in a.pin.split(';') if t]:
        c, pins, slope = spec.split(':'); c = int(c); slope = float(slope); ca = cons(c); g = out[out.chain == c]
        P = np.array([float(v.split('=')[0]) for v in pins.split(',')]) + ca['lo']; M = np.array([float(v.split('=')[1]) for v in pins.split(',')])

        def psi(p, P=P, M=M, slope=slope):
            p = np.asarray(p, float); o = np.interp(p, P, M)
            o = np.where(p < P[0], M[0] + slope * (p - P[0]), o); return np.where(p > P[-1], M[-1] + slope * (p - P[-1]), o)
        new = np.array([psi(clip_nodes(rw, tab[rw.clip_id])) for rw in g.itertuples()])
        print(f'chain {c}: {len(g)} clips pinned at {len(P)} landmarks; {g.s_start.min():.0f}-{g.s_end.max():.0f} -> {new[:, 0].min():.0f}-{new[:, -1].max():.0f}; '
              f'|start move| median {np.median(np.abs(new[:, 0] - g.s_start.values)):.0f} m, >50 m: {int((np.abs(new[:, 0] - g.s_start.values) > 50).sum())}, >100 m: {int((np.abs(new[:, 0] - g.s_start.values) > 100).sum())}; span x{np.median((new[:, -1] - new[:, 0]) / (g.s_end.values - g.s_start.values)):.2f}')
        out.loc[g.index, COLS] = new; LM[c] = (P, M)
    if a.sim:
        z = np.load(a.sim, allow_pickle=True)
        for trk, g in out[np.isfinite(out.s_start)].groupby('track'):
            p = z[trk + '|p']; tau = z[trk + '|tau']
            ta = np.interp(np.clip(g.s_start.values, 0, p[-1]), p, tau); tb = np.interp(np.clip(g.s_end.values, 0, p[-1]), p, tau)
            for k in range(6):
                out.loc[g.index, f'q{k + 1}'] = (1 - a.sim_w) * g[f'q{k + 1}'].values + a.sim_w * np.interp(ta + U2.PCT[k] * (tb - ta), tau, p)
        print(f'six-point spacing from {a.sim} (weight {a.sim_w})')
    if a.blend is not None:
        U2.Q['blend'] = a.blend
    sub = U2.to_submission(out, maps)
    rest = base[~base.clip_id.isin(set(sub.clip_id))]
    sub = pd.concat([sub, rest], ignore_index=True)[base.columns.tolist()]
    assert len(sub) == len(base) and sub.clip_id.is_unique and not sub.isna().any().any()
    sub.to_csv(a.out, index=False); out.to_parquet(a.out.replace('.csv', '_full.parquet'))
    m = base.merge(sub, on='clip_id', suffixes=('0', '1')); L = m.track1.map(lambda k: maps[k].L)
    print('moved: track changed', int((m.track0 != m.track1).sum()), '| |start| med %.1f m, >25 m: %d, >100 m: %d' % (((m.fraction_start1 - m.fraction_start0).abs() * L).median(), int((((m.fraction_start1 - m.fraction_start0).abs() * L) > 25).sum()), int((((m.fraction_start1 - m.fraction_start0).abs() * L) > 100).sum())))
    print(sub.track.value_counts().to_string())


if __name__ == '__main__':
    main()
