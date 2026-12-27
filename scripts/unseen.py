import os, sys, glob, unicodedata
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
META = os.path.join(os.path.dirname(HERE), 'data', 'meta')
PCT = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
XY = [f'{a}{i}' for i in range(1, 7) for a in 'xy']
UNSEEN_MAPS = ['2025_dutch', '2025_miami', '2025_saudi_arabian', unicodedata.normalize('NFC', '2025_são_paulo')]

P = dict(M=64, step=2.0, sig_h=3.0, n_eff_per_s=1.5, sig_g=0.08, sig_b=4.0, sig_a=0.06,
         scales=np.round(np.arange(0.80, 1.2001, 0.025), 4), slack=15.0, cap=30.0,
         sig_l=6.0, tau=3.0, temp=1.0, sweeps=4, max_partners=30, per_partner=3, min_sim=None, global_init=False, adapt='center',
         path_mode='map', snap=6, refine_after_global=False)


class Map:
    def __init__(self, name, x, y, g=0.5):
        self.name = name
        s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
        self.L = float(s[-1]); self.s = s; self.x = np.asarray(x, float); self.y = np.asarray(y, float)
        self.g = g
        sg = np.arange(0, self.L + g, g)
        xs = np.interp(sg, s, self.x); ys = np.interp(sg, s, self.y)
        w = max(3, int(round(6.0 / g)))
        xp = np.r_[xs[-w - 1:-1] - (xs[-1] - xs[0]), xs, xs[1:w + 1] + (xs[-1] - xs[0])]
        yp = np.r_[ys[-w - 1:-1] - (ys[-1] - ys[0]), ys, ys[1:w + 1] + (ys[-1] - ys[0])]
        h = np.unwrap(np.arctan2(yp[2 * w:] - yp[:-2 * w], xp[2 * w:] - xp[:-2 * w]))
        h = np.rad2deg(h)
        turn = 360.0 * np.round((h[-1] - h[0]) / 360.0)
        n = len(h)
        self.H = np.r_[h, h[1:] + turn]
        self.n = n

    def head(self, q):
        i = np.clip(np.rint(np.asarray(q) / self.g).astype(np.int64), 0, len(self.H) - 1)
        return self.H[i]

    def xy(self, q):
        q = np.clip(q, 0, self.L)
        return np.stack([np.interp(q, self.s, self.x), np.interp(q, self.s, self.y)], -1)


def load_maps(meta=META):
    maps = {}
    for f in glob.glob(os.path.join(meta, 'tracks', '*.csv')):
        t = pd.read_csv(f)
        name = unicodedata.normalize('NFC', str(t.track.iloc[0]))
        maps[name] = Map(name, t.x_m.values, t.y_m.values)
    return maps


def integrate(t, speed, yaw_rate):
    t = np.asarray(t, float); dt = np.diff(t)
    h = np.deg2rad(np.r_[0, np.cumsum(0.5 * (yaw_rate[1:] + yaw_rate[:-1]) * dt)])
    vx = speed * np.cos(h); vy = speed * np.sin(h)
    x = np.r_[0, np.cumsum(0.5 * (vx[1:] + vx[:-1]) * dt)]; y = np.r_[0, np.cumsum(0.5 * (vy[1:] + vy[:-1]) * dt)]
    return np.stack([x, y], -1)


def profile(t, speed, yaw_rate, M=None):
    M = M or P['M']
    t = np.asarray(t, float) - float(t[0]); speed = np.asarray(speed, float); yaw_rate = np.asarray(yaw_rate, float)
    dt = np.diff(t)
    d = np.r_[0, np.cumsum(0.5 * (speed[1:] + speed[:-1]) * dt)]
    th = np.r_[0, np.cumsum(0.5 * (yaw_rate[1:] + yaw_rate[:-1]) * dt)]
    T = float(t[-1])
    tm = np.linspace(0, T, M)
    return dict(t=t, d=d, th=th, T=T, ell=float(d[-1]), tm=tm, dm=np.interp(tm, t, d), thm=np.interp(tm, t, th),
                speed=speed, yaw=yaw_rate)


def prior(**kw):
    d = dict(a0=1.0, g0=1.0, sig_h=P['sig_h'], sig_g=P['sig_g'], sig_b=P['sig_b'], sig_a=P['sig_a'])
    d.update(kw)
    return d


def _design(pr, pri):
    M = len(pr['tm'])
    A = np.stack([pr['thm'], pr['tm'] / max(pr['T'], 1e-6) - 0.5, np.ones(M)], 1)
    n_eff = max(4.0, P['n_eff_per_s'] * pr['T'])
    W = n_eff / (M * pri['sig_h'] ** 2)
    lam = np.array([1 / pri['sig_g'] ** 2, 1 / pri['sig_b'] ** 2, 0.0])
    p0 = np.array([pri['g0'], 0.0, 0.0])
    Ninv = np.linalg.inv(W * A.T @ A + np.diag(lam) + 1e-9 * np.eye(3))
    return A, W, lam, p0, Ninv


def unary(pr, mp, scales=None, s0=None, pri=None, want_params=False):
    scales = P['scales'] if scales is None else np.atleast_1d(scales)
    s0 = np.arange(0, mp.L, P['step']) if s0 is None else np.atleast_1d(s0)
    pri = pri or prior()
    A, W, lam, p0, Ninv = _design(pr, pri)
    C = np.full((len(scales), len(s0)), np.inf, np.float32)
    PP = np.zeros((len(scales), len(s0), 4), np.float32) if want_params else None
    for k, a in enumerate(scales):
        ok = (s0 >= 0) & (s0 + a * pr['ell'] <= mp.L + P['slack'])
        if not ok.any():
            continue
        Y = mp.head(s0[ok, None] + a * pr['dm'][None, :])
        Pm = (W * (Y @ A) + lam * p0) @ Ninv
        R = Y - Pm @ A.T
        C[k, ok] = W * (R ** 2).sum(1) + ((Pm - p0) ** 2) @ lam + ((a - pri['a0']) / pri['sig_a']) ** 2
        if want_params:
            PP[k, ok, :3] = Pm; PP[k, ok, 3] = np.sqrt((R ** 2).mean(1))
    return (C, PP) if want_params else C


def best_of(C, s0, excl=40.0):
    k, j = np.unravel_index(np.argmin(C), C.shape)
    c = C.min(0)
    far = np.abs(s0 - s0[j]) > excl
    c2 = c[far].min() if far.any() and np.isfinite(c[far]).any() else c[j] + 50.0
    return int(k), int(j), float(C[k, j]), float(c2 - C[k, j])


def route(seen_score, thr=None, verbose=True):
    s = np.asarray(seen_score, float)
    info = {}
    if thr is None:
        from sklearn.mixture import GaussianMixture
        gm = GaussianMixture(2, n_init=3, random_state=0).fit(s[:, None])
        mu = gm.means_.ravel(); sd = np.sqrt(gm.covariances_.ravel()); o = np.argsort(mu)
        grid = np.linspace(mu[o[0]], mu[o[1]], 2001)
        post = gm.predict_proba(grid[:, None])[:, o[0]]
        thr = float(grid[np.argmin(np.abs(post - 0.5))])
        info = dict(mu_lo=float(mu[o[0]]), mu_hi=float(mu[o[1]]),
                    dprime=float((mu[o[1]] - mu[o[0]]) / np.sqrt((sd ** 2).mean())), w_lo=float(gm.weights_[o[0]]))
    m = s < thr
    info.update(thr=thr, n_unseen=int(m.sum()), n=len(s), frac=float(m.mean()),
                n_near_thr=int((np.abs(s - thr) < 0.1 * s.std()).sum()))
    if verbose:
        print('[route]', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items()})
        if info.get('dprime', 9) < 3 or not (0.05 < info['frac'] < 0.30):
            print('[route] WARNING: seen_score is not cleanly bimodal or the unseen share is far from 3/23 = 0.13; check the histogram')
    return m, info


def cluster(emb, k=3, seed=0):
    from sklearn.cluster import KMeans
    E = np.asarray(emb, float); E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
    km = KMeans(k, n_init=10, random_state=seed).fit(E)
    return km.labels_


def assign_maps(evid, labels, names, n_pick=3, verbose=True):
    labs = np.unique(labels)
    E = np.stack([np.minimum(evid[labels == c], P['cap']).mean(0) for c in labs])
    size = np.array([(labels == c).sum() for c in labs])
    if len(labs) <= n_pick:
        r, c = linear_sum_assignment(E * size[:, None])
        pick = dict(zip(labs[r], c))
    else:
        first = E.argmin(1)
        support = np.array([size[first == m].sum() for m in range(E.shape[1])])
        keep = np.argsort(-support)[:n_pick]
        pick = {lab: int(keep[E[i, keep].argmin()]) for i, lab in enumerate(labs)}
    rows = []
    for i, lab in enumerate(labs):
        m = pick[lab]; o = np.argsort(E[i])
        alt = o[0] if o[0] != m else o[1]
        wins = float((evid[labels == lab].argmin(1) == m).mean())
        rows.append(dict(cluster=int(lab), n=int(size[i]), map=names[m], mean_cost=float(E[i, m]),
                         runner_up=names[alt], margin=float(E[i, alt] - E[i, m]), clip_vote_share=wins))
    rep = pd.DataFrame(rows)
    if verbose:
        print(rep.round(3).to_string(index=False))
        if (rep.margin < 0.5).any():
            print('[assign] WARNING: a cluster has a thin margin over its runner-up map')
    return {lab: names[m] for lab, m in pick.items()}, rep


def graph_assign(uid, evid, xm, alpha=0.85, iters=40, verbose=True):
    n = len(uid); idx = {c: i for i, c in enumerate(uid)}
    F0 = -np.minimum(evid, P['cap']).astype(float)
    F0 = F0 - F0.mean(1, keepdims=True)
    if xm is None or not len(xm):
        return F0.argmax(1), F0
    g = xm[xm.a.isin(idx) & xm.b.isin(idx) & (xm.a != xm.b)]
    q = float(np.quantile(g.sim, 0.25)) if len(g) else 0.0
    w = np.maximum(g.sim.values - q, 0.0) + 1e-3 * (g.sim.values >= q)
    ia = g.a.map(idx).values; ib = g.b.map(idx).values
    W = np.zeros((n, n)); np.add.at(W, (ia, ib), w); W = W + W.T
    deg = W.sum(1, keepdims=True)
    Wn = np.divide(W, deg, out=np.zeros_like(W), where=deg > 0)
    al = np.where(deg > 0, alpha, 0.0)
    F = F0.copy()
    for _ in range(iters):
        F = (1 - al) * F0 + al * (Wn @ F)
    lab = F.argmax(1)
    if verbose:
        own = F0.argmax(1)
        print(f'[graph_assign] {n} clips, {int((deg > 0).sum())} linked, sim floor {q:.3f}; '
              f'own-evidence label changed by the graph for {int((own != lab).sum())} clips; counts {np.bincount(lab, minlength=evid.shape[1]).tolist()}')
    return lab, F


def _prep_links(ids, xm):
    idx = {c: i for i, c in enumerate(ids)}
    xm = xm[xm.a.isin(idx) & xm.b.isin(idx) & (xm.a != xm.b)]
    both = pd.concat([xm, xm.rename(columns=dict(a='b', b='a', ta='tb', tb='ta'))], ignore_index=True)
    both = both.drop_duplicates(['a', 'b', 'ta', 'tb'])
    links = [[] for _ in ids]
    for a, g in both.groupby('a', sort=False):
        part = g.groupby('b').sim.max().sort_values(ascending=False).index[:P['max_partners']]
        for b in part:
            gb = g[g.b == b].sort_values('ta')
            if len(gb) > P['per_partner']:
                gb = gb.iloc[np.unique(np.linspace(0, len(gb) - 1, P['per_partner']).round().astype(int))]
            links[idx[a]] += [(float(r.ta), idx[b], float(r.tb), float(r.sim)) for r in gb.itertuples()]
    return links


def _pos(pr, s0, a, t):
    return s0 + a * np.interp(t, pr['t'], pr['d'])


def refine(profs, mp, C, st, links, sc, verbose=False):
    n = len(profs); s0g = np.arange(0, mp.L, P['step'])
    s0 = st['s0'].copy(); a = st['a'].copy(); conf = st['conf'].copy()
    w_nb = np.clip(conf, 0.05, 1.0)
    for sweep in range(P['sweeps']):
        order = np.argsort(-conf); moved = 0
        for i in order:
            if not links[i]:
                continue
            F = C[i] / P['temp']
            F = F.astype(np.float64).copy()
            di = np.array([np.interp(l[0], profs[i]['t'], profs[i]['d']) for l in links[i]])
            tgt = np.array([_pos(profs[l[1]], s0[l[1]], a[l[1]], l[2]) for l in links[i]])
            w = np.array([w_nb[l[1]] for l in links[i]])
            w = w * min(1.0, 12.0 / max(w.sum(), 1e-9))
            for k, ak in enumerate(sc):
                r = (s0g[None, :] + ak * di[:, None] - tgt[:, None]) / P['sig_l']
                F[k] += (w[:, None] * np.minimum(r * r, P['tau'] ** 2)).sum(0)
            k, j = np.unravel_index(np.argmin(F), F.shape)
            if abs(s0g[j] - s0[i]) > 1e-6 or abs(sc[k] - a[i]) > 1e-9:
                moved += 1
            s0[i] = s0g[j]; a[i] = sc[k]
            c = F.min(0); far = np.abs(s0g - s0g[j]) > 40
            marg = (c[far].min() - F[k, j]) if far.any() and np.isfinite(c[far]).any() else 50.0
            conf[i] = 1 - np.exp(-0.5 * max(marg, 0))
        w_nb = np.clip(conf, 0.3, 1.0)
        if verbose:
            print(f'  [refine] sweep {sweep}: moved {moved}/{n}')
        if moved == 0:
            break
    return dict(s0=s0, a=a, conf=conf)


def global_align(profs, mp, C, st, links, sc, verbose=False):
    from scipy.sparse import coo_matrix, csr_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import lsqr
    n = len(profs); s0g = np.arange(0, mp.L, P['step'])
    good0 = st['conf'] > 0.7
    a = np.full(n, float(np.median(st['a'][good0])) if good0.sum() >= 15 else 1.0)
    pair = {}
    for i in range(n):
        for (ta, j, tb, sim) in links[i]:
            o = a[i] * np.interp(ta, profs[i]['t'], profs[i]['d']) - a[j] * np.interp(tb, profs[j]['t'], profs[j]['d'])
            key, val = ((i, j), o) if i < j else ((j, i), -o)
            pair.setdefault(key, []).append(val)
    E = []
    for (i, j), v in pair.items():
        v = np.array(v); med = np.median(v); inl = np.abs(v - med) < 12.0
        if inl.sum() >= 2:
            E.append((i, j, float(v[inl].mean()), float(inl.sum())))
    if not E:
        return st, np.zeros(n, int) - 1
    E = np.array(E); ei = E[:, 0].astype(int); ej = E[:, 1].astype(int); eo = E[:, 2]; ew = np.sqrt(E[:, 3])
    for it in range(4):
        G = csr_matrix((np.ones(len(ei)), (ei, ej)), shape=(n, n))
        nc, comp = connected_components(G, directed=False)
        m = len(ei)
        A = coo_matrix((np.r_[ew, -ew], (np.r_[np.arange(m), np.arange(m)], np.r_[ej, ei])), shape=(m, n)).tocsr()
        x = lsqr(A, ew * eo, atol=1e-8, btol=1e-8, iter_lim=2000)[0]
        r = (x[ej] - x[ei]) - eo
        if it == 3:
            break
        keep = np.abs(r) < max(15.0, 3 * 1.48 * np.median(np.abs(r)))
        if keep.all():
            break
        ei, ej, eo, ew = ei[keep], ej[keep], eo[keep], ew[keep]
    s0 = st['s0'].copy(); conf = st['conf'].copy(); an = st['a'].copy()
    cmin = [c.min(0).astype(np.float64) for c in C]
    sizes = np.bincount(comp, minlength=nc); moved = 0
    for cidx in np.flatnonzero(sizes >= 3):
        mem = np.flatnonzero(comp == cidx)
        rel0 = x[mem] - x[mem].min()
        best = None
        for kap in (np.arange(P.get("kap_lo", 0.74), P.get("kap_hi", 1.30) + 1e-6, 0.005) if len(mem) >= 8 else [1.0]):
            rel = kap * rel0
            ext = rel + np.array([a[i] * kap * profs[i]['ell'] for i in mem])
            hi = mp.L + P['slack'] - ext.max()
            if hi <= 0:
                continue
            sh = np.arange(0, hi, P['step'])
            tot = np.zeros(len(sh))
            for i, ri in zip(mem, rel):
                tot += np.minimum(np.interp(sh + ri, s0g, cmin[i], right=P['cap'] * 2), P['cap'])
            j = int(np.argmin(tot))
            if best is None or tot[j] < best[0]:
                best = (float(tot[j]), kap, sh, tot, j)
        if best is None:
            continue
        _, kap, sh, tot, j = best
        rel = kap * rel0
        far = np.abs(sh - sh[j]) > 40
        marg = (tot[far].min() - tot[j]) if far.any() else 50.0
        if verbose and len(mem) >= 30:
            print(f'  [global] chain of {len(mem)} clips: stretch {kap:.3f}, shift {sh[j]:.0f} m, span {rel.max():.0f} m, margin {marg:.1f}')
        cc = 1 - np.exp(-0.5 * max(marg, 0) / np.sqrt(len(mem)))
        if cc < 0.5:
            continue
        for i, ri in zip(mem, rel):
            new = sh[j] + ri
            jj = int(np.clip(round(new / P['step']), 0, len(s0g) - 1))
            lo, hi2 = max(0, jj - P.get('snap', 6)), min(len(s0g), jj + P.get('snap', 6) + 1)
            sub = C[i][:, lo:hi2]
            if np.isfinite(sub).any():
                k, q = np.unravel_index(np.argmin(sub), sub.shape)
                moved += abs(s0g[lo + q] - s0[i]) > 25
                s0[i] = s0g[lo + q]; an[i] = sc[k]; conf[i] = max(cc, 0.3)
    if verbose:
        print(f'  [global] {len(ei)} consistent pairs, {int((sizes >= 3).sum())} chains (largest {int(sizes.max())}), '
              f'{int(moved)} clips moved by more than 25 m')
    return dict(s0=s0, a=an, conf=conf), comp


def polish(pr, mp, s0, a, link_i, profs, S0, A_, w_nb, pri):
    aa = np.round(a + np.arange(-0.025, 0.0251, 0.005), 4); ss = s0 + np.arange(-8, 8.01, 0.5)
    F = unary(pr, mp, aa, ss, pri).astype(np.float64) / P['temp']
    if link_i:
        di = np.array([np.interp(l[0], pr['t'], pr['d']) for l in link_i])
        tgt = np.array([_pos(profs[l[1]], S0[l[1]], A_[l[1]], l[2]) for l in link_i])
        w = np.array([w_nb[l[1]] for l in link_i]); w = w * min(1.0, 12.0 / max(w.sum(), 1e-9))
        for k, ak in enumerate(aa):
            r = (ss[None, :] + ak * di[:, None] - tgt[:, None]) / P['sig_l']
            F[k] += (w[:, None] * np.minimum(r * r, P['tau'] ** 2)).sum(0)
    if not np.isfinite(F).any():
        return s0, a
    k, j = np.unravel_index(np.argmin(F), F.shape)
    return float(ss[j]), float(aa[k])


def solve_circuit(ids, profs, mp, xm=None, do_refine=True, verbose=True):
    s0g = np.arange(0, mp.L, P['step'])
    pri = prior(); sc = P['scales']
    for it in range(2):
        C = [unary(pr, mp, sc, None, pri) for pr in profs]
        bk = [best_of(c, s0g) for c in C]
        s0 = np.array([s0g[b[1]] for b in bk]); a = np.array([sc[b[0]] for b in bk])
        conf = np.array([1 - np.exp(-0.5 * max(b[3], 0)) for b in bk])
        good = conf > 0.7
        if it == 1 or P['adapt'] == 'off' or good.sum() < 15:
            break
        fit = np.array([unary(pr, mp, [a[i]], [s0[i]], pri, want_params=True)[1][0, 0] for i, pr in enumerate(profs) if good[i]])
        mad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
        a0n = float(np.clip(np.median(a[good]), 0.85, 1.15)); g0n = float(np.clip(np.median(fit[:, 0]), 0.85, 1.15))
        if P['adapt'] == 'center':
            if abs(a0n - 1) < 0.01 and abs(g0n - 1) < 0.01:
                break
            new = prior(a0=a0n, g0=g0n)
        else:
            new = prior(a0=a0n, g0=g0n, sig_a=float(np.clip(1.3 * mad(a[good]), 0.03, 0.15)),
                        sig_g=float(np.clip(1.3 * mad(fit[:, 0]), 0.04, 0.20)),
                        sig_h=float(np.clip(1.2 * np.median(fit[:, 3]), 2.0, 12.0)))
            sc = np.round(np.arange(max(0.6, a0n - 3 * new['sig_a']), min(1.4, a0n + 3 * new['sig_a']) + 1e-6, 0.025), 4)
        if verbose:
            print(f'  [{mp.name}] {int(good.sum())}/{len(profs)} confident clips -> speed scale {new["a0"]:.3f}, yaw gain {new["g0"]:.3f}, '
                  f'heading residual {np.median(fit[:, 3]):.1f} deg, scale spread {mad(a[good]):.3f}')
        pri = new
    st = dict(s0=s0, a=a, conf=conf)
    out = pd.DataFrame(dict(clip_id=ids, s0u=s0, au=a, confu=conf))
    links = [[] for _ in ids]
    if do_refine and xm is not None and len(xm):
        links = _prep_links(list(ids), xm)
        if P['global_init']:
            st, _ = global_align(profs, mp, C, st, links, sc, verbose)
        if not P['global_init'] or P.get('refine_after_global', True):
            st = refine(profs, mp, C, st, links, sc, verbose)
    w_nb = np.clip(st['conf'], 0.3, 1.0)
    nol = [polish(pr, mp, s0[i], a[i], [], profs, s0, a, w_nb, pri) for i, pr in enumerate(profs)]
    out['s0n'] = [f[0] for f in nol]; out['an'] = [f[1] for f in nol]
    fin = [polish(pr, mp, st['s0'][i], st['a'][i], links[i], profs, st['s0'], st['a'], w_nb, pri) for i, pr in enumerate(profs)]
    out['s0'] = [f[0] for f in fin]; out['a'] = [f[1] for f in fin]; out['conf'] = st['conf']
    gb = [unary(pr, mp, [out.a[i]], [out.s0[i]], pri, want_params=True)[1][0, 0] for i, pr in enumerate(profs)]
    out['g'] = [float(x[0]) if np.isfinite(x[0]) and x[0] != 0 else pri['g0'] for x in gb]
    out['b'] = [float(x[1]) for x in gb]
    out['ell'] = [pr['ell'] for pr in profs]
    return out


def six_points(pr, mp, s0, a, g, b, mode=None):
    mode = mode or P['path_mode']
    tq = PCT * pr['T']
    if mode == 'map':
        return mp.xy(s0 + a * np.interp(tq, pr['t'], pr['d']))
    if mode == 'ego':
        xy = integrate(pr['t'], pr['speed'], pr['yaw'])
    else:
        yaw = g * pr['yaw'] + b / max(pr['T'], 1e-6)
        xy = integrate(pr['t'], a * pr['speed'], yaw)
    return np.stack([np.interp(tq, pr['t'], xy[:, 0]), np.interp(tq, pr['t'], xy[:, 1])], -1)


def _retr_fields(retr):
    g = lambda *ks: next((retr[k] for k in ks if k in retr), None)
    ids = np.asarray(g('val_clip_ids', 'clip_ids', 'clip_id')).astype(str)
    xm = None
    if 'xm_q' in retr and len(retr['xm_q']):
        q = np.asarray(retr['xm_q']).astype(int); qc = np.asarray(retr['q_clip']).astype(int)[q]
        qt = np.asarray(retr['q_t'], float)[q]
        pc = np.asarray(retr['xm_clip']).astype(int); pt = np.asarray(retr['xm_t'], float); ps = np.asarray(retr['xm_sim'], float)
        K = pc.shape[1]; ok = (pc >= 0).ravel()
        xm = pd.DataFrame(dict(a=ids[np.repeat(qc, K)[ok]], ta=np.repeat(qt, K)[ok], b=ids[pc.ravel()[ok]],
                               tb=pt.ravel()[ok], sim=ps.ravel()[ok]))
    elif 'xmatch' in retr and np.size(retr['xmatch']):
        x = np.asarray(retr['xmatch']); xm = pd.DataFrame(dict(a=x[:, 0], ta=x[:, 1], b=x[:, 2], tb=x[:, 3], sim=x[:, 4]))
    elif 'xmatch_a' in retr and len(retr['xmatch_a']):
        xm = pd.DataFrame(dict(a=np.asarray(retr['xmatch_a']), ta=np.asarray(retr['xmatch_ta']), b=np.asarray(retr['xmatch_b']),
                               tb=np.asarray(retr['xmatch_tb']),
                               sim=np.asarray(retr['xmatch_sim']) if 'xmatch_sim' in retr else 1.0))
    if xm is not None and len(xm):
        for c in 'ab':
            if np.issubdtype(np.asarray(xm[c]).dtype, np.number) or str(xm[c].iloc[0]).isdigit():
                xm[c] = ids[np.asarray(xm[c]).astype(float).astype(int)]
            xm[c] = xm[c].astype(str)
        for c in ['ta', 'tb', 'sim']:
            xm[c] = xm[c].astype(float)
        if P.get('min_sim') is not None:
            xm = xm[xm.sim >= P['min_sim']]
    thr = float(retr['seen_thr']) if 'seen_thr' in retr else None
    return ids, np.asarray(g('clip_emb'), dtype=np.float32), np.asarray(g('seen_score'), float), xm, thr


def predict_unseen(ego, retr, maps=None, candidates=None, k=3, thr=None, labels=None, do_refine=True, path_mode=None,
                   verbose=True, return_debug=False, n_pick=None, assign='graph', route_ids=None):
    maps = maps or load_maps()
    candidates = candidates or UNSEEN_MAPS
    ids, emb, seen, xm, file_thr = _retr_fields(retr)
    if labels is None:
        if thr is None and file_thr is not None:
            if verbose:
                route(seen, None, True)
            thr = file_thr
        mask, rinfo = route(seen, thr, verbose)
        if route_ids is not None:
            mask = np.isin(ids, np.array(sorted(route_ids)))
            rinfo = dict(n_unseen=int(mask.sum()), n=len(ids), source='route_ids')
        uid = ids[mask]
        lab = cluster(emb[mask], k)
    else:
        uid = np.array([c for c in ids if c in labels]); lab = np.array([labels[c] for c in uid]); rinfo = {}
    missing = [c for c in uid if c not in ego]
    if missing and verbose:
        print(f'[unseen] {len(missing)} routed clips have no ego-motion; they get a straight line on their cluster map')
    have = np.array([c in ego for c in uid])
    profs = {c: profile(*ego[c]) for c in uid[have]}
    s0g = {m: np.arange(0, maps[m].L, P['step']) for m in candidates}
    evid = np.full((len(uid), len(candidates)), P['cap'])
    for i, c in enumerate(uid):
        if have[i]:
            evid[i] = [float(unary(profs[c], maps[m]).min()) for m in candidates]
    if assign == 'graph' and labels is None:
        lab, _ = graph_assign(uid, evid, xm, verbose=verbose)
        if n_pick and n_pick < len(candidates):
            keep = np.argsort(-np.bincount(lab, minlength=len(candidates)))[:n_pick]
            ev2 = np.full_like(evid, P['cap'] * 10); ev2[:, keep] = evid[:, keep]
            lab, _ = graph_assign(uid, ev2, xm, verbose=verbose)
        amap = {c: candidates[c] for c in np.unique(lab)}
        rep = pd.DataFrame([dict(cluster=int(c), n=int((lab == c).sum()), map=candidates[c], margin=9.9,
                                 clip_vote_share=float((evid[lab == c].argmin(1) == c).mean())) for c in np.unique(lab)])
        if verbose:
            print(rep.round(3).to_string(index=False))
    else:
        amap, rep = assign_maps(evid, lab, candidates, n_pick=min(n_pick or 3, len(candidates)), verbose=verbose)
    rows = []
    for cl in np.unique(lab):
        mp = maps[amap[cl]]
        cid = [c for c, l, h in zip(uid, lab, have) if l == cl and h]
        sol = solve_circuit(cid, [profs[c] for c in cid], mp, xm, do_refine, verbose) if cid else pd.DataFrame()
        for r in sol.itertuples():
            pr = profs[r.clip_id]
            fs = float(np.clip(r.s0 / mp.L, 0, 1)); fe = float(np.clip((r.s0 + r.a * pr['ell']) / mp.L, 0, 1))
            if fe <= fs:
                fe = min(1.0, fs + 1e-4); fs = min(fs, fe - 1e-4)
            pts = six_points(pr, mp, r.s0, r.a, r.g, r.b, path_mode)
            d = dict(clip_id=r.clip_id, track=mp.name, fraction_start=fs, fraction_end=fe, conf=float(r.conf),
                     s0u=r.s0u, au=r.au, s0n=r.s0n, an=r.an, s0=r.s0, a=r.a, g=r.g, b=r.b, ell=r.ell, cluster=int(cl))
            d.update(dict(zip(XY, pts.ravel())))
            rows.append(d)
        for c in [c for c, l, h in zip(uid, lab, have) if l == cl and not h]:
            d = dict(clip_id=c, track=mp.name, fraction_start=0.4, fraction_end=0.5, conf=0.0, cluster=int(cl))
            d.update(dict(zip(XY, np.stack([np.arange(6.0), np.zeros(6)], -1).ravel())))
            rows.append(d)
    df = pd.DataFrame(rows)
    core = df[['clip_id', 'track', 'fraction_start', 'fraction_end'] + XY + ['conf']]
    return (core, dict(full=df, route=rinfo, assign=rep, evid=evid, uid=uid, labels=lab)) if return_debug else core


if __name__ == '__main__':
    sys.path.insert(0, HERE)
    from ego_io import load_ego
    ego = load_ego(sys.argv[1]); retr = dict(np.load(sys.argv[2], allow_pickle=True))
    pred, dbg = predict_unseen(ego, retr, return_debug=True)
    pred.to_csv(sys.argv[3], index=False)
    print(pred.track.value_counts().to_string()); print('mean conf', pred.conf.mean().round(3))
