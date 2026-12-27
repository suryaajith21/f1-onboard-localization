import argparse, os, sys, unicodedata
import numpy as np, pandas as pd
from scipy.sparse import coo_matrix, csr_matrix, vstack
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import lsqr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import unseen
from ego_io import load_ego
from scorer import fit_similarity

nfc = lambda s: unicodedata.normalize('NFC', str(s))
CAND = ['2025_dutch', '2025_miami', nfc('2025_são_paulo')]
XY = [f'{a}{i}' for i in range(1, 7) for a in 'xy']
PCT = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
Q = dict(min_sim=0.90, pair_tol=20.0, pair_min=2, sig_u=0.08, sig_r=3.0, huber=6.0, irls=4,
         bin=2.0, smooth=5, grid=4.0, k_lo=0.78, k_hi=1.32, k_step=0.01, g_lo=0.62, g_hi=1.42, shift_step=2.0,
         min_span=150.0, min_turn=25.0, vmin=5.0, c0=0.3, win=25, gains=(0.8, 1.0, 1.25, 1.6, 2.0),
         mode='auto', elastic=True, dp=8.0, lam=40.0, start_win=150.0, k_prior=0.0, g_prior=0.0, k_center=1.0, blend=0.45, k1s=(0.0,), k1_pen=1.0, head_win=35.0)


def load_links(retr, xmatch=None):
    z = xmatch if xmatch is not None else retr
    ids = np.asarray(z['val_clip_ids']).astype(str)
    q = np.asarray(z['xm_q']).astype(int)
    qc = np.asarray(z['q_clip']).astype(int)[q]; qt = np.asarray(z['q_t'], float)[q]
    pc = np.asarray(z['xm_clip']).astype(int); pt = np.asarray(z['xm_t'], float); ps = np.asarray(z['xm_sim'], float)
    K = pc.shape[1]; ok = (pc >= 0).ravel()
    return pd.DataFrame(dict(a=ids[np.repeat(qc, K)[ok]], ta=np.repeat(qt, K)[ok], b=ids[pc.ravel()[ok]],
                             tb=pt.ravel()[ok], sim=ps.ravel()[ok]))


def clip_table(ego, clips, durations=None):
    out = {}
    for c in clips:
        t, v, w = ego[c]
        t = np.asarray(t, float); v = np.asarray(v, float); w = np.asarray(w, float)
        T = float(durations[c]) if durations is not None and c in durations and np.isfinite(durations[c]) else float(t[-1])
        if T > t[-1] + 1e-6:
            t = np.r_[t, T]; v = np.r_[v, v[-1]]; w = np.r_[w, w[-1]]
        dt = np.diff(t)
        d = np.r_[0, np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)]
        th = np.r_[0, np.cumsum(0.5 * (w[1:] + w[:-1]) * dt)]
        out[c] = dict(t=t, v=v, w=w, d=d, th=th, T=T, ell=float(np.interp(T, t, d)))
    return out


def build_chains(clips, tab, xm, verbose=True):
    idx = {c: i for i, c in enumerate(clips)}; n = len(clips)
    g = xm[xm.a.isin(idx) & xm.b.isin(idx) & (xm.a != xm.b) & (xm.sim >= Q['min_sim'])]
    ia = g.a.map(idx).values; ib = g.b.map(idx).values
    da = np.array([np.interp(t, tab[c]['t'], tab[c]['d']) for c, t in zip(g.a.values, g.ta.values)])
    db = np.array([np.interp(t, tab[c]['t'], tab[c]['d']) for c, t in zip(g.b.values, g.tb.values)])
    sw = ia > ib
    i = np.where(sw, ib, ia); j = np.where(sw, ia, ib)
    di = np.where(sw, db, da); dj = np.where(sw, da, db)
    L = pd.DataFrame(dict(i=i, j=j, di=di, dj=dj, o=di - dj, sim=g.sim.values))
    med = L.groupby(['i', 'j']).o.transform('median')
    L['inl'] = (L.o - med).abs() < Q['pair_tol']
    cnt = L.groupby(['i', 'j']).inl.transform('sum')
    L = L[L.inl & (cnt >= Q['pair_min'])].reset_index(drop=True)
    G = csr_matrix((np.ones(len(L)), (L.i.values, L.j.values)), shape=(n, n))
    nc, comp = connected_components(G, directed=False)
    x = np.zeros(n); s = np.ones(n); res = np.zeros(len(L))
    sizes = np.bincount(comp, minlength=nc)
    cl = comp[L.i.values]
    lam = (Q['sig_r'] / Q['sig_u']) ** 2
    for c in np.flatnonzero(sizes >= 2):
        mem = np.flatnonzero(comp == c); loc = np.full(n, -1); loc[mem] = np.arange(len(mem)); m_ = len(mem)
        rows = np.flatnonzero(cl == c)
        li = loc[L.i.values[rows]]; lj = loc[L.j.values[rows]]
        di_ = L.di.values[rows]; dj_ = L.dj.values[rows]
        wr = np.ones(len(rows)); r_ = np.arange(len(rows))
        for it in range(Q['irls']):
            sq = np.sqrt(wr)
            A = coo_matrix((np.r_[sq, -sq, sq * di_, -sq * dj_],
                            (np.r_[r_, r_, r_, r_], np.r_[li, lj, m_ + li, m_ + lj])), shape=(len(rows), 2 * m_))
            R = coo_matrix((np.full(m_, np.sqrt(lam)), (np.arange(m_), m_ + np.arange(m_))), shape=(m_, 2 * m_))
            Gz = coo_matrix((np.full(m_, 30.0 * np.sqrt(len(rows)) / m_), (np.zeros(m_, int), m_ + np.arange(m_))), shape=(1, 2 * m_))
            sol = lsqr(vstack([A, R, Gz]).tocsr(), np.r_[sq * (dj_ - di_), np.zeros(m_ + 1)], atol=1e-9, btol=1e-9, iter_lim=4000)[0]
            xs = sol[:m_]; us = sol[m_:]
            r = xs[li] - xs[lj] + (1 + us[li]) * di_ - (1 + us[lj]) * dj_
            wr = 1.0 / (1.0 + (r / Q['huber']) ** 2)
        x[mem] = xs - xs.min(); s[mem] = np.clip(1 + us, 0.6, 1.6); res[rows] = r
    L['res'] = res; L['comp'] = cl
    comp_out = np.where(sizes[comp] >= 2, comp, -1)
    if verbose:
        big = np.sort(sizes)[::-1][:12]
        print(f'[chains] {n} clips, {len(L)} consistent links, {int((sizes >= 2).sum())} chains, sizes {big.tolist()}, '
              f'unchained {int((comp_out < 0).sum())}; link residual median {np.median(np.abs(res)):.1f} m, '
              f'p90 {np.quantile(np.abs(res), 0.9):.1f} m; clip scale sd {s[comp_out >= 0].std():.3f}')
    return x, s, comp_out, L


def consensus(mem, clips, tab, x, s):
    P_, C_, V_ = [], [], []
    for i in mem:
        tb = tab[clips[i]]
        v = np.maximum(s[i] * tb['v'], Q['vmin'])
        P_.append(x[i] + s[i] * tb['d']); C_.append(tb['w'] / v); V_.append(v)
    p = np.concatenate(P_); c = np.concatenate(C_); v = np.concatenate(V_)
    lo = p.min(); hi = p.max(); nb = max(2, int(np.ceil((hi - lo) / Q['bin'])))
    b = np.clip(((p - lo) / Q['bin']).astype(int), 0, nb - 1)
    gb = pd.DataFrame(dict(b=b, c=c, v=v)).groupby('b')
    ar = np.arange(nb)
    cm = gb.c.median().reindex(ar).interpolate(limit_direction='both').values
    vm = gb.v.median().reindex(ar).interpolate(limit_direction='both').values
    cnt = gb.size().reindex(ar).fillna(0).values
    if Q['smooth'] > 1:
        k = np.ones(Q['smooth']) / Q['smooth']
        cm = np.convolve(np.pad(cm, Q['smooth'] // 2, mode='edge'), k, mode='valid')[:nb]
    grid = lo + (ar + 0.5) * Q['bin']
    H = np.cumsum(cm) * Q['bin']
    vs = np.convolve(np.pad(vm, 12, mode='edge'), np.ones(25) / 25, mode='valid')[:nb]
    return dict(p=grid, curv=cm, H=H - H[0], v=vm, vrel=(vs - np.median(vs)) / np.median(vs), cnt=cnt, lo=lo, hi=hi)


_MF = {}


def map_feat(mp):
    key = (mp.name, Q['win'], Q['c0'])
    if key not in _MF:
        sg = np.arange(0, int(mp.L) + 1.0)
        h = mp.head(sg); k = np.ones(Q['win']) / Q['win']
        hs = np.convolve(np.pad(h, Q['win'] // 2, mode='edge'), k, mode='valid')
        cur = np.gradient(hs)
        _MF[key] = dict(Hs=hs, F=np.cumsum(np.tanh(cur / Q['c0'])) * Q['c0'], cur=cur)
    return _MF[key]


_HW = {}


def map_head_s(mp, win):
    key = (mp.name, int(win))
    if key not in _HW:
        sg = np.arange(0, int(mp.L) + 1.0); h = mp.head(sg)
        if win > 1:
            k = np.ones(int(win)) / int(win)
            h = np.convolve(np.pad(h, int(win) // 2, mode='edge'), k, mode='valid')[:len(sg)]
        _HW[key] = h
    return _HW[key]


def warp(cons, k1):
    w = np.clip(1.0 + k1 * cons['vrel'], 0.5, 2.0)
    return np.r_[0.0, np.cumsum(w[:-1]) * Q['bin']]


def phi_rigid(cons, rig):
    base = warp(cons, rig.get('k1', 0.0)); g = cons['p'] - cons['lo']
    return lambda p: rig['shift'] + rig['k'] * np.interp(np.asarray(p) - cons['lo'], g, base)


def match_head(cons, mp, k1s=(0.0,)):
    best = None
    for k1 in k1s:
        b = _match_head(cons, mp, k1)
        if best is None or b['eff'] + Q['k1_pen'] * abs(k1) < best['eff'] + Q['k1_pen'] * abs(best['k1']):
            best = b
    return best


def _match_head(cons, mp, k1):
    step = max(1, int(round(Q['grid'] / Q['bin'])))
    p = warp(cons, k1)[::step]; H = cons['H'][::step]; span = float(p[-1])
    Hc = H - H.mean(); vH = float((Hc ** 2).sum()); best = None
    Hw = map_head_s(mp, Q['head_win'])
    for k in np.arange(Q['k_lo'], Q['k_hi'] + 1e-9, Q['k_step']):
        hi = mp.L + 15.0 - k * span
        if hi <= 0:
            continue
        sh = np.arange(0, hi, Q['shift_step'])
        Y = Hw[np.clip(np.rint(sh[:, None] + k * p[None, :]).astype(int), 0, len(Hw) - 1)]; Yc = Y - Y.mean(1, keepdims=True)
        gam = np.clip((Yc @ Hc) / max(vH, 1e-9), Q['g_lo'], Q['g_hi'])
        rms = np.sqrt(((Yc - gam[:, None] * Hc[None, :]) ** 2).mean(1))
        eff = np.sqrt(rms ** 2 + (Q['k_prior'] * (k - Q['k_center'])) ** 2 + (Q['g_prior'] * (gam - 1.0)) ** 2)
        j = int(np.argmin(eff))
        if best is None or eff[j] < best['eff']:
            far = np.abs(sh - sh[j]) > 60
            best = dict(rms=float(rms[j]), eff=float(eff[j]), k=float(k), shift=float(sh[j]), gain=float(gam[j]),
                        rms2=float(rms[far].min()) if far.any() else np.inf, k1=float(k1))
    return best or dict(rms=np.inf, eff=np.inf, k=1.0, shift=0.0, gain=1.0, rms2=np.inf, k1=float(k1))


def chain_sat(cons, k, gain):
    return np.cumsum(np.tanh(gain * cons['curv'] / (k * Q['c0']))) * Q['c0'] * k * Q['bin']


def match_sat(cons, mp):
    F = map_feat(mp)['F']; step = max(1, int(round(Q['grid'] / Q['bin'])))
    p = cons['p'][::step] - cons['lo']; span = cons['hi'] - cons['lo']; best = None
    for g in Q['gains']:
        for k in np.arange(Q['k_lo'], Q['k_hi'] + 1e-9, Q['k_step']):
            hi = mp.L + 15.0 - k * span
            if hi <= 0:
                continue
            Hc = chain_sat(cons, k, g)[::step]; Hc = Hc - Hc.mean()
            sh = np.arange(0, hi, Q['shift_step'])
            idx = np.clip(np.rint(sh[:, None] + k * p[None, :]).astype(int), 0, len(F) - 1)
            Y = F[idx]; Yc = Y - Y.mean(1, keepdims=True)
            rms = np.sqrt(((Yc - Hc[None, :]) ** 2).mean(1)); j = int(np.argmin(rms))
            eff = float(np.sqrt(rms[j] ** 2 + (0.25 * Q['k_prior'] * (k - Q['k_center'])) ** 2))
            if best is None or eff < best['eff']:
                far = np.abs(sh - sh[j]) > 60
                best = dict(rms=float(rms[j]), eff=eff, k=float(k), shift=float(sh[j]), gain=float(g),
                            rms2=float(rms[far].min()) if far.any() else np.inf)
    return best or dict(rms=np.inf, eff=np.inf, k=1.0, shift=0.0, gain=1.0, rms2=np.inf)


def dp_refine(cons, mp, rig, mode):
    mf = map_feat(mp); S = len(mf['F']); dp = Q['dp']; k0 = rig['k']
    lo, hi = cons['lo'], cons['hi']
    N = max(2, int(np.floor((hi - lo) / dp)))
    pn = np.arange(N + 1) * dp
    A = np.arange(max(1, int(round(dp * 0.6 * k0))), int(round(dp * 1.6 * k0)) + 1)
    cnt = np.interp(lo + pn, cons['p'], cons['cnt'])
    w = np.minimum(np.sqrt(np.maximum(0.5 * (cnt[1:] + cnt[:-1]), 0.0)), 4.0) / 4.0 + 0.05
    base = warp(cons, rig.get('k1', 0.0)); wn = np.diff(np.interp(pn, cons['p'] - lo, base)) / dp
    nb = int(round(dp / Q['bin']))
    cur = cons['curv'][:N * nb].reshape(N, nb) if len(cons['curv']) >= N * nb else \
        np.pad(cons['curv'], (0, N * nb - len(cons['curv'])), mode='edge').reshape(N, nb)
    if mode == 'sat':
        M = mf['F']
        inc = np.stack([(np.tanh(rig['gain'] * cur * dp / (a * Q['c0'])) * Q['c0'] * (a / dp) * Q['bin']).sum(1) for a in A], 1)
    else:
        M = mf['Hs']
        inc = np.repeat((rig['gain'] * cur * Q['bin']).sum(1)[:, None], len(A), 1)
    D = np.full(S, 1e9)
    a0, a1 = int(max(0, rig['shift'] - Q['start_win'])), int(min(S, rig['shift'] + Q['start_win'] + 1))
    D[a0:a1] = 0.0
    back = np.zeros((N, S), np.int8)
    for n in range(N):
        Dn = np.full(S, 1e12); bn = np.zeros(S, np.int8)
        for ai, a in enumerate(A):
            cand = D[:-a] + w[n] * (inc[n, ai] - (M[a:] - M[:-a])) ** 2 + Q['lam'] * (a / dp - k0 * wn[n]) ** 2
            better = cand < Dn[a:]
            Dn[a:][better] = cand[better]; bn[a:][better] = a
        D = Dn; back[n] = bn
    e = int(np.argmin(D)); cost = float(D[e]) / N
    sn = np.zeros(N + 1); sn[N] = e
    for n in range(N - 1, -1, -1):
        e -= int(back[n, e]); sn[n] = e
    return dict(cost=cost, p=lo + pn, s=sn)


def solve(clips, tab, xm, emb, maps, cands, verbose=True):
    from sklearn.linear_model import LogisticRegression
    n = len(clips); mode = Q['mode']
    x, s, comp, L = build_chains(clips, tab, xm, verbose)
    info = {}
    for c in [c for c in np.unique(comp) if c >= 0]:
        mem = np.flatnonzero(comp == c)
        cons = consensus(mem, clips, tab, x, s)
        rh = [match_head(cons, maps[m]) for m in cands]; rs = [match_sat(cons, maps[m]) for m in cands]
        eh = np.array([r['rms'] for r in rh]); es = np.array([r['rms'] for r in rs])
        span = cons['hi'] - cons['lo']; hr = float(cons['H'].max() - cons['H'].min())
        oh = np.argsort(eh); os_ = np.argsort(es)
        ratio_h = eh[oh[0]] / max(eh[oh[1]], 1e-6); ratio_s = es[os_[0]] / max(es[os_[1]], 1e-6)
        conf = (oh[0] == os_[0]) and min(ratio_h, ratio_s) < 0.5 and max(ratio_h, ratio_s) < 0.85 and \
            len(mem) >= 8 and span > 300 and hr > 60
        info[c] = dict(mem=mem, cons=cons, rh=rh, rs=rs, eh=eh, es=es, best=int(os_[0]), conf=bool(conf), span=span, hr=hr)
    lab = np.full(n, -1)
    for c, d in info.items():
        if d['conf']:
            lab[d['mem']] = d['best']
    P = None
    if emb is not None and len(set(lab[lab >= 0])) >= 2 and (lab >= 0).sum() >= 30:
        X = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
        clf = LogisticRegression(C=30, max_iter=3000).fit(X[lab >= 0], lab[lab >= 0])
        miss = [m for m in range(len(cands)) if m not in clf.classes_]
        P = np.full((n, len(cands)), 1.0 / len(cands))
        P[:, clf.classes_] = clf.predict_proba(X) * (1 - len(miss) / len(cands))
        P /= P.sum(1, keepdims=True)
    circ = np.full(n, -1)
    for c, d in info.items():
        wg = min(1.0, d['span'] / 600.0) * min(1.0, d['hr'] / 90.0)
        geo = -1.5 * wg * (((d['eh'] / max(d['eh'].min(), 1.0)) ** 2 - 1.0) + ((d['es'] / max(d['es'].min(), 0.5)) ** 2 - 1.0))
        if d['conf']:
            d['circ'] = d['best']
        elif P is not None:
            d['circ'] = int(np.argmax(np.log(P[d['mem']]).mean(0) * min(len(d['mem']), 20) / 4.0 + geo))
        else:
            d['circ'] = int(np.argmax(geo))
        circ[d['mem']] = d['circ']
    un = np.flatnonzero(comp < 0)
    if len(un):
        circ[un] = P[un].argmax(1) if P is not None else 0
    s_start = np.full(n, np.nan); s_end = np.full(n, np.nan); six = np.full((n, 6), np.nan)
    conf = np.zeros(n); kk = np.full(n, np.nan); gg = np.full(n, np.nan)
    rep = []
    for c, d in info.items():
        mp = maps[cands[d['circ']]]; cons = d['cons']
        mem = d['mem']
        rh_, rs_ = d['rh'][d['circ']], d['rs'][d['circ']]
        if mode == 'auto':
            mid = lambda r: r['shift'] + 0.5 * r['k'] * d['span']
            def badness(r, kind):
                edge = (r['k'] <= Q['k_lo'] + 0.011) or (r['k'] >= Q['k_hi'] - 0.011) or \
                    (kind == 'h' and (r['gain'] <= Q['g_lo'] + 0.01 or r['gain'] >= Q['g_hi'] - 0.01)) or \
                    (kind == 's' and r['gain'] >= max(Q['gains']) - 1e-9)
                return r['rms'] / max(r['rms2'], 1e-6) + (0.35 if edge else 0.0)
            if abs(mid(rh_) - mid(rs_)) < 80:
                use = 'head'
            else:
                use = 'head' if badness(rh_, 'h') <= badness(rs_, 's') else 'sat'
        else:
            use = mode
        d['use'] = use
        rig = rs_ if use == 'sat' else rh_
        if use == 'head' and len(Q['k1s']) > 1:
            r2 = match_head(cons, mp, Q['k1s'])
            if abs((r2['shift'] + 0.5 * r2['k'] * warp(cons, r2['k1'])[-1]) - (rig['shift'] + 0.5 * rig['k'] * d['span'])) < 60:
                rig = r2
        if not np.isfinite(rig['rms']):
            continue
        if Q['elastic'] and d['span'] > 120:
            el = dp_refine(cons, mp, rig, use)
            phi = lambda p, el=el: np.interp(p, el['p'], el['s'])
        else:
            phi = phi_rigid(cons, rig)
        ok = d['span'] >= Q['min_span'] and d['hr'] >= Q['min_turn']
        other = rh_ if use == 'sat' else rs_
        agree = abs(other['shift'] - rig['shift']) < 60
        for i in mem:
            tb = tab[clips[i]]
            s_start[i] = phi(x[i]); s_end[i] = phi(x[i] + s[i] * tb['ell'])
            six[i] = phi(x[i] + s[i] * np.interp(PCT * tb['T'], tb['t'], tb['d']))
            kk[i] = (s_end[i] - s_start[i]) / max(tb['ell'], 1.0); gg[i] = rig['gain']
            conf[i] = (1.0 if d['conf'] else 0.6) * (1.0 if ok else 0.3) * (1.0 if agree else 0.6)
        rep.append(dict(chain=int(c), n=len(mem), span=round(d['span']), circ=cands[d['circ']][5:], conf=d['conf'], use=use,
                        k=round(rig['k'], 2), gain=round(float(rig['gain']), 2), shift=round(rig['shift']),
                        rms=round(float(rig['rms']), 1), rms2=round(float(rig['rms2']), 1),
                        other_shift=round(other['shift']), sat=np.round(d['es'], 1).tolist(), head=np.round(d['eh'], 1).tolist()))
    rep = pd.DataFrame(rep).sort_values('n', ascending=False) if rep else pd.DataFrame()
    if verbose and len(rep):
        pd.set_option('display.width', 250)
        print(rep.head(45).to_string(index=False))
    weak = np.array([(comp[i] < 0) or (info[comp[i]]['span'] < Q['min_span']) or (info[comp[i]]['hr'] < Q['min_turn'])
                     or not np.isfinite(s_start[i]) for i in range(n)])
    for ci, m in enumerate(cands):
        mp = maps[m]
        good = (circ == ci) & ~weak & (conf > 0.3)
        a0 = float(np.clip(np.nanmedian(kk[good]), 0.8, 1.25)) if good.sum() >= 10 else 1.0
        g0 = float(np.clip(np.nanmedian(gg[good]), 0.7, 1.3)) if good.sum() >= 10 else 1.0
        pri = unseen.prior(a0=a0, g0=g0)
        sc = np.round(np.arange(a0 - 0.2, a0 + 0.2001, 0.025), 4)
        s0g = np.arange(0, mp.L, unseen.P['step'])
        for i in np.flatnonzero((circ == ci) & weak):
            tb = tab[clips[i]]
            pr = unseen.profile(tb['t'], tb['v'], tb['w'])
            C = unseen.unary(pr, mp, sc, None, pri)
            k_, j_, c_, marg = unseen.best_of(C, s0g)
            a = sc[k_]; st = s0g[j_]
            s_start[i] = st; s_end[i] = st + a * tb['ell']
            six[i] = st + a * np.interp(PCT * tb['T'], tb['t'], tb['d'])
            conf[i] = 0.2 * (1 - np.exp(-0.5 * max(marg, 0)))
        if verbose:
            print(f'[{m}] {int((circ == ci).sum())} clips, {int(((circ == ci) & weak).sum())} by own match; '
                  f'calibration scale {a0:.3f} gain {g0:.3f}')
    out = pd.DataFrame(dict(clip_id=clips, track=[cands[c] for c in circ], s_start=s_start, s_end=s_end, conf=conf,
                            chain=comp, weak=weak, x=x, scale=s))
    for k in range(6):
        out[f'q{k + 1}'] = six[:, k]
    ego6 = np.zeros((n, 6, 2))
    for i, c in enumerate(clips):
        tb = tab[c]; xy = unseen.integrate(tb['t'], tb['v'], tb['w']); tq = PCT * tb['T']
        ego6[i] = np.stack([np.interp(tq, tb['t'], xy[:, 0]), np.interp(tq, tb['t'], xy[:, 1])], -1)
    for k in range(6):
        out[f'ex{k + 1}'] = ego6[:, k, 0]; out[f'ey{k + 1}'] = ego6[:, k, 1]
    return out, rep


def to_submission(out, maps):
    rows = []
    for r in out.itertuples():
        mp = maps[r.track]
        a = float(np.clip(r.s_start, 0, mp.L)); b = float(np.clip(r.s_end, 0, mp.L))
        fs, fe = a / mp.L, b / mp.L
        if fe <= fs:
            fe = min(1.0, fs + 1e-4); fs = min(fs, fe - 1e-4)
        pts = mp.xy(np.array([getattr(r, f'q{k}') for k in range(1, 7)]))
        if Q['blend'] > 0 and hasattr(r, 'ex1'):
            e = np.array([[getattr(r, f'ex{k}'), getattr(r, f'ey{k}')] for k in range(1, 7)])
            if np.isfinite(e).all() and np.ptp(e, 0).max() > 1.0:
                w = 1 - Q['blend'] if r.conf >= 0.5 else 1 - min(1.0, Q['blend'] + 0.25)
                pts = w * pts + (1 - w) * fit_similarity(e, pts)
        d = dict(clip_id=r.clip_id, track=nfc(r.track), fraction_start=fs, fraction_end=fe)
        d.update(dict(zip(XY, pts.ravel()))); d['conf'] = float(r.conf)
        rows.append(d)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ego'); ap.add_argument('retr'); ap.add_argument('out')
    ap.add_argument('--route', required=True); ap.add_argument('--xmatch', default=None)
    ap.add_argument('--mode', default=Q['mode'], choices=['auto', 'sat', 'head']); ap.add_argument('--no-elastic', action='store_true')
    a = ap.parse_args()
    Q['mode'] = a.mode; Q['elastic'] = not a.no_elastic
    ego = load_ego(a.ego); retr = dict(np.load(a.retr, allow_pickle=True))
    xz = dict(np.load(a.xmatch, allow_pickle=True)) if a.xmatch else None
    route = open(a.route).read().split()
    durf = os.path.join(ROOT, 'data', 'meta', 'validation_durations.csv')
    dur = pd.read_csv(durf).set_index('clip_id').duration_s.to_dict() if os.path.exists(durf) else None
    clips = [c for c in route if c in ego]
    miss = [c for c in route if c not in ego]
    tab = clip_table(ego, clips, dur)
    xm = load_links(retr, xz)
    ids = np.asarray(retr['val_clip_ids']).astype(str); ix = {c: i for i, c in enumerate(ids)}
    emb = np.asarray(retr['clip_emb'], np.float32)[[ix[c] for c in clips]]
    maps = unseen.load_maps()
    out, rep = solve(clips, tab, xm, emb, maps, CAND)
    sub = to_submission(out, maps)
    if miss:
        print(f'{len(miss)} routed clips have no ego-motion: placeholder on {CAND[2]}')
        ph = pd.DataFrame(dict(clip_id=miss, track=CAND[2], fraction_start=0.4, fraction_end=0.5, conf=0.0))
        for k in range(1, 7):
            ph[f'x{k}'] = float(k); ph[f'y{k}'] = 0.0
        sub = pd.concat([sub, ph], ignore_index=True)
    sub[['clip_id', 'track', 'fraction_start', 'fraction_end'] + XY + ['conf']].to_csv(a.out, index=False)
    out.to_parquet(a.out.replace('.csv', '_full.parquet'))
    print(sub.track.value_counts().to_string())


if __name__ == '__main__':
    main()
