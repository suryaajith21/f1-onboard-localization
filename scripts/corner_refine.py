import numpy as np, pandas as pd
import unseen_chain as U2

R = dict(thr=0.12, win=20.0, mint_chain=18.0, mint_map=25.0, map_blur=35.0, tol=160.0, ratio=(0.45, 1.35), edge=12.0,
         extrap='ratio', max_ratio=(0.8, 1.3), w=1.0, min_n=5, merge=True, merge_pad=25.0, merge_ratio=(0.8, 1.25))


def corners(p, H, thr, win, mint, edge=None):
    g = np.arange(p[0], p[-1], 2.0)
    if len(g) < 10:
        return []
    h = np.interp(g, p, H); w = max(1, int(win / 4))
    hs = np.convolve(np.pad(h, w, mode='edge'), np.ones(2 * w + 1) / (2 * w + 1), mode='valid'); c = np.gradient(hs, 2.0)
    out = []; i = 0; n = len(g)
    while i < n:
        if abs(c[i]) > thr:
            j = i
            while j < n and abs(c[j]) > thr and np.sign(c[j]) == np.sign(c[i]):
                j += 1
            j1 = min(j, n - 1); t = hs[j1] - hs[i]
            if abs(t) >= mint and not (edge is not None and (g[i] - g[0] < edge or g[-1] - g[j1] < edge)):
                seg = np.abs(hs[i:j1 + 1] - hs[i]); k = int(np.searchsorted(seg, 0.5 * abs(t)))
                out.append((float(g[min(i + k, n - 1)]), float(t), float(g[i]), float(g[j1])))
            i = j
        else:
            i += 1
    return out


_MC = {}
LM = {}


def map_corners(mp):
    key = (mp.name, R['map_blur'], R['thr'], R['win'], R['mint_map'])
    if key not in _MC:
        sg = np.arange(0, mp.L, 1.0); h = mp.head(sg); b = int(R['map_blur'])
        if b > 1:
            h = np.convolve(np.pad(h, b // 2, mode='edge'), np.ones(b) / b, mode='valid')[:len(sg)]
        _MC[key] = corners(sg, h, R['thr'], R['win'], R['mint_map'])
    return _MC[key]


_MH = {}


def map_heading(mp):
    key = (mp.name, R['map_blur'])
    if key not in _MH:
        sg = np.arange(0, mp.L, 1.0); h = mp.head(sg); b = int(R['map_blur'])
        _MH[key] = np.convolve(np.pad(h, b // 2, mode='edge'), np.ones(b) / b, mode='valid')[:len(sg)] if b > 1 else h
    return _MH[key]


def merged(mp, mc_full, run, sign):
    ins = [v for v in mc_full if np.sign(v[1]) == sign and run[0] - R['merge_pad'] <= v[0] <= run[1] + R['merge_pad']]
    if len(ins) < 2:
        return None
    hs = map_heading(mp); r0 = int(min(v[2] for v in ins)); r1 = int(min(max(v[3] for v in ins), len(hs) - 1)); tot = hs[r1] - hs[r0]
    half = r0 + int(np.argmin(np.abs((hs[r0:r1 + 1] - hs[r0]) - 0.5 * tot)))
    return float(half), float(tot), [v[0] for v in ins]


def match(ch, mc):
    n, M = len(ch), len(mc); tol = R['tol']; lo, hi = R['ratio']
    sc = np.full((n, M), -np.inf)
    for i, (a, t) in enumerate(ch):
        for j, (m, tm) in enumerate(mc):
            if np.sign(t) == np.sign(tm) and abs(a - m) < tol and lo <= abs(t) / abs(tm) <= hi:
                sc[i, j] = 1.0 - abs(a - m) / tol + 0.3 * (1.0 - abs(np.log(abs(t) / abs(tm))))
    D = np.zeros((n + 1, M + 1)); B = np.zeros((n + 1, M + 1), int)
    for i in range(1, n + 1):
        for j in range(1, M + 1):
            best = D[i - 1, j]; b = 1
            if D[i, j - 1] > best:
                best = D[i, j - 1]; b = 2
            if np.isfinite(sc[i - 1, j - 1]) and D[i - 1, j - 1] + sc[i - 1, j - 1] > best:
                best = D[i - 1, j - 1] + sc[i - 1, j - 1]; b = 3
            D[i, j] = best; B[i, j] = b
    i, j = n, M; pairs = []
    while i > 0 and j > 0:
        if B[i, j] == 3:
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif B[i, j] == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def chain_phi(g, tab):
    ell = np.array([tab[c]['ell'] for c in g.clip_id])
    P = np.r_[g.x.values, g.x.values + g.scale.values * ell]; S = np.r_[g.s_start.values, g.s_end.values]
    o = np.argsort(P); P = P[o]; S = np.maximum.accumulate(S[o])
    return lambda p: np.interp(p, P, S)


def refine(out, tab, maps, verbose=False):
    out = out.copy(); clips = out.clip_id.tolist(); rep = []; LM.clear()
    x = out.x.values; s = out.scale.values
    cols = ['s_start', 's_end'] + [f'q{k}' for k in range(1, 7)]
    for c, g in out[(out.chain >= 0) & ~out.weak & np.isfinite(out.s_start)].groupby('chain'):
        if len(g) < R['min_n']:
            continue
        mem = np.array([out.index.get_loc(i) for i in g.index]); mp = maps[g.track.iloc[0]]
        cons = U2.consensus(mem, clips, tab, x, s); phi = chain_phi(g, tab)
        cc = corners(cons['p'], cons['H'], R['thr'], R['win'], R['mint_chain'], edge=R['edge'])
        if not cc:
            continue
        ch = [(float(phi(p)), t) for p, t, _, _ in cc]; mcf = map_corners(mp); mc = [(m, t) for m, t, _, _ in mcf]
        nmerge = 0
        if R['merge']:
            for (p, t, r0, r1) in cc:
                mg = merged(mp, mcf, (float(phi(r0)), float(phi(r1))), np.sign(t))
                if mg is None:
                    continue
                mc = [v for v in mc if v[0] not in mg[2]]; nmerge += 1
                if R['merge_ratio'][0] <= abs(t) / max(abs(mg[1]), 1e-6) <= R['merge_ratio'][1]:
                    mc.append((mg[0], mg[1]))
            mc.sort()
        pr = match(ch, mc)
        if not pr:
            continue
        a = np.array([ch[i][0] for i, _ in pr]); m = np.array([mc[j][0] for _, j in pr])
        keep = np.r_[True, np.diff(a) > 5.0]; a = a[keep]; m = m[keep]
        LM[int(c)] = (np.array([cc[i][0] for i, _ in pr])[keep], m.copy())
        d = m - a
        if len(a) >= 2 and R['extrap'] == 'ratio':
            r = float(np.clip((m[-1] - m[0]) / max(a[-1] - a[0], 1.0), *R['max_ratio'])) - 1.0
        else:
            r = 0.0

        def delta(sv, a=a, d=d, r=r):
            sv = np.asarray(sv, float); o = np.interp(sv, a, d)
            o = np.where(sv < a[0], d[0] + r * (sv - a[0]), o); o = np.where(sv > a[-1], d[-1] + r * (sv - a[-1]), o)
            return R['w'] * o
        for col in cols:
            out.loc[g.index, col] = g[col].values + delta(g[col].values)
        rep.append(dict(chain=int(c), n=len(g), track=g.track.iloc[0][5:], corners=len(cc), matched=len(a),
                        shifts=' '.join(f'{v:+.0f}' for v in d), ratio=round(1 + r, 3), merged=nmerge))
    rep = pd.DataFrame(rep)
    if verbose and len(rep):
        pd.set_option('display.width', 250); print(rep.sort_values('n', ascending=False).to_string(index=False))
    return out, rep
