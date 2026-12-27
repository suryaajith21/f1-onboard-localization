import argparse, json, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from embed_retrieve import frame_table, train_meta, otsu
from head_train import (load_parts, track_lengths, take, prep, Head, Bins, pair_terms, contrastive, circ_err, stats,
                        knn, sigma_table, nfc)


def soft_ce_w(logits, trk, pos, B, sigma=3.0, half=3, w=None):
    o = torch.arange(-half, half + 1, device=logits.device)[None, :]
    nb = B.nb_t[trk][:, None]
    lb = torch.clamp((pos / B.bin).floor().long(), max=B.nb_t[trk] - 1)[:, None]
    cen = (lb + o).float() * B.bin + 0.5 * B.bin
    g = torch.exp(-0.5 * ((cen - pos[:, None]) / sigma) ** 2)
    g = g / g.sum(1, keepdim=True)
    idx = B.off_t[trk][:, None] + (lb + o) % nb
    lp = F.log_softmax(logits.float(), dim=1).gather(1, idx)
    l = -(g * lp).sum(1)
    return l.mean() if w is None else (l * w).sum() / w.sum().clamp(min=1e-6)


class Sampler2:

    def __init__(self, idx, trk, pos, dev, R=40.0, is_tgt=None, p_tgt=0.0):
        key = trk[idx].double() * 1e5 + pos[idx].double()
        o = torch.argsort(key)
        self.key = key[o].contiguous(); self.idx = idx[o]; self.R = R; self.dev = dev; self.p_tgt = p_tgt
        self.tpos = torch.nonzero(is_tgt[self.idx]).flatten() if (is_tgt is not None and p_tgt > 0) else None

    def batch(self, groups, per):
        c = torch.randint(0, len(self.idx), (groups,), device=self.dev)
        if self.tpos is not None and len(self.tpos):
            m = torch.rand(groups, device=self.dev) < self.p_tgt
            c = torch.where(m, self.tpos[torch.randint(0, len(self.tpos), (groups,), device=self.dev)], c)
        k = self.key[c]
        lo = torch.searchsorted(self.key, k - self.R); hi = torch.searchsorted(self.key, k + self.R)
        r = torch.rand(groups, per, device=self.dev)
        j = (lo[:, None] + (r * (hi - lo)[:, None].double()).long()).clamp(max=len(self.idx) - 1)
        j[:, 0] = c
        return self.idx[j.reshape(-1)]


def train(X, dims, trk, pos, lap, tr_idx, B, a, dev, tag, seed, steps, lr, init=None, is_tgt=None, w_row=None):
    torch.manual_seed(seed)
    model = Head(dims, B.n, a.h1, a.h2, a.pdim, a.p_in, a.p_cell, a.p_part, a.p_h, a.noise).to(dev)
    if init is not None:
        model.load_state_dict(init)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.06 if init is None else 0.1, anneal_strategy='cos')
    S = Sampler2(tr_idx, trk, pos, dev, a.radius, is_tgt, a.p_tgt if is_tgt is not None else 0.0)
    amp = dev.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    t0 = time.time(); run = [0.0, 0.0]
    for step in range(steps):
        bi = S.batch(a.groups, a.per)
        tb, pb, lb = trk[bi], pos[bi], lap[bi]
        x = prep(take(X, bi, dev), dims)
        d, same_t, same_l = pair_terms(tb, pb, lb, B)
        if a.p_mix > 0:
            cand = torch.where(~same_l, d, torch.full_like(d, 1e6))
            dm, pj = cand.min(1)
            sel = (dm < a.mix_m) & (torch.rand(len(bi), device=dev) < a.p_mix)
            x = torch.where(sel[:, None], 0.5 * (x + x[pj]), x)
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            logits, z = model(x, train=True)
        lc = soft_ce_w(logits, tb, pb, B, a.sigma_cls, w=None if w_row is None else w_row[bi])
        lm = contrastive(z, d, same_l, a.tau, a.sigma_con)
        loss = lc + a.w_con * lm
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        scaler.step(opt); scaler.update(); sched.step()
        run[0] = 0.98 * run[0] + 0.02 * float(lc.detach()); run[1] = 0.98 * run[1] + 0.02 * float(lm.detach())
        if (step + 1) % max(1, steps // 5) == 0 or step == 0:
            k = 1 - 0.98 ** (step + 1)
            print(f'  [{tag}] step {step + 1}/{steps} cls {run[0] / k:.3f} con {run[1] / k:.3f} '
                  f'({(time.time() - t0) / (step + 1) * 1000:.0f} ms/step)', flush=True)
    return model.eval()


@torch.no_grad()
def embed(models, X, dims, idx, dev, bs=4096):
    amp = dev.type == 'cuda'; Z = []; s_ = 1.0 / np.sqrt(len(models))
    for s in range(0, len(idx), bs):
        x = prep(take(X, idx[s:s + bs], dev), dims)
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            z = torch.cat([m(x)[1].float() for m in models], 1) * s_
        Z.append(z.half() if amp else z)
    return torch.cat(Z)


@torch.no_grad()
def decode(models, X, dims, idx, B, dev, T=1.0, bs=4096, modes=3, half=3, sup=12):
    amp = dev.type == 'cuda'
    out = dict(trk=[], trk_p=[], pos=[], conf=[])
    o = torch.arange(-half, half + 1, device=dev)[None, :]; so = torch.arange(-sup, sup + 1, device=dev)[None, :]
    for s in range(0, len(idx), bs):
        x = prep(take(X, idx[s:s + bs], dev), dims)
        p = 0
        for m_ in models:
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                lg, _ = m_(x)
            p = p + F.softmax(lg.float() / T, dim=1)
        p = p / len(models)
        tp = torch.zeros(len(p), len(B.tracks), device=dev).index_add_(1, B.b2t, p)
        P_, C_ = [], []
        for m in range(modes):
            b = p.argmax(1)
            t = B.b2t[b]; nb = B.nb_t[t][:, None]; off = B.off_t[t][:, None]
            lb = (b - B.off_t[t])[:, None]
            w = p.gather(1, off + (lb + o) % nb)
            mass = w.sum(1)
            pm = ((w * (lb + o).float()).sum(1) / mass.clamp(min=1e-9) + 0.5) * B.bin
            pm = torch.remainder(pm, B.L_t[t])
            if m == 0:
                out['trk'].append(t.cpu()); out['trk_p'].append(tp.gather(1, t[:, None])[:, 0].cpu())
                t0 = t
                p = p * (B.b2t[None, :] == t0[:, None])
            mass = torch.where(t == t0, mass, torch.zeros_like(mass))
            P_.append(pm.cpu()); C_.append(mass.cpu())
            p = p.scatter(1, off + (lb + so) % nb, 0.0)
        out['pos'].append(torch.stack(P_, 1)); out['conf'].append(torch.stack(C_, 1))
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def speed_tau(f_trk, f_pos, f_clip, f_t, L, step=10.0):
    same = f_clip[1:] == f_clip[:-1]; dt = f_t[1:] - f_t[:-1]; dp = f_pos[1:] - f_pos[:-1]
    ok = same & (dt > 0.05) & (dt < 0.5) & (dp > 0.2) & (dp < 60)
    v = dp[ok] / dt[ok]; mid = (0.5 * (f_pos[1:] + f_pos[:-1]))[ok]; tk = f_trk[1:][ok]
    tabs = []
    for t in range(len(L)):
        nb = int(np.ceil(L[t] / step)); edges = np.arange(nb + 1) * step
        m = tk == t
        if m.sum() < 10:
            tabs.append((edges, edges / 50.0)); continue
        b = np.clip((mid[m] / step).astype(int), 0, nb - 1)
        s = pd.Series(v[m]).groupby(b).median().reindex(np.arange(nb)).interpolate(limit_direction='both').fillna(40.0)
        tabs.append((edges, np.r_[0.0, np.cumsum(step / s.clip(lower=5.0).values)]))
    return tabs


def clip_fit(t, cu, cw, rng, tol=0.12, nh=150):
    n = len(t)
    valid = np.isfinite(cu) & (cw > 0)
    if valid.any(1).sum() < 6:
        return None
    ar = np.arange(n)
    cuv = np.where(valid, cu, 1e9)
    top = cu[ar, np.where(valid, cw, -1).argmax(1)]
    fi = np.flatnonzero(valid.any(1))
    i = rng.choice(fi, nh); j = rng.choice(fi, nh)
    ok = (t[j] - t[i]) >= 0.8
    i, j = i[ok], j[ok]
    if not len(i):
        return None
    b = (top[j] - top[i]) / (t[j] - t[i]); u0 = top[i] - b * t[i]
    good = (b > 0.3) & (b < 1.7); b, u0 = b[good], u0[good]
    if not len(b):
        return None
    pred = u0[:, None] + b[:, None] * t[None, :]
    res = np.abs(cuv[None] - pred[:, :, None])
    sc = np.where(res < tol, cw[None], 0.0).max(2).sum(1)
    h = int(np.argmax(sc))
    coef = np.array([0.0, b[h], u0[h]])
    for it in range(3):
        pr = np.polyval(coef, t)
        r = np.abs(cuv - pr[:, None]); k = r.argmin(1); rm = r[ar, k]
        inl = rm < (2.0 if it == 0 else 1.5) * tol
        if inl.sum() < 6:
            break
        uu = cu[ar, k][inl]; ww = np.sqrt(cw[ar, k][inl] + 1e-3)
        deg = 2 if (inl.sum() >= 10 and np.ptp(t[inl]) > 3.0) else 1
        c = np.polyfit(t[inl], uu, deg, w=ww); c = np.r_[np.zeros(3 - len(c)), c]
        d = 2 * c[0] * t + c[1]
        if d.min() < 0.2 or d.max() > 2.0:
            c = np.r_[0.0, np.polyfit(t[inl], uu, 1, w=ww)]
        coef = c
    pr = np.polyval(coef, t)
    inl = np.abs(cuv - pr[:, None]).min(1) < 1.5 * tol
    return pr, inl


def pseudo_labels(dec, k_pos, k_trk, clip_of, t_of, tabs, B, a, rng, ext=None):
    n = len(clip_of); out_t = np.full(n, -1, np.int64); out_p = np.zeros(n, np.float32)
    nt = len(B.tracks); K2 = k_pos.shape[1]
    groups = pd.Series(np.arange(n)).groupby(clip_of).indices
    acc = 0
    for _, ix in groups.items():
        ix = np.sort(ix)
        if len(ix) < 8:
            continue
        vote = np.bincount(dec['trk'][ix], weights=dec['trk_p'][ix], minlength=nt).astype(float)
        vote += 0.5 * np.bincount(k_trk[ix, 0][k_trk[ix, 0] >= 0], minlength=nt)
        if ext is not None:
            e = ext[0][ix]
            vote += 2.0 * np.bincount(e[e >= 0], minlength=nt)
        c = int(vote.argmax())
        edges, tau = tabs[c]
        cp = [np.where((dec['trk'][ix] == c) & (dec['conf'][ix, m] > 0.02), dec['pos'][ix, m], np.nan) for m in range(dec['pos'].shape[1])]
        cw = [dec['conf'][ix, m] for m in range(dec['pos'].shape[1])]
        for k in range(K2):
            cp.append(np.where(k_trk[ix, k] == c, k_pos[ix, k], np.nan)); cw.append(np.full(len(ix), 0.4 / (k + 1)))
        if ext is not None:
            cp.append(np.where(ext[0][ix] == c, ext[1][ix], np.nan)); cw.append(np.full(len(ix), 1.0))
        cp = np.stack(cp, 1); cw = np.stack(cw, 1).astype(float)
        cu = np.where(np.isfinite(cp), np.interp(np.nan_to_num(cp), edges, tau), np.nan)
        fit = clip_fit(t_of[ix].astype(float), cu, cw, rng, a.st_tol)
        if fit is None:
            continue
        pr, inl = fit
        if inl.mean() < a.st_inl or inl.sum() < 8:
            continue
        keep = inl | (inl.mean() >= 0.85)
        pp = np.interp(pr, tau, edges)
        keep &= (pp > 0.5) & (pp < B.L[c] - 0.5)
        out_t[ix[keep]] = c; out_p[ix[keep]] = pp[keep]; acc += 1
    return out_t, out_p, acc, len(groups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/content/p5')
    ap.add_argument('--dev', action='store_true'); ap.add_argument('--final', action='store_true')
    ap.add_argument('--seeds', type=int, default=1, help='ensemble size to try (dev) / use (final)')
    ap.add_argument('--st-rounds', type=int, default=2); ap.add_argument('--st-steps', type=int, default=2500)
    ap.add_argument('--st-lr', type=float, default=3e-4); ap.add_argument('--p-tgt', type=float, default=0.5)
    ap.add_argument('--st-tol', type=float, default=0.12, help='inlier tolerance of the clip fit in seconds of reference-lap time')
    ap.add_argument('--st-inl', type=float, default=0.6); ap.add_argument('--w-pseudo', type=float, default=1.0)
    ap.add_argument('--pseudo', default=None); ap.add_argument('--exclude', default=None)
    ap.add_argument('--init', default=None, help='head_final.pt of head_train.py: reused as the supervised seed-0 model in --final')
    ap.add_argument('--force', default='', help="override the dev decision in --final: e.g. 'st=1,ens=1' (st = number of rounds)")
    ap.add_argument('--out-name', default='head_validation_st')
    ap.add_argument('--steps', type=int, default=5000); ap.add_argument('--groups', type=int, default=128); ap.add_argument('--per', type=int, default=16)
    ap.add_argument('--radius', type=float, default=40.0); ap.add_argument('--bin', type=float, default=4.0)
    ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--h1', type=int, default=2048); ap.add_argument('--h2', type=int, default=1024); ap.add_argument('--pdim', type=int, default=384)
    ap.add_argument('--p-in', type=float, default=0.2); ap.add_argument('--p-cell', type=float, default=0.15)
    ap.add_argument('--p-part', type=float, default=0.1); ap.add_argument('--p-h', type=float, default=0.2); ap.add_argument('--noise', type=float, default=0.1)
    ap.add_argument('--p-mix', type=float, default=0.5); ap.add_argument('--mix-m', type=float, default=2.5)
    ap.add_argument('--sigma-cls', type=float, default=3.0); ap.add_argument('--sigma-con', type=float, default=4.0)
    ap.add_argument('--tau', type=float, default=0.05); ap.add_argument('--w-con', type=float, default=1.0)
    ap.add_argument('--k-final', type=int, default=10); ap.add_argument('--qbs', type=int, default=1024)
    ap.add_argument('--eval-n', type=int, default=40000)
    ap.add_argument('--frame-offset', type=int, default=4); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--data-cpu', action='store_true', help='keep the descriptors on the CPU (safe on a busy GPU)')
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = os.path.join(a.root, 'out'); os.makedirs(out, exist_ok=True)
    t00 = time.time()

    tid, tnf, X, dims = load_parts(a.root, 'train')
    tm = train_meta(a.root, tid, tnf, a.frame_offset)
    if not a.data_cpu:
        X = X.to(dev)
    L = track_lengths(a.root)
    trk_names = sorted(set(nfc(t) for t in tm['tr_track']))
    B = Bins(trk_names, L, a.bin, dev)
    t2i = {t: i for i, t in enumerate(trk_names)}
    clip_trk = np.array([t2i[nfc(t)] for t in tm['tr_track']])
    f_clip = tm['tf_clip']; f_trk_np = clip_trk[f_clip]; f_lap_np = tm['tr_lap'][f_clip].astype(np.int64)
    f_pos_np = (tm['tf_frac'] * B.L[f_trk_np]).astype(np.float32)
    f_t_np = tm['tf_t'].astype(np.float64)
    N = len(f_clip)
    tabs = speed_tau(f_trk_np, f_pos_np.astype(np.float64), f_clip, f_t_np, B.L)
    print(f'train: {len(tid)} clips, {N} frames, dims {dims}, {len(trk_names)} circuits, {B.n} bins ({time.time() - t00:.0f}s)', flush=True)
    calib_path = os.path.join(out, 'head_calib.json')
    calib = json.load(open(calib_path)) if os.path.exists(calib_path) else dict(T=1.0, conf=[0.5], sigma=[10.0])
    dec_path = os.path.join(out, 'head_st_decision.json')
    decision = json.load(open(dec_path)) if os.path.exists(dec_path) else None
    rng = np.random.default_rng(a.seed)

    def predict(models, Xq, q_idx, Zt, idx_lap, idx_frac, idx_clip, idx_trk, lap_q, T, K=3):
        qi = torch.as_tensor(q_idx, device=dev)
        dec = decode(models, Xq, dims, qi, B, dev, T)
        Zq = embed(models, Xq, dims, qi, dev)
        ids, sims, fr = knn(Zq, Zt, idx_lap, idx_frac, idx_clip, K, lap_q, dev, a.qbs)
        g = np.maximum(ids, 0)
        kt = np.where(ids >= 0, idx_trk[g], -1)
        kp = (fr * B.L[idx_trk[g]]).astype(np.float32)
        return dec, kp, kt, ids, sims, fr

    def report(name, dec, kp, kt, q_idx):
        Lq = B.L[f_trk_np[q_idx]]
        eh = circ_err(dec['pos'][:, 0], f_pos_np[q_idx], Lq); okh = dec['trk'] == f_trk_np[q_idx]
        ek = circ_err(kp[:, 0], f_pos_np[q_idx], Lq); okk = kt[:, 0] == f_trk_np[q_idx]
        print(f'  {name:34s} head  {stats(eh, okh)}', flush=True)
        print(f'  {"":34s} kNN-p {stats(ek, okk)}', flush=True)
        med = lambda e, ok: float(np.median(e[ok])) if ok.any() else 1e9
        w10 = lambda e, ok: float(np.mean(np.where(ok, e, 1e9) < 10))
        return dict(head_med=med(eh, okh), knn_med=med(ek, okk), head_10=w10(eh, okh), knn_10=w10(ek, okk),
                    conf=dec['conf'][:, 0], err=eh, ok=okh)

    if a.dev:
        t0 = time.time()
        trk = torch.as_tensor(f_trk_np, device=dev); pos = torch.as_tensor(f_pos_np, device=dev); lap = torch.as_tensor(f_lap_np, device=dev)
        laps = np.unique(f_lap_np)
        lap_trk = pd.Series(f_trk_np).groupby(f_lap_np).first()
        c0, c1 = dims[0], dims[0] + dims[1]
        lm = torch.zeros(int(laps.max()) + 1, dims[1], device=dev)
        for s in range(0, N, 65536):
            lm.index_add_(0, lap[s:s + 65536], X[s:s + 65536, c0:c1].to(dev).float())
        lm = F.normalize(lm, dim=1).cpu().numpy()
        shift = []
        from sklearn.cluster import KMeans
        for t in range(len(trk_names)):
            lt = lap_trk.index.values[lap_trk.values == t]
            if len(lt) < 12:
                continue
            lab = KMeans(3, n_init=5, random_state=0).fit_predict(lm[lt])
            frac = np.bincount(lab, minlength=3) / len(lt)
            cand = [k for k in range(3) if 3 <= (lab == k).sum() and frac[k] <= 0.45]
            if cand:
                k = min(cand, key=lambda k: abs(frac[k] - 0.2))
                shift += lt[lab == k].tolist()
        shift = np.array(sorted(set(shift)))
        rest = np.setdiff1d(laps, shift)
        rand = rng.choice(rest, max(1, int(round(0.10 * len(laps)))), replace=False)
        held = np.union1d(shift, rand)
        tr_mask = ~np.isin(f_lap_np, held)
        tr_idx_np = np.flatnonzero(tr_mask)
        print(f'dev: {len(laps)} laps; held out {len(rand)} random + {len(shift)} appearance-cluster laps '
              f'({(~tr_mask).mean() * 100:.0f}% of frames)', flush=True)
        q_rand = np.flatnonzero(np.isin(f_lap_np, rand)); q_shift = np.flatnonzero(np.isin(f_lap_np, shift))
        e_rand = np.sort(rng.choice(q_rand, min(len(q_rand), a.eval_n), replace=False))
        e_shift = np.sort(rng.choice(q_shift, min(len(q_shift), a.eval_n), replace=False))
        tr_idx = torch.as_tensor(tr_idx_np, device=dev)
        idx_args = (f_lap_np[tr_idx_np], tm['tf_frac'][tr_idx_np], f_clip[tr_idx_np], f_trk_np[tr_idx_np])

        def evaluate(models, name, T):
            Zt = embed(models, X, dims, tr_idx, dev)
            r = {}
            for nm, q in (('random', e_rand), ('shift', e_shift)):
                dec, kp, kt, *_ = predict(models, X, q, Zt, *idx_args, f_lap_np[q], T, K=1)
                r[nm] = report(f'{name} | {nm}', dec, kp, kt, q)
            del Zt
            return r

        sup = [train(X, dims, trk, pos, lap, tr_idx, B, a, dev, f'dev sup s{s}', a.seed + s, a.steps, a.lr) for s in range(a.seeds)]
        hq = np.flatnonzero(~tr_mask); hs = rng.choice(hq, min(len(hq), 20000), replace=False)
        with torch.no_grad():
            lg = torch.cat([sup[0](prep(take(X, torch.as_tensor(hs[s:s + 4096]), dev), dims))[0].float() for s in range(0, len(hs), 4096)])
        tb = torch.as_tensor(f_trk_np[hs], device=dev)
        hard = B.off_t[tb] + torch.clamp((torch.as_tensor(f_pos_np[hs], device=dev) / B.bin).floor().long(), max=B.nb_t[tb] - 1)
        Ts = np.round(np.arange(0.5, 3.01, 0.1), 2)
        T = float(Ts[int(np.argmin([float(F.cross_entropy(lg / T_, hard)) for T_ in Ts]))]); del lg
        print(f'temperature {T}', flush=True)
        R = {'sup': evaluate(sup[:1], 'supervised (1 seed)', T)}
        if a.seeds > 1:
            R['ens'] = evaluate(sup, f'supervised ensemble of {a.seeds}', T)

        cur = sup[0]; best_r = 0
        is_tgt = torch.zeros(N, dtype=torch.bool, device=dev); is_tgt[torch.as_tensor(q_shift, device=dev)] = True
        for r_ in range(1, a.st_rounds + 1):
            Zt = embed([cur], X, dims, tr_idx, dev)
            dec, kp, kt, *_ = predict([cur], X, q_shift, Zt, *idx_args, f_lap_np[q_shift], T, K=2)
            del Zt
            pt, pp, acc, ncl = pseudo_labels(dec, kp, kt, f_clip[q_shift], f_t_np[q_shift], tabs, B, a, rng)
            lab = pt >= 0
            Lq = B.L[f_trk_np[q_shift]]
            e_ps = circ_err(pp, f_pos_np[q_shift], Lq); ok_ps = pt == f_trk_np[q_shift]
            e_hd = circ_err(dec['pos'][:, 0], f_pos_np[q_shift], Lq); ok_hd = dec['trk'] == f_trk_np[q_shift]
            print(f'round {r_}: pseudo-labels for {acc}/{ncl} target clips, {lab.mean() * 100:.0f}% of target frames', flush=True)
            print(f'    pseudo-labels (labelled frames)   {stats(e_ps[lab], ok_ps[lab])}', flush=True)
            print(f'    head top mode (same frames)       {stats(e_hd[lab], ok_hd[lab])}', flush=True)
            trk2 = trk.clone(); pos2 = pos.clone()
            li = torch.as_tensor(q_shift[lab], device=dev)
            trk2[li] = torch.as_tensor(pt[lab], device=dev); pos2[li] = torch.as_tensor(pp[lab], device=dev)
            w_row = torch.ones(N, device=dev); w_row[li] = a.w_pseudo
            idx2 = torch.cat([tr_idx, li])
            cur = train(X, dims, trk2, pos2, lap, idx2, B, a, dev, f'dev st r{r_}', a.seed + 100 * r_, a.st_steps, a.st_lr,
                        init=cur.state_dict(), is_tgt=is_tgt, w_row=w_row)
            R[f'st{r_}'] = evaluate([cur], f'self-trained round {r_}', T)
        comb = lambda r: 0.5 * (r['head_med'] + r['knn_med'])
        base_s, base_r = comb(R['sup']['shift']), comb(R['sup']['random'])
        st_rounds = 0; best = base_s
        for r_ in range(1, a.st_rounds + 1):
            k = f'st{r_}'
            if comb(R[k]['shift']) <= 0.97 * base_s and comb(R[k]['shift']) < best and comb(R[k]['random']) <= 1.02 * base_r:
                st_rounds, best = r_, comb(R[k]['shift'])
        use_ens = bool(a.seeds > 1 and comb(R['ens']['shift']) <= 0.985 * base_s and comb(R['ens']['random']) <= 1.01 * base_r)
        print('summary (median error m: head / projected kNN; share within 10 m: head / kNN)')
        for k, r in R.items():
            print(f'  {k:5s} shift {r["shift"]["head_med"]:.2f} / {r["shift"]["knn_med"]:.2f}  {r["shift"]["head_10"]:.3f} / {r["shift"]["knn_10"]:.3f}'
                  f'   random {r["random"]["head_med"]:.2f} / {r["random"]["knn_med"]:.2f}  {r["random"]["head_10"]:.3f} / {r["random"]["knn_10"]:.3f}')
        kbest = f'st{st_rounds}' if st_rounds else ('ens' if use_ens else 'sup')
        cc, ss = sigma_table(np.concatenate([R[kbest][n]['conf'] for n in ('random', 'shift')]),
                             np.concatenate([R[kbest][n]['err'] for n in ('random', 'shift')]),
                             np.concatenate([R[kbest][n]['ok'] for n in ('random', 'shift')]))
        calib = dict(T=T, conf=cc.tolist(), sigma=ss.tolist())
        json.dump(calib, open(os.path.join(out, 'head_calib_st.json'), 'w'))
        decision = dict(st=int(st_rounds), ens=int(use_ens))
        json.dump(decision, open(dec_path, 'w'))
        print(f'DECISION: self-training rounds = {st_rounds}, ensemble = {use_ens}  (dev {time.time() - t0:.0f}s)', flush=True)
        del sup, cur, trk, pos, lap, is_tgt
        if dev.type == 'cuda':
            torch.cuda.empty_cache()

    if a.final:
        t0 = time.time()
        if decision is None:
            decision = dict(st=1, ens=int(a.seeds > 1))
            print('no dev decision found: defaulting to', decision)
        for kv in [x for x in a.force.split(',') if x]:
            k, v = kv.split('='); decision[k] = int(v)
        n_models = a.seeds if (decision['ens'] and a.seeds > 1) else 1
        st_rounds = int(decision['st'])
        cs = os.path.join(out, 'head_calib_st.json')
        if os.path.exists(cs):
            calib = json.load(open(cs))
        print(f'final: {n_models} model(s), {st_rounds} self-training round(s), T {calib["T"]}', flush=True)
        trk = torch.as_tensor(f_trk_np, device=dev); pos = torch.as_tensor(f_pos_np, device=dev); lap = torch.as_tensor(f_lap_np, device=dev)
        all_tr = torch.arange(N, device=dev)
        models = []
        for s in range(n_models):
            if s == 0 and a.init and os.path.exists(a.init):
                ck = torch.load(a.init, map_location='cpu', weights_only=False)
                m = Head(dims, B.n, a.h1, a.h2, a.pdim, a.p_in, a.p_cell, a.p_part, a.p_h, a.noise)
                try:
                    m.load_state_dict(ck['state']); models.append(m.to(dev).eval())
                    print(f'seed 0: reused {a.init}', flush=True)
                    continue
                except Exception as e:
                    print('could not reuse --init:', repr(e)[:200], '-> training seed 0', flush=True)
            models.append(train(X, dims, trk, pos, lap, all_tr, B, a, dev, f'final sup s{s}', a.seed + s, a.steps, a.lr))

        vid, vnf, V, vdims = load_parts(a.root, 'validation')
        assert vdims == dims
        qc, qn = frame_table(vnf)
        q_t = (qn / 5 + a.frame_offset / 50).astype(np.float64)
        Nv = len(V)
        idx_args = (f_lap_np, tm['tf_frac'], f_clip, f_trk_np)

        if st_rounds > 0:
            XA = torch.empty((N + Nv, X.shape[1]), dtype=torch.float16, device=X.device)
            XA[:N] = X; del X
            XA[N:] = V.to(XA.device); del V
            v_rows = np.arange(N, N + Nv)
            ext = None; allowed = np.ones(Nv, bool)
            if a.pseudo:
                z = np.load(a.pseudo, allow_pickle=True)
                assert len(z['trk']) == Nv, f'--pseudo has {len(z["trk"])} rows, the test set has {Nv} frames'
                if 'val_clip_ids' in z.files:
                    assert (z['val_clip_ids'].astype(str) == vid.astype(str)).all(), '--pseudo clip order differs from the embedding order'
                e_t = z['trk'].astype(np.int64); e_p = (z['frac'].astype(np.float64) * B.L[np.maximum(e_t, 0)]).astype(np.float32)
                ext = (e_t, e_p); allowed = e_t >= 0
            elif a.exclude:
                bad = set(open(a.exclude).read().split())
                allowed = ~np.isin(vid.astype(str), list(bad))[qc]
            else:
                print('WARNING: no --pseudo and no --exclude: unseen-circuit clips are only filtered by clip-fit quality', flush=True)
            lap_v = int(f_lap_np.max()) + 1 + qc.astype(np.int64)
            lapA = torch.cat([lap, torch.as_tensor(lap_v, device=dev)])
            is_tgt = torch.zeros(N + Nv, dtype=torch.bool, device=dev); is_tgt[N:] = True
            for r_ in range(1, st_rounds + 1):
                if r_ == 1 and ext is not None:
                    pt = np.where(allowed, ext[0], -1); pp = ext[1].copy(); msg = 'from --pseudo'
                else:
                    Zt = embed(models, XA, dims, all_tr, dev)
                    dec, kp, kt, *_ = predict(models, XA, v_rows, Zt, *idx_args, None, calib['T'], K=2)
                    del Zt
                    pt, pp, acc, ncl = pseudo_labels(dec, kp, kt, qc, q_t, tabs, B, a, rng, ext)
                    pt = np.where(allowed, pt, -1); msg = f'clip-consistent, {acc}/{ncl} clips'
                    if ext is not None:
                        fill = (pt < 0) & allowed
                        pt = np.where(fill, ext[0], pt); pp = np.where(fill, ext[1], pp).astype(np.float32)
                        msg += f', {int(fill.sum())} frames kept from --pseudo'
                lab = pt >= 0
                print(f'round {r_}: pseudo-labels on {lab.mean() * 100:.0f}% of test frames ({msg}); per circuit: '
                      + ' '.join(f'{n[5:9]}:{int((pt == i).sum())}' for i, n in enumerate(trk_names)), flush=True)
                li = torch.as_tensor(v_rows[lab], device=dev)
                trkA = torch.cat([trk, torch.zeros(Nv, dtype=trk.dtype, device=dev)]); posA = torch.cat([pos, torch.zeros(Nv, dtype=pos.dtype, device=dev)])
                trkA[li] = torch.as_tensor(pt[lab], device=dev, dtype=trk.dtype); posA[li] = torch.as_tensor(pp[lab], device=dev, dtype=pos.dtype)
                w_row = torch.ones(N + Nv, device=dev); w_row[li] = a.w_pseudo
                idx2 = torch.cat([all_tr, li])
                models = [train(XA, dims, trkA, posA, lapA, idx2, B, a, dev, f'final st r{r_} s{s}', a.seed + 100 * r_ + s, a.st_steps, a.st_lr,
                                init=m.state_dict(), is_tgt=is_tgt, w_row=w_row) for s, m in enumerate(models)]
                del trkA, posA, w_row
            Xt, Xv, t_rows, q_rows = XA, XA, all_tr, torch.as_tensor(v_rows, device=dev)
        else:
            if not a.data_cpu:
                V = V.to(dev)
            Xt, Xv, t_rows, q_rows = X, V, all_tr, torch.arange(Nv, device=dev)

        torch.save(dict(states=[m.state_dict() for m in models], dims=dims, tracks=trk_names, bin=a.bin, args=vars(a), calib=calib,
                        decision=decision), os.path.join(out, 'head_final_st.pt'))
        Zt = embed(models, Xt, dims, t_rows, dev)
        Zq = embed(models, Xv, dims, q_rows, dev)
        ids, sims, fr = knn(Zq, Zt, f_lap_np, tm['tf_frac'], f_clip, a.k_final, None, dev, a.qbs)
        del Zq, Zt
        dec = decode(models, Xv, dims, q_rows, B, dev, calib['T'])
        seen = pd.Series(sims[:, 0].astype(np.float32)).groupby(qc).median().reindex(np.arange(len(vid))).values.astype(np.float32)
        sig = np.interp(dec['conf'][:, 0], calib['conf'], calib['sigma']) if len(calib['conf']) > 1 else np.full(Nv, calib['sigma'][0])
        Lp = B.L[dec['trk']][:, None]
        o3 = os.path.join(out, a.out_name + '.npz')
        np.savez_compressed(o3, val_clip_ids=vid, val_nframes=vnf.astype(np.int16), q_clip=qc,
                            q_t=(qn / 5 + a.frame_offset / 50).astype(np.float32), frame_offset=np.int32(a.frame_offset),
                            top_id=ids, top_sim=sims, top_frac=fr.astype(np.float32), seen_score=seen, seen_thr=np.float32(otsu(seen)),
                            h_trk=dec['trk'].astype(np.int16), h_trk_p=dec['trk_p'].astype(np.float16),
                            h_frac=(dec['pos'] / Lp).astype(np.float32), h_conf=dec['conf'].astype(np.float16),
                            h_sigma_m=sig.astype(np.float16), h_tracks=np.array(trk_names, dtype=np.str_), h_L=B.L.astype(np.float32),
                            h_bin_m=np.float32(a.bin), h_T=np.float32(calib['T']), **tm)
        g = np.maximum(ids[:, 0], 0)
        agree = (f_trk_np[g] == dec['trk']).mean()
        dpos = circ_err(fr[:, 0] * B.L[f_trk_np[g]], dec['pos'][:, 0], B.L[dec['trk']])
        print(f'wrote {o3}: {os.path.getsize(o3) / 1e6:.0f} MB, {len(vid)} clips, {Nv} frames; head and projected kNN agree on the circuit for '
              f'{agree * 100:.1f}% of frames and within 10 m for {np.mean((dpos < 10) & (f_trk_np[g] == dec["trk"])) * 100:.1f}%; '
              f'median top-mode mass {np.median(dec["conf"][:, 0]):.2f} ({time.time() - t0:.0f}s)', flush=True)
    print(f'total {time.time() - t00:.0f}s', flush=True)


if __name__ == '__main__':
    main()
