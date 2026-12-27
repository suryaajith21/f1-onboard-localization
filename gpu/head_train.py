import argparse, glob, json, os, sys, time, unicodedata
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from embed_retrieve import retrieve, frame_table, train_meta, otsu, PD

nfc = lambda s: unicodedata.normalize('NFC', str(s))
RAW_W = (0.0, 0.45, 0.9)


def load_parts(root, split):
    fs = sorted(glob.glob(os.path.join(root, 'emb', split, 'shard_*.npz')))
    rows = []
    for si, f in enumerate(fs):
        z = np.load(f)
        nf = z['n_frames']; st = np.r_[0, np.cumsum(nf)][:-1]
        rows += [(str(c), int(n), si, int(s)) for c, n, s in zip(z['clip_ids'], nf, st)]
    df = pd.DataFrame(rows, columns=['clip', 'nf', 'shard', 'st'])
    ndup = int(df['clip'].duplicated().sum())
    if ndup:
        print(f'WARNING: {ndup} clips appear in two shards; frame order may differ from retr files')
    df = df.sort_values('clip', kind='stable').reset_index(drop=True)
    df['g0'] = np.r_[0, np.cumsum(df.nf.values)][:-1]
    N = int(df.nf.sum()); X = None; dims = None
    for si, f in enumerate(fs):
        sub = df[df.shard == si]
        if not len(sub):
            continue
        z = np.load(f)
        a = np.concatenate([z['cls'], z['mean'], z['grid']], 1)
        if X is None:
            dims = (z['cls'].shape[1], z['mean'].shape[1], z['grid'].shape[1])
            X = torch.empty((N, a.shape[1]), dtype=torch.float16)
        src = np.concatenate([np.arange(s, s + n) for s, n in zip(sub.st.values, sub.nf.values)])
        dst = np.concatenate([np.arange(g, g + n) for g, n in zip(sub.g0.values, sub.nf.values)])
        X[torch.from_numpy(dst)] = torch.from_numpy(a[src])
    return np.array(df['clip'].tolist(), dtype=np.str_), df.nf.values.astype(np.int64), X, dims


def track_lengths(root):
    L = {}
    d = os.path.join(root, 'meta', 'tracks')
    for f in os.listdir(d):
        t = pd.read_csv(os.path.join(d, f))
        L[nfc(t.track.iloc[0])] = float(np.hypot(np.diff(t.x_m), np.diff(t.y_m)).sum())
    return L


def split_parts(x, dims):
    c, m = dims[0], dims[0] + dims[1]
    return x[:, :c], x[:, c:m], x[:, m:]


def take(X, idx, dev):
    i = idx if torch.is_tensor(idx) else torch.as_tensor(idx)
    return X[i.to(X.device)].to(dev, non_blocking=True)


def prep(x, dims):
    x = x.float()
    c, m, g = split_parts(x, dims)
    ncell = (g.reshape(len(g), -1, PD).abs().sum(-1) > 0).sum(1).clamp(min=1).float().sqrt()[:, None]
    return torch.cat([c, m, g / ncell], 1)


def raw_desc(x, dims, w=RAW_W):
    x = x.float()
    c, m, g = split_parts(x, dims)
    ncell = (g.reshape(len(g), -1, PD).abs().sum(-1) > 0).sum(1).clamp(min=1).float().sqrt()[:, None]
    parts = []
    if w[0] > 0: parts.append(c * w[0])
    if w[1] > 0: parts.append(m * w[1])
    if w[2] > 0: parts.append(g / ncell * w[2])
    return F.normalize(torch.cat(parts, 1), dim=1)


class Head(nn.Module):
    def __init__(self, dims, nbins, h1=2048, h2=1024, pdim=384, p_in=0.2, p_cell=0.15, p_part=0.1, p_h=0.2, noise=0.1):
        super().__init__()
        self.dims = dims; D = sum(dims)
        self.p_in, self.p_cell, self.p_part, self.noise = p_in, p_cell, p_part, noise
        self.l1 = nn.Linear(D, h1); self.n1 = nn.LayerNorm(h1)
        self.l2 = nn.Linear(h1, h2); self.n2 = nn.LayerNorm(h2)
        self.drop = nn.Dropout(p_h)
        self.cls = nn.Linear(h2, nbins)
        self.proj = nn.Linear(h2, pdim)
        self.skip = nn.Linear(D, pdim, bias=False)

    def augment(self, x):
        B = len(x); c, m = self.dims[0], self.dims[0] + self.dims[1]
        x = x.clone()
        ncell = self.dims[2] // PD
        keep = (torch.rand(B, ncell, device=x.device) > self.p_cell).float().repeat_interleave(PD, 1)
        x[:, m:] = x[:, m:] * keep
        r = torch.rand(B, device=x.device)
        x[:, :c] = x[:, :c] * (r > self.p_part)[:, None]
        x[:, c:m] = x[:, c:m] * ((r < self.p_part) | (r > 2 * self.p_part))[:, None]
        x = x * (1 + self.noise * torch.randn_like(x))
        return F.dropout(x, self.p_in, True)

    def forward(self, x, train=False):
        if train:
            x = self.augment(x)
        h = self.drop(F.gelu(self.n1(self.l1(x))))
        h = self.drop(F.gelu(self.n2(self.l2(h))))
        z = F.normalize(self.proj(h) + self.skip(x), dim=1)
        return self.cls(h), z


class Bins:
    def __init__(self, tracks, L, bin_m, dev):
        self.tracks = list(tracks); self.L = np.array([L[t] for t in tracks]); self.bin = bin_m
        self.nb = np.ceil(self.L / bin_m).astype(np.int64)
        self.off = np.r_[0, np.cumsum(self.nb)][:-1]
        self.n = int(self.nb.sum())
        self.b2t = torch.as_tensor(np.repeat(np.arange(len(tracks)), self.nb), device=dev)
        self.nb_t = torch.as_tensor(self.nb, device=dev); self.off_t = torch.as_tensor(self.off, device=dev)
        self.L_t = torch.as_tensor(self.L, device=dev, dtype=torch.float32)


def soft_ce(logits, trk, pos, B, sigma=3.0, half=3):
    o = torch.arange(-half, half + 1, device=logits.device)[None, :]
    nb = B.nb_t[trk][:, None]
    lb = torch.clamp((pos / B.bin).floor().long(), max=B.nb_t[trk] - 1)[:, None]
    cen = (lb + o).float() * B.bin + 0.5 * B.bin
    w = torch.exp(-0.5 * ((cen - pos[:, None]) / sigma) ** 2)
    w = w / w.sum(1, keepdim=True)
    idx = B.off_t[trk][:, None] + (lb + o) % nb
    lp = F.log_softmax(logits.float(), dim=1).gather(1, idx)
    return -(w * lp).sum(1).mean()


def pair_terms(trk, pos, lap, B):
    d = (pos[:, None] - pos[None, :]).abs()
    Lr = B.L_t[trk][:, None]
    d = torch.minimum(d, Lr - d)
    same_t = trk[:, None] == trk[None, :]
    same_l = (lap[:, None] == lap[None, :]) & same_t
    d = torch.where(same_t, d, torch.full_like(d, 1e6))
    return d, same_t, same_l


def contrastive(z, d, same_l, tau=0.05, sigma=4.0, guard=15.0):
    n = len(z); eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = (z.float() @ z.float().T) / tau
    valid = ~eye & ~(same_l & (d < guard))
    W = torch.exp(-0.5 * (d / sigma) ** 2) * (~same_l) * (d < 3 * sigma)
    row = W.sum(1) > 1e-6
    if not row.any():
        return sim.sum() * 0
    lp = F.log_softmax(sim.masked_fill(~valid, -1e4), dim=1)
    Wn = W / W.sum(1, keepdim=True).clamp(min=1e-6)
    return -(torch.where(W > 0, Wn * lp, torch.zeros_like(lp)).sum(1))[row].mean()


class Sampler:

    def __init__(self, idx, trk, pos, dev, R=40.0):
        key = trk[idx].double() * 1e5 + pos[idx].double()
        o = torch.argsort(key)
        self.key = key[o].contiguous(); self.idx = idx[o]; self.R = R; self.dev = dev

    def batch(self, groups, per):
        c = torch.randint(0, len(self.idx), (groups,), device=self.dev)
        k = self.key[c]
        lo = torch.searchsorted(self.key, k - self.R); hi = torch.searchsorted(self.key, k + self.R)
        r = torch.rand(groups, per, device=self.dev)
        j = (lo[:, None] + (r * (hi - lo)[:, None].double()).long()).clamp(max=len(self.idx) - 1)
        j[:, 0] = c
        return self.idx[j.reshape(-1)]


def train_head(X, dims, trk, pos, lap, tr_idx, B, a, dev, tag=''):
    torch.manual_seed(a.seed)
    model = Head(dims, B.n, a.h1, a.h2, a.pdim, a.p_in, a.p_cell, a.p_part, a.p_h, a.noise).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.06, anneal_strategy='cos')
    S = Sampler(tr_idx, trk, pos, dev, a.radius)
    amp = dev.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    t0 = time.time(); run = [0.0, 0.0]
    for step in range(a.steps):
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
        lc = soft_ce(logits, tb, pb, B, a.sigma_cls)
        lm = contrastive(z, d, same_l, a.tau, a.sigma_con)
        loss = lc + a.w_con * lm
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        scaler.step(opt); scaler.update(); sched.step()
        run[0] = 0.98 * run[0] + 0.02 * float(lc); run[1] = 0.98 * run[1] + 0.02 * float(lm)
        if (step + 1) % max(1, a.steps // 8) == 0 or step == 0:
            k = 1 - 0.98 ** (step + 1)
            print(f'  [{tag}] step {step + 1}/{a.steps} cls {run[0] / k:.3f} con {run[1] / k:.3f} '
                  f'({(time.time() - t0) / (step + 1) * 1000:.0f} ms/step)', flush=True)
    return model.eval()


@torch.no_grad()
def run_model(model, X, dims, idx, dev, bs=4096, want_logits=False):
    Z = []; Lg = []
    amp = dev.type == 'cuda'
    for s in range(0, len(idx), bs):
        x = prep(take(X, idx[s:s + bs], dev), dims)
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            lg, z = model(x)
        Z.append(z.half() if amp else z.float())
        if want_logits:
            Lg.append(lg.float())
    return torch.cat(Z), (torch.cat(Lg) if want_logits else None)


@torch.no_grad()
def decode(model, X, dims, idx, B, dev, T=1.0, bs=4096, modes=3, half=3, sup=12):
    amp = dev.type == 'cuda'
    out = dict(trk=[], trk_p=[], pos=[], conf=[])
    o = torch.arange(-half, half + 1, device=dev)[None, :]; so = torch.arange(-sup, sup + 1, device=dev)[None, :]
    for s in range(0, len(idx), bs):
        x = prep(take(X, idx[s:s + bs], dev), dims)
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            lg, _ = model(x)
        p = F.softmax(lg.float() / T, dim=1)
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


def circ_err(p, q, L):
    d = np.abs(p - q)
    return np.minimum(d, L - d)


def stats(err, ok):
    e = err[ok]
    if not len(e):
        return 'no clips'
    return (f'circuit {ok.mean() * 100:5.1f}% | median {np.median(e):5.2f} m  mean {e.mean():6.2f}  p90 {np.quantile(e, .9):6.1f} | '
            f'<5m {np.mean(np.where(ok, err, 1e9) < 5) * 100:4.1f}%  <10m {np.mean(np.where(ok, err, 1e9) < 10) * 100:4.1f}%  '
            f'<25m {np.mean(np.where(ok, err, 1e9) < 25) * 100:4.1f}%')


def knn(Q, T, lap_t, frac_t, clip_t, K, lap_q, dev, bs):
    if dev.type != 'cuda':
        Q, T = Q.float(), T.float()
    return retrieve(Q, T, lap_t, frac_t, clip_t, K, group_q=lap_q, bs=bs)


@torch.no_grad()
def raw_matrix(X, dims, idx, dev, bs=8192):
    out = []
    for s in range(0, len(idx), bs):
        r = raw_desc(take(X, idx[s:s + bs], dev), dims)
        out.append(r.half() if dev.type == 'cuda' else r)
    return torch.cat(out)


def sigma_table(conf, err, ok, nq=12):
    e = np.where(ok, err, 1e4)
    qs = np.quantile(conf, np.linspace(0, 1, nq + 1)); qs[-1] += 1e-6
    c, s = [], []
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = (conf >= lo) & (conf < hi)
        if m.sum() >= 20:
            c.append(float(conf[m].mean())); s.append(float(np.quantile(e[m], 0.68)))
    s = np.minimum.accumulate(np.array(s)) if len(s) else np.array([10.0])
    return (np.array(c) if len(c) else np.array([0.5])), s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/content/p5')
    ap.add_argument('--dev', action='store_true'); ap.add_argument('--cv', action='store_true'); ap.add_argument('--final', action='store_true')
    ap.add_argument('--cv-clips', default='/content/cv_ids.txt', help='text file: query clip ids of retr_train_cv.npz')
    ap.add_argument('--cv-folds', type=int, default=3)
    ap.add_argument('--steps', type=int, default=5000); ap.add_argument('--groups', type=int, default=128); ap.add_argument('--per', type=int, default=16)
    ap.add_argument('--radius', type=float, default=40.0); ap.add_argument('--bin', type=float, default=4.0)
    ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--h1', type=int, default=2048); ap.add_argument('--h2', type=int, default=1024); ap.add_argument('--pdim', type=int, default=384)
    ap.add_argument('--p-in', type=float, default=0.2); ap.add_argument('--p-cell', type=float, default=0.15)
    ap.add_argument('--p-part', type=float, default=0.1); ap.add_argument('--p-h', type=float, default=0.2); ap.add_argument('--noise', type=float, default=0.1)
    ap.add_argument('--p-mix', type=float, default=0.5); ap.add_argument('--mix-m', type=float, default=2.5)
    ap.add_argument('--sigma-cls', type=float, default=3.0); ap.add_argument('--sigma-con', type=float, default=4.0)
    ap.add_argument('--tau', type=float, default=0.05); ap.add_argument('--w-con', type=float, default=1.0)
    ap.add_argument('--k', type=int, default=20); ap.add_argument('--k-final', type=int, default=10)
    ap.add_argument('--qbs', type=int, default=1024); ap.add_argument('--eval-n', type=int, default=40000)
    ap.add_argument('--frame-offset', type=int, default=4); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-raw', action='store_true', help='skip the raw-descriptor kNN baseline (saves about 6 GB of GPU memory)')
    ap.add_argument('--data-cpu', action='store_true', help='keep the descriptors on the CPU (slower, for a busy GPU)')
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
    f_clip = tm['tf_clip']; f_trk_np = clip_trk[f_clip]; f_lap_np = tm['tr_lap'][f_clip]
    f_pos_np = (tm['tf_frac'] * B.L[f_trk_np]).astype(np.float32)
    trk = torch.as_tensor(f_trk_np, device=dev); pos = torch.as_tensor(f_pos_np, device=dev); lap = torch.as_tensor(f_lap_np, device=dev)
    N = len(f_clip)
    print(f'train: {len(tid)} clips, {N} frames, dims {dims}, {len(trk_names)} circuits, {B.n} bins of {a.bin} m, '
          f'{len(np.unique(tm["tr_lap"]))} laps ({time.time() - t00:.0f}s)', flush=True)
    calib_path = os.path.join(out, 'head_calib.json')
    calib = json.load(open(calib_path)) if os.path.exists(calib_path) else dict(T=1.0, conf=[0.5], sigma=[10.0])

    def evaluate(model, q_idx, index_idx, name, T=1.0, raw=True):
        qi = torch.as_tensor(q_idx, device=dev); ii = torch.as_tensor(index_idx, device=dev)
        Lq = B.L[f_trk_np[q_idx]]; res = {}
        dec = decode(model, X, dims, qi, B, dev, T)
        ok = dec['trk'] == f_trk_np[q_idx]
        e = circ_err(dec['pos'][:, 0], f_pos_np[q_idx], Lq)
        eb = np.min(np.stack([np.where(dec['conf'][:, m] > 0, circ_err(dec['pos'][:, m], f_pos_np[q_idx], Lq), 1e9)
                              for m in range(dec['pos'].shape[1])]), 0)
        res['head'] = (e, ok); res['head best-of-3'] = (eb, ok)
        Zq, _ = run_model(model, X, dims, qi, dev); Zt, _ = run_model(model, X, dims, ii, dev)
        ids, sims, fr = knn(Zq, Zt, f_lap_np[index_idx], tm['tf_frac'][index_idx], f_clip[index_idx], 1, f_lap_np[q_idx], dev, a.qbs)
        g = index_idx[np.maximum(ids[:, 0], 0)]
        res['kNN projected'] = (circ_err(fr[:, 0] * B.L[f_trk_np[g]], f_pos_np[q_idx], Lq), (f_trk_np[g] == f_trk_np[q_idx]) & (ids[:, 0] >= 0))
        del Zq, Zt
        if raw and not a.no_raw:
            Rq = raw_matrix(X, dims, qi, dev); Rt = raw_matrix(X, dims, ii, dev)
            ids, sims, fr = knn(Rq, Rt, f_lap_np[index_idx], tm['tf_frac'][index_idx], f_clip[index_idx], 1, f_lap_np[q_idx], dev, a.qbs)
            g = index_idx[np.maximum(ids[:, 0], 0)]
            res['kNN raw (now)'] = (circ_err(fr[:, 0] * B.L[f_trk_np[g]], f_pos_np[q_idx], Lq), (f_trk_np[g] == f_trk_np[q_idx]) & (ids[:, 0] >= 0))
            del Rq, Rt
            if dev.type == 'cuda':
                torch.cuda.empty_cache()
        print(f'--- {name}: {len(q_idx)} frames', flush=True)
        for k in ['kNN raw (now)', 'kNN projected', 'head', 'head best-of-3']:
            if k in res:
                print(f'  {k:16s} {stats(*res[k])}', flush=True)
        rows = []
        for t in range(len(trk_names)):
            m = f_trk_np[q_idx] == t
            if m.sum() < 30:
                continue
            r = dict(circuit=trk_names[t], n=int(m.sum()))
            for k, (e_, ok_) in res.items():
                r[k + ' med'] = round(float(np.median(e_[m & ok_])), 2) if (m & ok_).any() else np.nan
                r[k + ' <10m'] = round(float(np.mean(np.where(ok_, e_, 1e9)[m] < 10)), 3)
            rows.append(r)
        if rows:
            print(pd.DataFrame(rows).drop(columns=[c for c in rows[0] if c.startswith('head best')]).to_string(index=False), flush=True)
        return dec, res

    if a.dev:
        t0 = time.time()
        rng = np.random.default_rng(a.seed)
        laps = np.unique(f_lap_np)
        lap_trk = pd.Series(f_trk_np).groupby(f_lap_np).first()
        c0, c1 = dims[0], dims[0] + dims[1]
        lm = torch.zeros(int(laps.max()) + 1, dims[1], device=dev)
        for s in range(0, N, 65536):
            lm.index_add_(0, lap[s:s + 65536], X[s:s + 65536, c0:c1].to(dev).float())
        lm = F.normalize(lm, dim=1).cpu().numpy()
        shift = []
        try:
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
        except Exception as e:
            print('appearance clustering failed:', repr(e))
        shift = np.array(sorted(set(shift)))
        rest = np.setdiff1d(laps, shift)
        rand = rng.choice(rest, max(1, int(round(0.10 * len(laps)))), replace=False)
        held = np.union1d(shift, rand)
        tr_mask = ~np.isin(f_lap_np, held)
        print(f'dev: {len(laps)} laps; held out {len(rand)} random + {len(shift)} appearance-cluster laps '
              f'({(~tr_mask).mean() * 100:.0f}% of frames)', flush=True)
        model = train_head(X, dims, trk, pos, lap, torch.as_tensor(np.flatnonzero(tr_mask), device=dev), B, a, dev, 'dev')
        index_idx = np.flatnonzero(tr_mask)
        hq = np.flatnonzero(~tr_mask); hs = rng.choice(hq, min(len(hq), 20000), replace=False)
        _, lg = run_model(model, X, dims, torch.as_tensor(hs, device=dev), dev, want_logits=True)
        tb = torch.as_tensor(f_trk_np[hs], device=dev)
        hard = B.off_t[tb] + torch.clamp((torch.as_tensor(f_pos_np[hs], device=dev) / B.bin).floor().long(), max=B.nb_t[tb] - 1)
        Ts = np.round(np.arange(0.5, 3.01, 0.1), 2)
        nll = [float(F.cross_entropy(lg / T_, hard)) for T_ in Ts]
        T = float(Ts[int(np.argmin(nll))]); del lg
        print(f'temperature {T} (NLL {min(nll):.3f} vs {nll[int(np.argmin(np.abs(Ts - 1.0)))]:.3f} at 1.0)', flush=True)
        allc, alle, allok = [], [], []
        for nm, ls in (('random held-out laps', rand), ('appearance-cluster held-out laps (shift proxy)', shift)):
            q = np.flatnonzero(np.isin(f_lap_np, ls))
            if not len(q):
                continue
            q = np.sort(rng.choice(q, min(len(q), a.eval_n), replace=False))
            dec, res = evaluate(model, q, index_idx, nm, T)
            allc.append(dec['conf'][:, 0]); alle.append(res['head'][0]); allok.append(res['head'][1])
        if allc:
            cc, ss = sigma_table(np.concatenate(allc), np.concatenate(alle), np.concatenate(allok))
            calib = dict(T=T, conf=cc.tolist(), sigma=ss.tolist())
            json.dump(calib, open(calib_path, 'w'))
            print('confidence -> 68% error (m):', ' '.join(f'{c:.2f}:{s:.1f}' for c, s in zip(cc, ss)), flush=True)
        print(f'dev done in {time.time() - t0:.0f}s', flush=True)
        del model

    def head_fields(dec):
        sig = np.interp(dec['conf'][:, 0], calib['conf'], calib['sigma']) if len(calib['conf']) > 1 else np.full(len(dec['trk']), calib['sigma'][0])
        Lp = B.L[dec['trk']][:, None]
        return dict(h_trk=dec['trk'].astype(np.int16), h_trk_p=dec['trk_p'].astype(np.float16),
                    h_frac=(dec['pos'] / Lp).astype(np.float32), h_conf=dec['conf'].astype(np.float16),
                    h_sigma_m=sig.astype(np.float16), h_tracks=np.array(trk_names, dtype=np.str_), h_L=B.L.astype(np.float32),
                    h_bin_m=np.float32(a.bin), h_T=np.float32(calib['T']))

    if a.cv:
        t0 = time.time()
        want = set(open(a.cv_clips).read().split())
        qclip = np.flatnonzero(np.isin(tid, list(want)))
        print(f'cv: {len(qclip)} of {len(want)} listed query clips are embedded', flush=True)
        qlaps = np.unique(tm['tr_lap'][qclip])
        rng = np.random.default_rng(a.seed); perm = rng.permutation(qlaps)
        qmask = np.isin(f_clip, qclip); qi_all = np.flatnonzero(qmask)
        nq = len(qi_all); K = a.k
        top_id = np.full((nq, K), -1, np.int32); top_sim = np.zeros((nq, K), np.float16); top_frac = np.full((nq, K), -1, np.float32)
        dec_all = dict(trk=np.zeros(nq, np.int64), trk_p=np.zeros(nq, np.float32), pos=np.zeros((nq, 3), np.float32), conf=np.zeros((nq, 3), np.float32))
        all_idx = torch.arange(N, device=dev)
        for f in range(a.cv_folds):
            fl = perm[f::a.cv_folds]
            tr_idx = np.flatnonzero(~np.isin(f_lap_np, fl))
            model = train_head(X, dims, trk, pos, lap, torch.as_tensor(tr_idx, device=dev), B, a, dev, f'cv{f}')
            sel = np.flatnonzero(np.isin(f_lap_np[qi_all], fl)); q = qi_all[sel]
            Zt, _ = run_model(model, X, dims, all_idx, dev)
            ids, sims, fr = knn(Zt[torch.as_tensor(q, device=dev)], Zt, f_lap_np, tm['tf_frac'], f_clip, K, f_lap_np[q], dev, a.qbs)
            top_id[sel] = ids; top_sim[sel] = sims; top_frac[sel] = fr
            dec = decode(model, X, dims, torch.as_tensor(q, device=dev), B, dev, calib['T'])
            for k in dec_all:
                dec_all[k][sel] = dec[k]
            Lq = B.L[f_trk_np[q]]
            g = np.maximum(ids[:, 0], 0)
            print(f'  fold {f}: {len(q)} frames | kNN projected {stats(circ_err(fr[:, 0] * B.L[f_trk_np[g]], f_pos_np[q], Lq), f_trk_np[g] == f_trk_np[q])}', flush=True)
            print(f'  fold {f}: {len(q)} frames | head          {stats(circ_err(dec["pos"][:, 0], f_pos_np[q], Lq), dec["trk"] == f_trk_np[q])}', flush=True)
            del model, Zt
        base = dict(q_clip=f_clip[qi_all].astype(np.int32), q_t=tm['tf_t'][qi_all], q_frac=tm['tf_frac'][qi_all])
        o1 = os.path.join(out, 'head_train_cv.npz')
        np.savez_compressed(o1, **base, top_id=top_id, top_sim=top_sim, top_frac=top_frac, **head_fields(dec_all), **tm)
        print(f'wrote {o1}: {os.path.getsize(o1) / 1e6:.0f} MB, {nq} query frames of {len(qclip)} clips', flush=True)
        if not a.no_raw:
            Rt = raw_matrix(X, dims, all_idx, dev)
            ids, sims, fr = knn(Rt[torch.as_tensor(qi_all, device=dev)], Rt, f_lap_np, tm['tf_frac'], f_clip, K, f_lap_np[qi_all], dev, a.qbs)
            del Rt
            if dev.type == 'cuda':
                torch.cuda.empty_cache()
            Lq = B.L[f_trk_np[qi_all]]; g = np.maximum(ids[:, 0], 0)
            print(f'  all folds: kNN raw (now)  {stats(circ_err(fr[:, 0] * B.L[f_trk_np[g]], f_pos_np[qi_all], Lq), f_trk_np[g] == f_trk_np[qi_all])}', flush=True)
            o2 = os.path.join(out, 'head_train_cv_rawknn.npz')
            np.savez_compressed(o2, **base, top_id=ids, top_sim=sims, top_frac=fr, **tm)
            print(f'wrote {o2}: {os.path.getsize(o2) / 1e6:.0f} MB', flush=True)
        print(f'cv done in {time.time() - t0:.0f}s', flush=True)

    if a.final:
        t0 = time.time()
        model = train_head(X, dims, trk, pos, lap, torch.arange(N, device=dev), B, a, dev, 'final')
        torch.save(dict(state=model.state_dict(), dims=dims, tracks=trk_names, bin=a.bin, args=vars(a), calib=calib),
                   os.path.join(out, 'head_final.pt'))
        Zt, _ = run_model(model, X, dims, torch.arange(N, device=dev), dev)
        del X
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
        vid, vnf, V, vdims = load_parts(a.root, 'validation')
        assert vdims == dims
        if not a.data_cpu:
            V = V.to(dev)
        qc, qn = frame_table(vnf)
        vi = torch.arange(len(V), device=dev)
        Zq, _ = run_model(model, V, dims, vi, dev)
        ids, sims, fr = knn(Zq, Zt, f_lap_np, tm['tf_frac'], f_clip, a.k_final, None, dev, a.qbs)
        dec = decode(model, V, dims, vi, B, dev, calib['T'])
        seen = pd.Series(sims[:, 0].astype(np.float32)).groupby(qc).median().reindex(np.arange(len(vid))).values.astype(np.float32)
        o3 = os.path.join(out, 'head_validation.npz')
        np.savez_compressed(o3, val_clip_ids=vid, val_nframes=vnf.astype(np.int16), q_clip=qc,
                            q_t=(qn / 5 + a.frame_offset / 50).astype(np.float32), frame_offset=np.int32(a.frame_offset),
                            top_id=ids, top_sim=sims, top_frac=fr.astype(np.float32), seen_score=seen, seen_thr=np.float32(otsu(seen)),
                            **head_fields(dec), **tm)
        g = np.maximum(ids[:, 0], 0)
        agree = (f_trk_np[g] == dec['trk']).mean()
        dpos = circ_err(fr[:, 0] * B.L[f_trk_np[g]], dec['pos'][:, 0], B.L[dec['trk']])
        print(f'wrote {o3}: {os.path.getsize(o3) / 1e6:.0f} MB, {len(vid)} clips, {len(V)} frames; head and projected kNN agree on the '
              f'circuit for {agree * 100:.1f}% of frames, and within 10 m for {np.mean((dpos < 10) & (f_trk_np[g] == dec["trk"])) * 100:.1f}%; '
              f'median top-mode mass {np.median(dec["conf"][:, 0]):.2f} ({time.time() - t0:.0f}s)', flush=True)
    print(f'total {time.time() - t00:.0f}s', flush=True)


if __name__ == '__main__':
    main()
