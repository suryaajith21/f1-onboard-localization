import argparse, glob, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255
GRID = (4, 7)
PD = 128
EXPECT = {'validation': 10440, 'train': 15240}


def patch_mask(gh, gw):
    y = (np.arange(gh) + 0.5) / gh; x = (np.arange(gw) + 0.5) / gw
    Y, X = np.meshgrid(y, x, indexing='ij')
    car = (Y > 0.64) & (X > 0.15) & (X < 0.86)
    logo = (Y < 0.20) & (((X > 0.05) & (X < 0.16)) | ((X > 0.80) & (X < 0.97)))
    return ~(car | logo)


class Frames(torch.utils.data.Dataset):
    def __init__(self, items, size):
        self.items = items; self.size = size

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        try:
            im = Image.open(self.items[i]).convert('RGB')
            if im.size != (self.size[1], self.size[0]):
                im = im.resize((self.size[1], self.size[0]), Image.BILINEAR)
            a = np.asarray(im)
        except Exception:
            a = np.zeros((self.size[0], self.size[1], 3), np.uint8)
        return torch.from_numpy(a.copy()).permute(2, 0, 1)


def ready_clips(d):
    root = os.path.dirname(os.path.dirname(d)); split = os.path.basename(d)
    done = glob.glob(os.path.join(root, f'done_{split}.tsv')) + glob.glob(os.path.join(d, '_done*.tsv'))
    if done:
        s = set()
        for f in done:
            for line in open(f):
                c = line.split('\t')[0].strip()
                if c:
                    s.add(os.path.basename(c).replace('.mp4', ''))
        return sorted(c for c in s if os.path.isdir(os.path.join(d, c)))
    now = time.time()
    return sorted(e.name for e in os.scandir(d) if e.is_dir() and now - e.stat().st_mtime > 90)


def embedded_clips(ed):
    s = set()
    for f in glob.glob(os.path.join(ed, 'shard_*.npz')):
        s.update(np.load(f, allow_pickle=False)['clip_ids'].tolist())
    return s


CANDIDATES = [('dinov2_vitb14_reg', '224x784'), ('dinov2_vitb14_reg', '168x588'), ('dinov2_vits14_reg', '224x784'),
              ('dinov2_vits14_reg', '168x588')]


def bench(model_name, size, dev, bs, seconds=8):
    m = torch.hub.load('facebookresearch/dinov2', model_name).to(dev).eval()
    h, w = (int(v) for v in size.split('x'))
    x = torch.randn(bs, 3, h, w, device=dev)
    n = 0
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=dev == 'cuda'):
        for _ in range(2):
            m.forward_features(x)
        if dev == 'cuda':
            torch.cuda.synchronize()
        t0 = time.time()
        while time.time() - t0 < seconds:
            m.forward_features(x); n += bs
        if dev == 'cuda':
            torch.cuda.synchronize()
    r = n / (time.time() - t0)
    del m, x
    if dev == 'cuda':
        torch.cuda.empty_cache()
    return r


def choose_config(a):
    import json
    f = os.path.join(a.root, 'emb', 'config.json')
    if os.path.exists(f):
        c = json.load(open(f)); print('using existing', c, flush=True); return c['model'], c['size']
    if a.model != 'auto':
        c = dict(model=a.model, size=a.size)
    else:
        c = None
        for mname, size in CANDIDATES:
            r = bench(mname, size, a.device, a.bs)
            mins = a.frames / r / 60
            print(f'bench {mname} {size}: {r:.0f} img/s on the GPU alone -> {mins:.0f} min for {a.frames / 1e6:.2f}M frames', flush=True)
            c = dict(model=mname, size=size, img_per_s=r)
            if mins <= a.budget_min:
                break
    os.makedirs(os.path.dirname(f), exist_ok=True)
    json.dump(c, open(f, 'w'))
    print('chosen', c, flush=True)
    return c['model'], c['size']


class Embedder:
    def __init__(self, a):
        self.a = a
        self.dev = a.device
        model, size = choose_config(a)
        self.model = torch.hub.load('facebookresearch/dinov2', model).to(self.dev).eval()
        if self.dev == 'cuda':
            self.model = self.model.to(memory_format=torch.channels_last)
        self.size = tuple(int(v) for v in size.split('x'))
        self.gh, self.gw = self.size[0] // 14, self.size[1] // 14
        keep = patch_mask(self.gh, self.gw)
        self.keep = torch.from_numpy(keep).to(self.dev)
        self.pix = torch.from_numpy(np.kron(keep, np.ones((14, 14), bool))).to(self.dev)
        r = np.minimum(np.arange(self.gh) * GRID[0] // self.gh, GRID[0] - 1)
        c = np.minimum(np.arange(self.gw) * GRID[1] // self.gw, GRID[1] - 1)
        cell = (r[:, None] * GRID[1] + c[None, :]).reshape(-1)
        A = np.zeros((GRID[0] * GRID[1], self.gh * self.gw), np.float32)
        A[cell, np.arange(len(cell))] = keep.reshape(-1)
        self.cell_ok = torch.from_numpy(A.sum(1) > 0).to(self.dev)
        A = A / np.maximum(A.sum(1, keepdims=True), 1)
        self.A = torch.from_numpy(A).to(self.dev)
        self.pca = None
        self.half = self.dev == 'cuda'

    @torch.no_grad()
    def tokens(self, x):
        x = x.to(self.dev, non_blocking=True).float()
        x = (x - MEAN.to(self.dev)) / STD.to(self.dev)
        x = (x * self.pix).contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda', dtype=torch.float16, enabled=self.half):
            o = self.model.forward_features(x)
        cls = o['x_norm_clstoken'].float(); pt = o['x_norm_patchtokens'].float()
        k = self.keep.reshape(-1).float()
        mean = (pt * k[None, :, None]).sum(1) / k.sum()
        cells = torch.einsum('cp,bpd->bcd', self.A, pt)
        return cls, mean, cells

    def fit_pca(self, paths):
        f = os.path.join(self.a.root, 'emb', 'pca.npz')
        if os.path.exists(f):
            z = np.load(f); self.pca = (torch.from_numpy(z['mu']).to(self.dev), torch.from_numpy(z['W']).to(self.dev)); return
        rng = np.random.default_rng(0)
        sel = [paths[i] for i in rng.choice(len(paths), min(self.a.pca_n, len(paths)), replace=False)]
        dl = torch.utils.data.DataLoader(Frames(sel, self.size), batch_size=self.a.bs, num_workers=self.a.workers)
        X = []
        for x in dl:
            _, _, cells = self.tokens(x)
            X.append(cells[:, self.cell_ok].reshape(-1, cells.shape[-1]).cpu())
        X = torch.cat(X).to(self.dev)
        mu = X.mean(0)
        C = torch.cov((X - mu).T)
        w, V = torch.linalg.eigh(C.double())
        W = V[:, -PD:].float()
        os.makedirs(os.path.dirname(f), exist_ok=True)
        np.savez(f, mu=mu.cpu().numpy(), W=W.cpu().numpy())
        self.pca = (mu, W)
        print(f'pca fitted on {len(sel)} frames, kept var {float(w[-PD:].sum() / w.sum()):.3f}', flush=True)

    @torch.no_grad()
    def describe(self, x):
        cls, mean, cells = self.tokens(x)
        mu, W = self.pca
        g = (cells - mu) @ W
        g = F.normalize(g, dim=-1) * self.cell_ok[None, :, None]
        return F.normalize(cls, dim=-1), F.normalize(mean, dim=-1), g.reshape(len(g), -1)

    def run(self, splits):
        a = self.a
        idle = 0
        while True:
            new = 0; complete = True
            for split in splits:
                d = os.path.join(a.root, 'fr', split); ed = os.path.join(a.root, 'emb', split)
                os.makedirs(ed, exist_ok=True); os.makedirs(d, exist_ok=True)
                have = embedded_clips(ed)
                todo = [c for c in ready_clips(d) if c not in have]
                if a.watch and self.pca is None and not os.path.exists(os.path.join(a.root, 'emb', 'pca.npz')) \
                        and len(todo) < 300:
                    print(f'{split}: {len(todo)} clips ready, need 300 before fitting the PCA', flush=True)
                    complete = False; continue
                if todo:
                    self.embed_clips(d, ed, todo[:a.shard * 4]); new += len(todo[:a.shard * 4])
                n = len(embedded_clips(ed))
                print(f'{split}: {n}/{EXPECT.get(split, 0)} clips embedded', flush=True)
                complete &= n >= EXPECT.get(split, 0)
            if not a.watch or complete:
                break
            if new == 0:
                idle += 1
                if idle > a.patience:
                    print(f'no new clips for {a.patience} min, stopping', flush=True); break
                time.sleep(60)
            else:
                idle = 0

    def embed_clips(self, d, ed, clips):
        a = self.a
        for s in range(0, len(clips), a.shard):
            part = clips[s:s + a.shard]
            items, nf = [], []
            for c in part:
                fs = sorted(f for f in os.listdir(os.path.join(d, c)) if f.endswith('.jpg'))
                nf.append(len(fs)); items += [os.path.join(d, c, f) for f in fs]
            if self.pca is None:
                self.fit_pca(items)
            dl = torch.utils.data.DataLoader(Frames(items, self.size), batch_size=a.bs, num_workers=a.workers,
                                             pin_memory=self.half, prefetch_factor=4 if a.workers else None)
            C, M, G = [], [], []
            t0 = time.time()
            for i, x in enumerate(dl):
                c_, m_, g_ = self.describe(x)
                C.append(c_.half().cpu()); M.append(m_.half().cpu()); G.append(g_.half().cpu())
            rate = len(items) / (time.time() - t0)
            name = os.path.join(ed, f'shard_{int(time.time() * 1000)}_{s:06d}.npz')
            tmp = os.path.join(ed, f'tmp_{os.getpid()}.npz')
            np.savez(tmp, clip_ids=np.array(part), n_frames=np.array(nf, np.int32),
                     cls=torch.cat(C).numpy(), mean=torch.cat(M).numpy(), grid=torch.cat(G).numpy())
            os.replace(tmp, name)
            print(f'{os.path.basename(d)} shard {s // a.shard + 1}/{(len(clips) - 1) // a.shard + 1}: '
                  f'{len(items)} frames at {rate:.0f} img/s', flush=True)


def load_split(root, split, w, dev, store=None):
    fs = sorted(glob.glob(os.path.join(root, 'emb', split, 'shard_*.npz')))
    ids, nf, D, Mn = [], [], [], []
    for f in fs:
        z = np.load(f)
        ids += z['clip_ids'].tolist(); nf += z['n_frames'].tolist()
        g = torch.from_numpy(z['grid']).float()
        ncell = (g.reshape(len(g), -1, PD).abs().sum(-1) > 0).sum(1).clamp(min=1).float().sqrt()[:, None]
        parts = []
        if w[0] > 0: parts.append(torch.from_numpy(z['cls']).float() * w[0])
        if w[1] > 0: parts.append(torch.from_numpy(z['mean']).float() * w[1])
        if w[2] > 0: parts.append(g / ncell * w[2])
        d = F.normalize(torch.cat(parts, 1), dim=1)
        D.append(d.half() if str(dev).startswith('cuda') else d); Mn.append(torch.from_numpy(z['mean']))
    ids = np.array(ids); nf = np.array(nf)
    D = torch.cat(D); Mn = torch.cat(Mn)
    order = np.argsort(ids, kind='stable')
    starts = np.r_[0, np.cumsum(nf)][:-1]
    idx = np.concatenate([np.arange(starts[i], starts[i] + nf[i]) for i in order])
    return ids[order], nf[order], D[idx].to(store or dev), Mn[idx]


def frame_table(nf):
    clip = np.repeat(np.arange(len(nf)), nf).astype(np.int32)
    n = np.concatenate([np.arange(k) for k in nf]).astype(np.int32)
    return clip, n


def train_meta(root, ids, nf, off):
    tr = pd.read_csv(os.path.join(root, 'meta', 'train.csv'))
    lf = os.path.join(root, 'meta', 'train_lap_seg.csv')
    if os.path.exists(lf):
        lap = pd.read_csv(lf).set_index('clip_id').lap
    else:
        new = (tr.track != tr.track.shift()) | (tr.fraction_start < tr.fraction_start.shift() - 0.02)
        lap = pd.Series(new.cumsum().values, index=tr.clip_id.values)
    tr = tr.set_index('clip_id')
    pq = os.path.join(root, 'meta', 'train_telemetry.parquet')
    tel = pd.read_parquet(pq, columns=['clip_id', 'track_fraction']) if os.path.exists(pq) else \
        pd.read_csv(os.path.join(root, 'meta', 'train_telemetry.csv'), usecols=['clip_id', 'track_fraction'])
    first = tel.groupby('clip_id', sort=False).cumcount().values == 0
    start = pd.Series(np.flatnonzero(first), index=tel.clip_id.values[first])
    cnt = tel.groupby('clip_id', sort=False).size()
    tf = tel.track_fraction.values
    clip, n = frame_table(nf)
    s = start.reindex(ids).values[clip]; c = cnt.reindex(ids).values[clip]
    row = s + np.minimum(n * 10 + off, c - 1)
    return dict(tr_clip_ids=np.array(list(ids), dtype=np.str_), tr_track=np.array(tr.track.reindex(ids).tolist(), dtype=np.str_),
                tr_lap=lap.reindex(ids).values.astype(np.int32), tf_clip=clip, tf_t=(n / 5 + off / 50).astype(np.float32),
                tf_frac=tf[row].astype(np.float32))


@torch.no_grad()
def retrieve(Q, T, group_t, frac_t, clip_t, K, group_q=None, bs=1024, pre=64, self_clip=None):
    dev = T.device
    g_t = torch.as_tensor(group_t, device=dev); f_t = torch.as_tensor(frac_t, device=dev, dtype=torch.float32)
    c_t = torch.as_tensor(clip_t, device=dev)
    ids, sims, fr = [], [], []
    for s in range(0, len(Q), bs):
        q = Q[s:s + bs].to(dev)
        S = q @ T.T
        if group_q is not None:
            S.masked_fill_(torch.as_tensor(group_q[s:s + bs], device=dev)[:, None] == g_t[None, :], -1.0)
        if self_clip is not None:
            S.masked_fill_(torch.as_tensor(self_clip[s:s + bs], device=dev)[:, None] == c_t[None, :], -1.0)
        v, i = S.topk(min(pre, S.shape[1]), dim=1)
        g = g_t[i]
        dup = (g[:, :, None] == g[:, None, :]).tril(-1).any(-1)
        v = v.masked_fill(dup, -1.0)
        v, j = v.topk(min(K, v.shape[1]), dim=1)
        i = i.gather(1, j)
        N = T.shape[0]
        ip = (i + 1).clamp(max=N - 1); im = (i - 1).clamp(min=0)
        okp = c_t[ip] == c_t[i]; okm = c_t[im] == c_t[i]
        qf = q.float()
        v0 = torch.einsum('bd,bkd->bk', qf, T[i].float())
        v = torch.where(v > -1, v0, v.float())
        sp = torch.einsum('bd,bkd->bk', qf, T[ip].float()); sm = torch.einsum('bd,bkd->bk', qf, T[im].float())
        den = sm - 2 * v + sp
        dlt = torch.where(okp & okm & (den < -1e-6), 0.5 * (sm - sp) / den, torch.zeros_like(v)).clamp(-0.5, 0.5)
        f0 = f_t[i]
        f = torch.where(dlt >= 0, f0 + dlt * (f_t[ip] - f0), f0 + dlt * (f0 - f_t[im]))
        f = torch.where(v > -1, f, torch.full_like(f, -1))
        i = torch.where(v > -1, i, torch.full_like(i, -1))
        ids.append(i.int().cpu()); sims.append(v.half().cpu()); fr.append(f.cpu())
    return torch.cat(ids).numpy(), torch.cat(sims).numpy(), torch.cat(fr).numpy()


def otsu(x):
    xs = np.sort(x); best, thr = -1, xs[len(xs) // 2]
    for k in range(10, len(xs) - 10, max(1, len(xs) // 500)):
        a, b = xs[:k], xs[k:]
        v = len(a) * len(b) * (a.mean() - b.mean()) ** 2
        if v > best:
            best, thr = v, 0.5 * (xs[k - 1] + xs[k])
    return float(thr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/content/p5')
    ap.add_argument('--embed', action='store_true'); ap.add_argument('--retrieve', action='store_true')
    ap.add_argument('--cv', action='store_true'); ap.add_argument('--watch', action='store_true')
    ap.add_argument('--splits', default='train,validation')
    ap.add_argument('--model', default='auto', help="'auto' benchmarks the GPU and picks the largest config within --budget-min")
    ap.add_argument('--size', default='224x784')
    ap.add_argument('--budget-min', type=float, default=55); ap.add_argument('--frames', type=float, default=1.09e6)
    ap.add_argument('--bs', type=int, default=128); ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--qbs', type=int, default=1024, help='query batch for the GPU search')
    ap.add_argument('--shard', type=int, default=400); ap.add_argument('--pca-n', type=int, default=4000)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--w', default='0.0,0.45,0.9', help='weights of cls, masked mean, grid in the retrieval descriptor')
    ap.add_argument('--k', type=int, default=20); ap.add_argument('--cv-frac', type=float, default=0.5)
    ap.add_argument('--xk', type=int, default=5)
    ap.add_argument('--xall', action='store_true', help='also write out/xmatch_all.npz: test-test matches for every test clip')
    ap.add_argument('--patience', type=int, default=20, help='--watch: minutes without new clips before giving up on a split')
    ap.add_argument('--frame-offset', type=int, default=4,
                    help='50 fps source frame shown by 5 fps file n is 10(n-1)+offset. ffmpeg fps=5 gives 4 (measured); '
                         'a select=not(mod(n,10)) filter gives 0')
    a = ap.parse_args()
    os.makedirs(os.path.join(a.root, 'out'), exist_ok=True)
    w = [float(v) for v in a.w.split(',')]

    if a.embed:
        nfr = 0
        for sp in a.splits.split(','):
            d = os.path.join(a.root, 'fr', sp)
            nfr += sum(1 for _ in os.scandir(d)) * 42 if os.path.isdir(d) else 0
        print(f'about {nfr / 1e6:.2f}M frames visible now (1.09M when both splits are complete). The config is picked so the '
              f'GPU needs <= {a.budget_min:.0f} min for all of them (see bench lines); retrieval + CV add < 10 min.', flush=True)
        E = Embedder(a)
        E.run(a.splits.split(','))
        del E
        if a.device == 'cuda':
            torch.cuda.empty_cache()

    if not (a.retrieve or a.cv):
        return
    dev = a.device
    t0 = time.time()
    tid, tnf, T, _ = load_split(a.root, 'train', w, dev)
    tm = train_meta(a.root, tid, tnf, a.frame_offset)
    toff = a.frame_offset / 50
    lap_t = tm['tr_lap'][tm['tf_clip']]
    print(f'train index: {len(tid)} clips, {len(T)} frames, dim {T.shape[1]} ({time.time() - t0:.0f}s)', flush=True)

    if a.retrieve:
        vid, vnf, Q, Mn = load_split(a.root, 'validation', w, dev, store='cpu')
        qc, qn = frame_table(vnf)
        ids, sims, fr = retrieve(Q, T, lap_t, tm['tf_frac'], tm['tf_clip'], a.k, bs=a.qbs)
        top1 = sims[:, 0].astype(np.float32)
        seen = pd.Series(top1).groupby(qc).median().reindex(np.arange(len(vid))).values.astype(np.float32)
        ce = torch.zeros(len(vid), Mn.shape[1]).index_add_(0, torch.as_tensor(qc).long(), Mn.float())
        ce = F.normalize(ce, dim=1).half().numpy()
        thr = otsu(seen)
        low = np.flatnonzero(seen < thr)
        if len(low) > 3500:
            low = np.argsort(seen)[:3500]
        lowmask = np.isin(qc, low)
        xq = np.flatnonzero(lowmask)
        if len(xq) > 100:
            Tx = Q[torch.as_tensor(xq)].to(dev)
            xi, xs, xt = retrieve(Tx, Tx, qc[xq], (qn[xq] / 5 + toff).astype(np.float32), qc[xq], a.xk, group_q=qc[xq], bs=a.qbs)
            xclip = np.where(xi >= 0, qc[xq][np.maximum(xi, 0)], -1).astype(np.int32)
        else:
            xclip = np.zeros((0, a.xk), np.int32); xs = np.zeros((0, a.xk), np.float16); xt = np.zeros((0, a.xk), np.float32)
        out = os.path.join(a.root, 'out', 'retr_validation.npz')
        np.savez_compressed(out, val_clip_ids=vid, val_nframes=vnf.astype(np.int16), q_clip=qc, q_t=(qn / 5 + toff).astype(np.float32), frame_offset=np.int32(a.frame_offset),
                            top_id=ids, top_sim=sims, top_frac=fr, clip_emb=ce, seen_score=seen, seen_thr=np.float32(thr),
                            xm_q=xq.astype(np.int32), xm_clip=xclip, xm_t=xt, xm_sim=xs, **tm)
        print(f'wrote {out}: {os.path.getsize(out) / 1e6:.0f} MB, {len(vid)} clips, {len(Q)} frames, '
              f'seen_score threshold {thr:.3f}, {len(low)} low clips ({time.time() - t0:.0f}s)', flush=True)
        if a.xall:
            t1 = time.time()
            Tx = Q.to(dev)
            qt_all = (qn / 5 + toff).astype(np.float32)
            xi2, xs2, xt2 = retrieve(Tx, Tx, qc, qt_all, qc, a.xk, group_q=qc, bs=a.qbs)
            xclip2 = np.where(xi2 >= 0, qc[np.maximum(xi2, 0)], -1).astype(np.int32)
            out2 = os.path.join(a.root, 'out', 'xmatch_all.npz')
            np.savez_compressed(out2, val_clip_ids=vid, q_clip=qc, q_t=qt_all, xm_q=np.arange(len(qc), dtype=np.int32),
                                xm_clip=xclip2, xm_t=xt2.astype(np.float32), xm_sim=xs2.astype(np.float16))
            print(f'wrote {out2}: {os.path.getsize(out2) / 1e6:.0f} MB ({time.time() - t1:.0f}s)', flush=True)
            del Tx
        del Q

    if a.cv:
        laps = np.unique(tm['tr_lap'])
        rng = np.random.default_rng(0)
        ql = rng.choice(laps, max(1, int(round(len(laps) * a.cv_frac))), replace=False)
        qmask = np.isin(lap_t, ql)
        qi = np.flatnonzero(qmask)
        ids, sims, fr = retrieve(T[torch.as_tensor(qi, device=dev)].cpu(), T, lap_t, tm['tf_frac'], tm['tf_clip'], a.k,
                                 group_q=lap_t[qi], bs=a.qbs)
        out = os.path.join(a.root, 'out', 'retr_train_cv.npz')
        np.savez_compressed(out, q_clip=tm['tf_clip'][qi], q_t=tm['tf_t'][qi], q_frac=tm['tf_frac'][qi],
                            top_id=ids, top_sim=sims, top_frac=fr, **tm)
        print(f'wrote {out}: {os.path.getsize(out) / 1e6:.0f} MB, {len(qi)} query frames from {len(ql)} laps '
              f'({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
