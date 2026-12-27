import os, json, math, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

OFFS = (-4, -1, 0, 1, 4)
SPAN = 4
FPS = 25.0
H, W = 180, 320
V_SCALE, Y_SCALE = 30.0, 20.0
CAR_ROW = 81
YR_MAX = 150.0
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
PCT = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])

try:
    import cv2
    cv2.setNumThreads(0)
except Exception:
    cv2 = None


def read_frame(path):
    if cv2 is not None:
        im = cv2.imread(path, cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(path)
        if im.shape[0] != H or im.shape[1] != W:
            im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        return im[:, :, ::-1]
    from PIL import Image
    im = Image.open(path).convert('RGB')
    if im.size != (W, H):
        im = im.resize((W, H))
    return np.asarray(im)


def frame_path(root, split, clip, j):
    return os.path.join(root, 'fe', split, clip, '%04d.jpg' % (j + 1))


def count_frames(root, split, clips):
    from concurrent.futures import ThreadPoolExecutor

    def one(c):
        try:
            return sum(1 for e in os.scandir(os.path.join(root, 'fe', split, c)) if e.name.endswith('.jpg'))
        except (FileNotFoundError, NotADirectoryError):
            return 0
    with ThreadPoolExecutor(16) as ex:
        return dict(zip(clips, ex.map(one, clips)))


class Telemetry:

    def __init__(self, root):
        cp = os.path.join(root, 'out', 'tel_cache.npz')
        if os.path.exists(cp):
            z = np.load(cp, allow_pickle=False)
            self.clips = [str(c) for c in z['clips']]
            self.tracks = [str(c) for c in z['tracks']]
            self.off = z['off']
            self.v, self.h, self.xy = z['v'], z['h'], z['xy']
            self.lab_v, self.lab_yr, self.cum = z['lab_v'], z['lab_yr'], z['cum']
        else:
            self._build(root)
            os.makedirs(os.path.dirname(cp), exist_ok=True)
            np.savez(cp, clips=np.array(self.clips), tracks=np.array(self.tracks), off=self.off, v=self.v, h=self.h,
                     xy=self.xy, lab_v=self.lab_v, lab_yr=self.lab_yr, cum=self.cum)
        self.idx = {c: i for i, c in enumerate(self.clips)}

    def _build(self, root):
        import pandas as pd
        meta = os.path.join(root, 'meta')
        tr = pd.read_csv(os.path.join(meta, 'train.csv'))
        tel = pd.read_csv(os.path.join(meta, 'train_telemetry.csv'),
                          usecols=['clip_id', 'x_m', 'y_m', 'speed_mps', 'heading_deg'])
        cid = tel['clip_id'].values
        start = np.r_[0, np.flatnonzero(cid[1:] != cid[:-1]) + 1]
        end = np.r_[start[1:], len(cid)]
        trk = dict(zip(tr.clip_id, tr.track))
        x = tel.x_m.values; y = tel.y_m.values; sp = tel.speed_mps.values; hd = tel.heading_deg.values
        n = len(cid)
        self.clips = [cid[s] for s in start]
        self.tracks = [trk[c] for c in self.clips]
        self.off = np.r_[start, n].astype(np.int64)
        self.v = np.zeros(n, np.float32); self.h = np.zeros(n, np.float32); self.xy = np.zeros((n, 2), np.float32)
        self.lab_v = np.zeros(n, np.float32); self.lab_yr = np.zeros(n, np.float32); self.cum = np.zeros(n, np.float32)
        w = 2 * SPAN
        for s, e in zip(start, end):
            xs, ys, v = x[s:e], y[s:e], sp[s:e].astype(np.float64)
            h = np.unwrap(np.deg2rad(hd[s:e]))
            seg = np.hypot(np.diff(xs), np.diff(ys))
            cum = np.r_[0, np.cumsum(seg)]
            iv = ((v[1:] + v[:-1]) * 0.01).sum()
            k = float(np.clip(cum[-1] / iv, 0.85, 1.15)) if iv > 1 else 1.0
            v = v * k
            m = e - s
            i = np.arange(m)
            a = np.clip(i - w, 0, m - 1); b = np.clip(i + w, 0, m - 1)
            yr = np.rad2deg(h[b] - h[a]) / np.maximum((b - a) * 0.02, 0.02)
            cs = np.r_[0, np.cumsum(v)]
            lv = (cs[b + 1] - cs[a]) / (b - a + 1)
            self.v[s:e] = v; self.h[s:e] = h; self.xy[s:e, 0] = xs; self.xy[s:e, 1] = ys
            self.lab_v[s:e] = lv; self.lab_yr[s:e] = yr; self.cum[s:e] = cum

    def n50(self, c):
        i = self.idx[c]
        return int(self.off[i + 1] - self.off[i])

    def clip(self, c):
        i = self.idx[c]
        s, e = self.off[i], self.off[i + 1]
        return dict(v=self.v[s:e], h=self.h[s:e], xy=self.xy[s:e], lab_v=self.lab_v[s:e], lab_yr=self.lab_yr[s:e],
                    cum=self.cum[s:e])


class EgoNet(nn.Module):
    def __init__(self, arch='resnet34', pretrained=True, n_frames=len(OFFS)):
        super().__init__()
        import torchvision
        ctor = getattr(torchvision.models, arch)
        try:
            net = ctor(weights='IMAGENET1K_V1' if pretrained else None)
        except Exception as ex:
            print('pretrained weights unavailable, random init:', ex)
            net = ctor(weights=None)
        w = net.conv1.weight.data
        net.conv1 = nn.Conv2d(3 * n_frames, w.shape[0], 7, 2, 3, bias=False)
        net.conv1.weight.data = w.repeat(1, n_frames, 1, 1) / n_frames
        self.dim = net.fc.in_features
        net.fc = nn.Identity()
        self.net = net
        self.head = nn.Sequential(nn.Linear(self.dim, 256), nn.ReLU(inplace=True), nn.Linear(256, 2))
        self.arch = arch

    def forward(self, x):
        f = self.net(x)
        return self.head(f), f


def to_stack_input(fr_u8, device, half=True):
    x = fr_u8.to(device, non_blocking=True)
    x = x.movedim(-1, -3).float().div_(255.0)
    m = torch.tensor(MEAN, device=device).view(3, 1, 1); s = torch.tensor(STD, device=device).view(3, 1, 1)
    return (x - m) / s


def mask_car(x):
    x[..., CAR_ROW:, :] = 0
    return x


@torch.no_grad()
def predict_clip_frames(model, fr_u8, device, step=2, mask='none', tta=True, bs=384, want_feat=False, amp=True):
    n = fr_u8.shape[0]
    x = to_stack_input(fr_u8, device)
    if n < 2 * SPAN + 1:
        pad = 2 * SPAN + 1 - n
        x = torch.cat([x, x[-1:].expand(pad, -1, -1, -1)], 0)
    m = x.shape[0]
    cen = torch.arange(SPAN, m - SPAN, step, device=device)
    offs = torch.tensor(OFFS, device=device)
    outs, feats = [], []
    for i in range(0, len(cen), bs):
        c = cen[i:i + bs]
        st = x[(c[:, None] + offs[None, :])].flatten(1, 2)
        if mask == 'car':
            st = mask_car(st.clone())
        st = st.contiguous(memory_format=torch.channels_last)
        k = st.shape[0]
        if tta:
            st = torch.cat([st, torch.flip(st, dims=[-1])], 0)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == 'cuda'):
            o, f = model(st)
        o = o.float(); f = f.float()
        if tta:
            o = torch.stack([(o[:k, 0] + o[k:, 0]) / 2, (o[:k, 1] - o[k:, 1]) / 2], 1)
            f = (f[:k] + f[k:]) / 2
        outs.append(o); feats.append(f if want_feat else None)
    o = torch.cat(outs).cpu().numpy()
    cen = cen.cpu().numpy()
    idx = np.arange(0, n, step)
    if idx[-1] != n - 1:
        idx = np.r_[idx, n - 1]
    near = np.abs(idx[:, None] - cen[None, :]).argmin(1)
    v = o[near, 0] * V_SCALE
    yr = o[near, 1] * Y_SCALE
    f = torch.cat(feats).cpu().numpy()[near].astype(np.float16) if want_feat else None
    return idx, np.maximum(v, 0).astype(np.float32), yr.astype(np.float32), f


def integrate(t, speed, yaw_rate):
    t = np.asarray(t, float); v = np.asarray(speed, float); w = np.deg2rad(np.asarray(yaw_rate, float))
    dt = np.diff(t)
    h = np.r_[0, np.cumsum((w[1:] + w[:-1]) / 2 * dt)]
    vx, vy = v * np.cos(h), v * np.sin(h)
    x = np.r_[0, np.cumsum((vx[1:] + vx[:-1]) / 2 * dt)]
    y = np.r_[0, np.cumsum((vy[1:] + vy[:-1]) / 2 * dt)]
    return np.stack([x, y], 1), h


def fit_similarity(P, Q):
    P = np.asarray(P, float); Q = np.asarray(Q, float)
    A = P - P.mean(0); B = Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(A.T @ B)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, d]) @ Vt
    var = (A ** 2).sum()
    s = (S[0] + d * S[1]) / var if var > 0 else 0.0
    return s * A @ R + Q.mean(0)


def clip_metrics(tel_clip, idx, v, yr, n50):
    rows = np.minimum(2 * idx, n50 - 1)
    t = idx / FPS
    T = (n50 - 1) / 50.0
    lv, ly = tel_clip['lab_v'][rows], tel_clip['lab_yr'][rows]
    ok = np.abs(ly) < YR_MAX
    xy, h = integrate(t, v, yr)
    h_true = tel_clip['h'][rows] - tel_clip['h'][0]
    dist_true = float(tel_clip['cum'][rows[-1]])
    dist = float(((v[1:] + v[:-1]) / 2 * np.diff(t)).sum())
    t50 = np.arange(n50) / 50.0
    tq = PCT * T
    Q = np.stack([np.interp(tq, t50, tel_clip['xy'][:, 0]), np.interp(tq, t50, tel_clip['xy'][:, 1])], 1)
    P = np.stack([np.interp(tq, t, xy[:, 0]), np.interp(tq, t, xy[:, 1])], 1)
    L = max(float(tel_clip['cum'][-1]), 5.0)
    e_path = float(np.sqrt(((fit_similarity(P, Q) - Q) ** 2).sum(1).mean()) / L)
    true_xy = tel_clip['xy'][rows]
    return dict(yr_mae=float(np.abs(yr - ly)[ok].mean()) if ok.any() else np.nan,
                yr_bias=float((yr - ly)[ok].mean()) if ok.any() else np.nan,
                v_mae=float(np.abs(v - lv).mean()),
                v_mape=float((np.abs(v - lv) / np.maximum(lv, 5.0)).mean() * 100),
                drift_deg=float(np.rad2deg(abs(h[-1] - h_true[-1]))),
                drift_rms_deg=float(np.rad2deg(np.sqrt(((h - h_true) ** 2).mean()))),
                dist_err_m=abs(dist - dist_true), dist_err_pct=abs(dist - dist_true) / max(dist_true, 5.0) * 100,
                dist_bias_pct=(dist - dist_true) / max(dist_true, 5.0) * 100,
                end_err_m=float(np.hypot(*(xy[-1] - (true_xy[-1] - true_xy[0])))),
                e_path=e_path, s_path=float(np.clip(1 - e_path / 0.20, 0, 1)), turn_deg=float(np.rad2deg(abs(h_true[-1]))))


def summarise(rows, title=''):
    keys = ['yr_mae', 'yr_bias', 'v_mae', 'v_mape', 'drift_deg', 'drift_rms_deg', 'dist_err_m', 'dist_err_pct',
            'dist_bias_pct', 'end_err_m', 'e_path', 's_path']
    if not rows:
        print(title, 'no clips'); return {}
    out = {}
    print(f'--- {title} ({len(rows)} clips) ---')
    print(f'{"metric":15s} {"mean":>9s} {"median":>9s} {"p90":>9s}')
    for k in keys:
        a = np.array([r[k] for r in rows], float)
        a = a[np.isfinite(a)]
        out[k] = float(a.mean())
        print(f'{k:15s} {a.mean():9.3f} {np.median(a):9.3f} {np.percentile(a, 90):9.3f}')
    return out


def save_atomic(obj, path):
    torch.save(obj, path + '.tmp')
    os.replace(path + '.tmp', path)


def load_model(ckpt_path, device, use_ema=True):
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model = EgoNet(ck.get('arch', 'resnet34'), pretrained=False)
    sd = ck['ema'] if use_ema and ck.get('ema') is not None else ck['model']
    model.load_state_dict(sd)
    return model.to(device).eval().to(memory_format=torch.channels_last), ck


def log_mel(wav, sr, centres_s, n_fft=2048, n_mels=64, fmin=40.0, fmax=6000.0):
    wav = np.asarray(wav, np.float32)
    pad = n_fft // 2
    w = np.pad(wav, (pad, pad + n_fft))
    c = np.clip((np.asarray(centres_s) * sr).astype(np.int64), 0, len(wav))
    fr = w[c[:, None] + np.arange(n_fft)[None, :]] * np.hanning(n_fft)[None, :].astype(np.float32)
    P = np.abs(np.fft.rfft(fr, axis=1)) ** 2
    hz = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mel = lambda f: 2595.0 * np.log10(1 + f / 700.0)
    edges = 700.0 * (10 ** (np.linspace(mel(fmin), mel(fmax), n_mels + 2) / 2595.0) - 1)
    fb = np.zeros((n_mels, len(hz)), np.float32)
    for i in range(n_mels):
        lo, ce, hi = edges[i], edges[i + 1], edges[i + 2]
        fb[i] = np.clip(np.minimum((hz - lo) / (ce - lo), (hi - hz) / (hi - ce)), 0, None)
    M = np.log(P @ fb.T + 1e-8)
    return (M - M.mean()).astype(np.float16)
