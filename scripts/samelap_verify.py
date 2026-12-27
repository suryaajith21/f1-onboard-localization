import sys, os, subprocess, argparse, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H = 224, 126; HALF = 8


def train_frames(clip, a, n):
    mp4 = os.path.join(ROOT, 'data', 'mp4', 'train', clip + '.mp4')
    cmd = ['ffmpeg', '-v', 'error', '-threads', '2', '-ss', f'{max(a / 50 - 0.004, 0):.3f}', '-i', mp4, '-frames:v', str(n),
           '-vf', f'scale={W}:{H},format=gray', '-f', 'rawvideo', '-']
    raw = subprocess.run(cmd, capture_output=True).stdout
    k = len(raw) // (W * H)
    return np.frombuffer(raw[:k * W * H], np.uint8).reshape(k, H, W).astype(np.float32)


def test_frame(clip, n0):
    f = os.path.join(ROOT, 'data', 'frames', 'validation', clip, f'{n0 + 1:04d}.jpg')
    return np.asarray(Image.open(f).convert('L').resize((W, H), Image.BILINEAR), np.float32)


def check(r):
    try:
        n0 = int((r.f0 + r.f1) // 2); fs = 10 * n0 + 4; g0 = fs - 10 * int(r.m)
        a = max(g0 - HALF, 0); tr = train_frames(r.tr, a, 2 * HALF + 1 - (a - (g0 - HALF)))
        if len(tr) == 0:
            return (r.Index, np.nan, np.nan, np.nan, np.nan, 0)
        te = test_frame(r.test, n0)[:int(H * 0.55)]
        mse = ((tr[:, :int(H * 0.55)] - te[None]) ** 2).mean((1, 2))
        j = int(mse.argmin()); delta = a + j - fs
        side = min(mse[j - 1] if j > 0 else np.inf, mse[j + 1] if j + 1 < len(mse) else np.inf)
        return (r.Index, delta, float(mse[j]), float(side), float(np.median(mse)), len(tr))
    except Exception as e:
        return (r.Index, np.nan, np.nan, np.nan, np.nan, -1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cands'); ap.add_argument('out'); ap.add_argument('--workers', type=int, default=10); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    c = pd.read_parquet(a.cands).sort_values('smax', ascending=False).reset_index(drop=True)
    if a.limit:
        c = c.head(a.limit)
    res = []
    with ThreadPoolExecutor(a.workers) as ex:
        for i, o in enumerate(ex.map(check, c.itertuples())):
            res.append(o)
            if (i + 1) % 1000 == 0:
                print(i + 1, 'of', len(c), flush=True)
    r = pd.DataFrame(res, columns=['i', 'delta', 'mse', 'mse_side', 'mse_med', 'ntr']).set_index('i')
    c = c.join(r); c['psnr'] = 10 * np.log10(255 ** 2 / np.maximum(c.mse, 1e-6))
    c.to_parquet(a.out); print('wrote', a.out, len(c))
