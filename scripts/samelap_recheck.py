import sys, os, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import samelap_verify as V
pairs = pd.read_parquet(sys.argv[1]).reset_index(drop=True)
dur = pd.read_csv(os.path.join(ROOT, 'data/meta/validation_durations.csv')).set_index('clip_id').duration_s
trd = pd.read_csv(os.path.join(ROOT, 'data/meta/train.csv')).set_index('clip_id').n_samples
H = V.H; R = 3


def check(r):
    try:
        d = int(r.delta); nT = int(round(dur[r.test] * 50)) + 1; lo, hi = max(0, -d), min(nT - 1, int(trd[r.tr]) - 1 - d)
        n_lo, n_hi = int(np.ceil((lo - 4) / 10)), int(np.floor((hi - 4) / 10))
        if n_hi < n_lo:
            return (r.Index, 0, np.nan, hi - lo + 1)
        picks = sorted(set([n_lo + (n_hi - n_lo) // 5, n_lo + 4 * (n_hi - n_lo) // 5])); good = 0; worst = np.inf
        for n0 in picks:
            fs = 10 * n0 + 4; g0 = fs + d; a = max(g0 - R, 0)
            tr = V.train_frames(r.tr, a, 2 * R + 1 - (a - (g0 - R)))
            if len(tr) == 0:
                continue
            te = V.test_frame(r.test, n0)[:int(H * 0.55)]
            mse = ((tr[:, :int(H * 0.55)] - te[None]) ** 2).mean((1, 2)); j = int(mse.argmin())
            ps = 10 * np.log10(255 ** 2 / max(mse[j], 1e-6))
            if a + j - fs == d and ps >= 28:
                good += 1
            worst = min(worst, ps if a + j - fs == d else 0.0)
        return (r.Index, good - len(picks), worst, hi - lo + 1)
    except Exception:
        return (r.Index, -9, np.nan, 0)


with ThreadPoolExecutor(9) as ex:
    res = list(ex.map(check, pairs.itertuples()))
r = pd.DataFrame(res, columns=['i', 'miss', 'psnr2', 'overlap']).set_index('i')
out = pairs.join(r); out.to_parquet(sys.argv[2])
print('pairs', len(out), 'confirmed on every extra frame', int((out.miss == 0).sum()), 'failed', int((out.miss < 0).sum()))
print(out.groupby(pd.cut(out.psnr, [0, 28, 30, 32, 34, 60]), observed=True).agg(n=('miss', 'size'), confirmed=('miss', lambda x: (x == 0).mean())).round(3).to_string())
