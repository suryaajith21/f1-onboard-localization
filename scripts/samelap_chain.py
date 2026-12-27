import sys, os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
META = os.path.join(ROOT, 'data', 'meta')
pairs = pd.read_parquet(sys.argv[1])
truth = pd.read_parquet(os.path.join(META, 'train_truth.parquet'))[['clip_id', 'track', 'lap', 'L', 'fraction_start', 'fraction_end']]
laps = truth.merge(truth[truth.clip_id.isin(set(pairs.tr))][['track', 'lap']].drop_duplicates(), on=['track', 'lap'])
tel = pd.read_parquet(os.path.join(META, 'train_telemetry.parquet'), columns=['clip_id', 'track_fraction'])
tel = tel[tel.clip_id.isin(set(laps.clip_id))]
F = {c: g.track_fraction.values for c, g in tel.groupby('clip_id', sort=False)}
tix = truth.set_index('clip_id'); bylap = {k: g.clip_id.tolist() for k, g in laps.groupby(['track', 'lap'])}
off = {}
def same(fa, fb, k, L):
    n = min(len(fa), len(fb) - k)
    return n >= 25 and np.abs(fb[k:k + n] - fa[:n]).max() * L < 0.5
for ids in bylap.values():
    for a in ids:
        for b in ids:
            if a == b:
                continue
            fa, fb = F[a], F[b]; L = tix.L[a]
            if fb[0] <= fa[0] <= fb[-1]:
                k = int(np.argmin(np.abs(fb - fa[0])))
                if same(fa, fb, k, L):
                    off[(a, b)] = k
            elif fa[0] <= fb[0] <= fa[-1]:
                k = int(np.argmin(np.abs(fa - fb[0])))
                if same(fb, fa, k, L):
                    off[(a, b)] = -k
have = set(zip(pairs.test, pairs.tr)); rows = []
for _ in range(3):
    new = []
    for r in list(pairs.itertuples()) + [type('R', (), dict(test=t, tr=b, delta=d)) for t, b, d in rows]:
        key = (tix.track[r.tr], tix.lap[r.tr])
        for b2 in bylap.get(key, []):
            if (r.tr, b2) in off and (r.test, b2) not in have:
                have.add((r.test, b2)); new.append((r.test, b2, int(r.delta) + off[(r.tr, b2)]))
    if not new:
        break
    rows += new
ext = pd.DataFrame(rows, columns=['test', 'tr', 'delta'])
ext['psnr'] = 99.0; ext['mse'] = 0.0; ext['mse_side'] = 1.0
out = pd.concat([pairs, ext], ignore_index=True)
out.to_parquet(sys.argv[2]); print(f'{len(pairs)} verified pairs + {len(ext)} chained pairs -> {sys.argv[2]}')
