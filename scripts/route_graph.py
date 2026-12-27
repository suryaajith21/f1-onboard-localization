import sys, numpy as np, pandas as pd
from scipy.sparse import coo_matrix
pred, xm, out = sys.argv[1:4]
x = np.load(xm); ids = x['val_clip_ids'].astype(str); qc = x['q_clip']; xc = x['xm_clip'].astype(int); xs = x['xm_sim'].astype(np.float32)
p = pd.read_parquet(pred).set_index('clip_id').reindex(ids); n = len(ids)
m = (xc >= 0) & (xs > 0.90)
A = coo_matrix(((xs[m] - 0.90).astype(float), (np.repeat(qc, xc.shape[1]).reshape(xc.shape)[m], xc[m])), shape=(n, n)).tocsr(); A = A + A.T
deg = np.asarray(A.sum(1)).ravel()
s = p.seen_score.values; good = ((p.inlier_frac >= 0.6) & (p.margin >= 0.7)).values
rule = ((s < 0.80) & ~good) | ((s >= 0.80) & (s < 0.83) & (p.inlier_frac.values < 0.5) & (p.margin.values < 0.6))
seen0 = (s >= 0.87) & good; un0 = (s < 0.76) & ~good
f0 = np.where(seen0, 1.0, np.where(un0, -1.0, 0.0)); f = f0.copy()
for _ in range(30):
    f = np.where(seen0 | un0, f0, A @ f / np.maximum(deg, 1e-9))
final = np.where(f < -0.5, True, np.where(f > 0.5, False, rule))
open(out, 'w').write('\n'.join(ids[final]))
print(f'rule: {int(rule.sum())} unseen; graph moved {int((final & ~rule).sum())} clips to unseen and {int((~final & rule).sum())} back to seen; final {int(final.sum())}')
