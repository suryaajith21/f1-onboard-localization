import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from meta_load import *
from scorer import PCT, XY
tr, tel, tracks = load()
L = {k: track_len(v) for k, v in tracks.items()}
newlap = (tr.track != tr.track.shift()) | (tr.fraction_start < tr.fraction_start.shift() - 0.02)
tr['lap'] = newlap.cumsum()
rows = []
for cid, g in tel.groupby('clip_id', sort=False):
    t = g.t_s.values; x = g.x_m.values; y = g.y_m.values
    T = t[-1]
    tq = PCT * T
    px = np.interp(tq, t, x); py = np.interp(tq, t, y)
    seg = np.hypot(np.diff(x), np.diff(y))
    pl = seg.sum()
    cum = np.r_[0, np.cumsum(seg)]
    pl6 = np.interp(tq[-1], t, cum) - np.interp(tq[0], t, cum)
    fq = np.interp(tq, t, g.track_fraction.values)
    r = dict(clip_id=cid, path_len=pl, path_len_six=pl6, T_tel=T, v_mean=g.speed_mps.mean(), v_min=g.speed_mps.min(),
             v_max=g.speed_mps.max(), dhead=g.heading_deg.values[-1], habs=np.abs(np.diff(g.heading_deg.values)).sum(),
             f0=g.track_fraction.values[0], f1=g.track_fraction.values[-1])
    for i in range(6):
        r[f'tx{i+1}'] = px[i]; r[f'ty{i+1}'] = py[i]; r[f'tf{i+1}'] = fq[i]
    rows.append(r)
tt = tr.merge(pd.DataFrame(rows), on='clip_id')
tt['L'] = tt.track.map(L)
tt.to_parquet(f'{D}/train_truth.parquet')
print(tt.shape)
print(tt[['duration_s', 'T_tel', 'path_len', 'path_len_six', 'v_mean', 'dhead', 'habs']].describe().T.to_string())
print('f0 vs fraction_start maxdiff', (tt.f0 - tt.fraction_start).abs().max(), 'f1 vs end', (tt.f1 - tt.fraction_end).abs().max())
print('span_m vs path_len: ', ((tt.fraction_end - tt.fraction_start) * tt.L - tt.path_len).describe().to_string())
