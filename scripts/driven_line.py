import os, sys, unicodedata
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scorer import PCT, path_error
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); META = f'{ROOT}/data/meta'
nfc = lambda s: unicodedata.normalize('NFC', str(s))


def rigid(A, B):
    ma, mb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ma).T @ (B - mb))
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, d]) @ Vt
    return (A - ma) @ R + mb


def offsets(tel, tr, tracks, laps=None, sub=5):
    out = {}
    for name, g in tr.groupby('track'):
        tk = tracks[name]; nb = len(tk['frac'])
        acc = [[] for _ in range(nb)]
        ox, oy, ob = [], [], []
        for cid, lap in zip(g.clip_id, g.lap):
            if laps is not None and lap not in laps:
                continue
            c = tel[cid]
            f = c[2][::sub]; A = np.stack([c[0][::sub], c[1][::sub]], 1)
            B = np.stack([np.interp(f, tk['frac'], tk['x']), np.interp(f, tk['frac'], tk['y'])], 1)
            D = rigid(A, B) - B
            ob.append(np.rint(f * (nb - 1)).astype(int)); ox.append(D[:, 0]); oy.append(D[:, 1])
        ob = np.concatenate(ob); ox = np.concatenate(ox); oy = np.concatenate(oy)
        df = pd.DataFrame(dict(b=ob, x=ox, y=oy)).groupby('b').median().reindex(np.arange(nb))
        df = df.interpolate(limit=3, limit_direction='both').fillna(0.0).rolling(5, center=True, min_periods=1).mean()
        out[name] = (tk['x'] + df.x.values, tk['y'] + df.y.values)
    return out


def load():
    import seen_fit as sf
    tracks = sf.load_tracks()
    tt = pd.read_parquet(f'{META}/train_truth.parquet'); tt['track'] = tt.track.map(nfc)
    tel = pd.read_parquet(f'{META}/train_telemetry.parquet', columns=['clip_id', 'x_m', 'y_m', 'track_fraction'])
    d = {cid: (g.x_m.values, g.y_m.values, g.track_fraction.values) for cid, g in tel.groupby('clip_id', sort=False)}
    return tracks, tt, d


if __name__ == '__main__':
    tracks, tt, tel = load()
    if len(sys.argv) > 1 and sys.argv[1] == 'cv':
        rng = np.random.default_rng(0)
        laps = tt.lap.unique(); test = set(rng.choice(laps, len(laps) // 4, replace=False).tolist())
        line = offsets(tel, tt, tracks, laps=set(laps.tolist()) - test)
        q = tt[tt.lap.isin(test)]
        res = []
        for name, g in q.groupby('track'):
            tk = tracks[name]
            F = g[[f'tf{i}' for i in range(1, 7)]].values
            Q = g[[f't{a}{i}' for i in range(1, 7) for a in 'xy']].values.reshape(-1, 6, 2)
            for lab, (X, Y) in (('map', (tk['x'], tk['y'])), ('driven', line[name])):
                Pm = np.stack([np.interp(F, tk['frac'], X), np.interp(F, tk['frac'], Y)], -1)
                e = path_error(Pm, Q, g.path_len.values)
                res.append(pd.DataFrame(dict(track=name, kind=lab, s_path=np.clip(1 - e / 0.2, 0, 1))))
        r = pd.concat(res)
        print(r.groupby(['track', 'kind']).s_path.mean().unstack().round(4).to_string())
        print('track-weighted s_path at the true fractions:', r.groupby(['kind', 'track']).s_path.mean().groupby('kind').mean().round(4).to_dict())
    else:
        line = offsets(tel, tt, tracks)
        d = {}
        for k, (x, y) in line.items():
            d[k + '|x'] = x; d[k + '|y'] = y
        np.savez(f'{META}/driven_line.npz', names=np.array(list(line), dtype=np.str_), **d)
        print('wrote driven_line.npz for', len(line), 'tracks')
