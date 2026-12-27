import argparse, os, sys, unicodedata
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
META = os.path.join(ROOT, 'data', 'meta')
XY = [f'{a}{i}' for i in range(1, 7) for a in 'xy']
COLS = ['clip_id', 'track', 'fraction_start', 'fraction_end'] + XY
DECOY = '2025_saudi_arabian'
nfc = lambda s: unicodedata.normalize('NFC', str(s))


def map_ids():
    ids = []
    for f in os.listdir(os.path.join(META, 'tracks')):
        ids.append(nfc(pd.read_csv(os.path.join(META, 'tracks', f), usecols=['track'], nrows=1).track.iloc[0]))
    return sorted(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--seen', default=os.path.join(ROOT, 'data', 'pred', 'seen_pred.parquet'))
    ap.add_argument('--unseen', default=None); ap.add_argument('--no-unseen', action='store_true')
    a = ap.parse_args()
    sample = pd.read_csv(os.path.join(META, 'sample_submission.csv'))
    seen = pd.read_parquet(a.seen)
    seen['track'] = seen.track.map(nfc)
    train_tracks = sorted(pd.read_csv(os.path.join(META, 'train.csv')).track.map(nfc).unique())
    un = None
    if not a.no_unseen:
        if a.unseen:
            un = pd.read_parquet(a.unseen) if a.unseen.endswith('.parquet') else pd.read_csv(a.unseen)
        else:
            try:
                from unseen import predict_unseen
                un = predict_unseen()
            except Exception as e:
                print(f'WARNING: no unseen predictions ({type(e).__name__}: {e}); every clip uses the seen route')
    seen['route'] = 'seen'
    df = seen[COLS + ['route']].copy()
    if un is not None and len(un):
        un = un.copy(); un['track'] = un.track.map(nfc); un['route'] = 'unseen'
        un = un.drop_duplicates('clip_id')
        df = pd.concat([df[~df.clip_id.isin(un.clip_id)], un[COLS + ['route']]], ignore_index=True)
    miss = sample[~sample.clip_id.isin(df.clip_id)].clip_id
    if len(miss):
        print(f'WARNING: {len(miss)} clips have no prediction; filled with a placeholder on {train_tracks[0]}')
        fill = pd.DataFrame({'clip_id': miss.values, 'track': train_tracks[0], 'fraction_start': 0.0, 'fraction_end': 0.05,
                             'route': 'missing'})
        for i in range(1, 7):
            fill[f'x{i}'] = float(i); fill[f'y{i}'] = 0.0
        df = pd.concat([df, fill], ignore_index=True)
    df = df.set_index('clip_id').reindex(sample.clip_id).reset_index()
    valid = set(map_ids())
    bad_track = ~df.track.isin(valid)
    assert not bad_track.any(), f'unknown track ids: {df.track[bad_track].unique()[:5]}'
    dec = (df.track == DECOY)
    if dec.any():
        print(f'WARNING: {int(dec.sum())} clips assigned to the decoy map {DECOY} (routes: {df.route[dec].value_counts().to_dict()})')
    fs = pd.to_numeric(df.fraction_start, errors='coerce').fillna(0.0).clip(0, 1 - 1e-4)
    fe = pd.to_numeric(df.fraction_end, errors='coerce').fillna(1.0).clip(0, 1)
    fe = np.maximum(fe, fs + 1e-4)
    n_fix = int(((fs != df.fraction_start) | (fe != df.fraction_end)).sum())
    df['fraction_start'] = fs.round(6); df['fraction_end'] = fe.round(6)
    xy = df[XY].apply(pd.to_numeric, errors='coerce').values.astype(float)
    badxy = ~np.isfinite(xy).all(1)
    if badxy.any():
        line = np.stack([np.arange(1, 7), np.zeros(6)], 1).reshape(-1).astype(float)
        xy[badxy] = line
    df[XY] = np.round(xy, 3)
    out = df[COLS]
    assert list(out.columns) == list(sample.columns), 'column mismatch with sample_submission'
    assert len(out) == len(sample) == 10440 and out.shape[1] == 16, out.shape
    assert out.clip_id.is_unique and (out.clip_id.values == sample.clip_id.values).all()
    assert not out.isna().any().any() and (out.track.str.len() > 0).all()
    assert ((out.fraction_start >= 0) & (out.fraction_end <= 1) & (out.fraction_end > out.fraction_start)).all()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_csv(a.out, index=False)
    chk = pd.read_csv(a.out)
    assert chk.shape == (10440, 16) and not chk.isna().any().any()
    d = df.groupby('track').agg(n=('clip_id', 'size'), unseen_route=('route', lambda r: int((r == 'unseen').sum())),
                                span_frac_med=('fraction_end', 'median'))
    d['span_frac_med'] = (df.fraction_end - df.fraction_start).groupby(df.track).median()
    d['in_train'] = d.index.isin(train_tracks)
    lines = [f'submission {a.out}: {len(out)} rows, {out.shape[1]} columns, {out.track.nunique()} tracks',
             f'routes: {df.route.value_counts().to_dict()}; fractions clipped/fixed: {n_fix}; path points replaced: {int(badxy.sum())}',
             d.round(4).to_string()]
    if 'seen_score' in seen:
        s = seen.set_index('clip_id').reindex(df.clip_id)
        thr = float(seen.seen_thr.iloc[0]) if 'seen_thr' in seen else float('nan')
        low = (s.seen_score.values < thr)
        r = df.route.values
        lines.append(f'seen_score threshold {thr:.3f}: below & unseen route {int((low & (r == "unseen")).sum())}, '
                     f'below & seen route {int((low & (r == "seen")).sum())} (would score 0 if truly unseen), '
                     f'above & unseen route {int((~low & (r == "unseen")).sum())} (check)')
    if 'route_hint' in seen:
        h = seen.set_index('clip_id').route_hint.reindex(df.clip_id).fillna('missing').values
        lines.append('route actually used vs seen_fit route_hint: ' + str(pd.crosstab(df.route.values, h).to_dict()))
    txt = '\n'.join(lines)
    print(txt)
    open(os.path.splitext(a.out)[0] + '_diag.txt', 'w').write(txt + '\n')


if __name__ == '__main__':
    main()
