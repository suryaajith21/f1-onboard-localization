import sys, argparse, unicodedata, pandas as pd, numpy as np
nfc = lambda s: unicodedata.normalize('NFC', str(s))
UN = {'dutch': '2025_dutch', 'miami': '2025_miami', 'sao': nfc('2025_são_paulo')}
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('base'); ap.add_argument('--unseen', default=None); ap.add_argument('--keep-unseen', default='all')
a = ap.parse_args()
b = pd.read_csv(a.base); b['track'] = b.track.map(nfc); cols = list(b.columns)
if a.unseen:
    u = pd.read_csv(a.unseen); u['track'] = u.track.map(nfc)
    b = pd.concat([b[~b.clip_id.isin(u.clip_id)], u[cols]], ignore_index=True)
if a.keep_unseen != 'all':
    keep = set() if a.keep_unseen == 'none' else {UN[k] for k in a.keep_unseen.split(',')}
    drop = b.track.isin(set(UN.values()) - keep)
    b.loc[drop, 'track'] = '2025_qatar'
    print('blanked', int(drop.sum()), 'rows')
s = pd.read_csv('data/meta/sample_submission.csv')
b = b.set_index('clip_id').loc[s.clip_id].reset_index()
assert len(b) == len(s) and not b[cols[2:]].isna().any().any()
b[cols].to_csv(a.out, index=False); print('wrote', a.out, len(b), b.track.nunique(), 'track labels')
