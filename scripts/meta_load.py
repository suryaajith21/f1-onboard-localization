import pandas as pd, numpy as np, glob, os
D=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'meta')
def load():
    tr=pd.read_csv(f'{D}/train.csv')
    pq=f'{D}/train_telemetry.parquet'
    if os.path.exists(pq): tel=pd.read_parquet(pq)
    else:
        tel=pd.read_csv(f'{D}/train_telemetry.csv'); tel.to_parquet(pq)
    tracks={}
    for f in glob.glob(f'{D}/tracks/*.csv'):
        t=pd.read_csv(f); tracks[t.track.iloc[0]]=t
    return tr,tel,tracks
def track_len(t):
    return float(np.hypot(np.diff(t.x_m),np.diff(t.y_m)).sum())
