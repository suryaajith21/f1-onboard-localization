import os, sys, subprocess
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'data', 'mp4', 'validation')
out = os.path.join(ROOT, 'data', 'meta', 'validation_durations.csv')
old = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame(columns=['clip_id', 'n_frames', 'duration_s'])
have = set(old.clip_id)
todo = [f for f in sorted(os.listdir(src)) if f.endswith('.mp4') and f[:-4] not in have]


def probe(f):
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=nb_frames',
                        '-of', 'csv=p=0', os.path.join(src, f)], capture_output=True, text=True)
    try:
        n = int(r.stdout.strip().split(',')[0])
    except ValueError:
        return None
    return dict(clip_id=f[:-4], n_frames=n, duration_s=(n - 1) / 50)


with ThreadPoolExecutor(8) as ex:
    rows = [r for r in ex.map(probe, todo) if r]
df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True) if rows else old
df['duration_s'] = df.duration_s.astype(float)
df.to_csv(out, index=False)
print(f'{len(df)} clips with durations ({len(rows)} new, {len(todo) - len(rows)} unreadable) -> {out}')
if len(df):
    print(df.duration_s.describe().round(2).to_string())
