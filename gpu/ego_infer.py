import argparse, os, sys, time, glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ego_common import *


class ClipSet(Dataset):
    def __init__(self, root, split, clips, nfr, audio, step):
        self.root, self.split, self.clips, self.nfr, self.audio, self.step = root, split, clips, nfr, audio, step

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        c = self.clips[i]
        fr = []
        for j in range(self.nfr[c]):
            try:
                fr.append(read_frame(frame_path(self.root, self.split, c, j)))
            except Exception:
                break
        fr = torch.from_numpy(np.stack(fr)) if fr else torch.zeros((0, H, W, 3), dtype=torch.uint8)
        mel = None
        if self.audio:
            n = fr.shape[0]
            idx = np.arange(0, n, self.step)
            if n and idx[-1] != n - 1:
                idx = np.r_[idx, n - 1]
            mel = np.zeros((len(idx), 64), np.float16)
            try:
                import soundfile as sf
                wav, sr = sf.read(os.path.join(self.root, 'fe', self.split, c, 'audio.flac'), dtype='float32')
                if wav.ndim > 1:
                    wav = wav.mean(1)
                mel = log_mel(wav, sr, idx / FPS)
            except Exception:
                pass
        return c, fr, mel


def done_list(root, split):
    fs = [f for f in [os.path.join(root, f'done_{split}.tsv')] if os.path.exists(f)] or \
        glob.glob(os.path.join(root, 'fe', split, '_done*.tsv'))
    if not fs:
        return None
    s = set()
    for f in fs:
        for line in open(f):
            p = line.replace(',', '\t').split('\t')
            if p and p[0].strip() and p[0].strip() != 'clip_id':
                s.add(p[0].strip())
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/content/p5')
    ap.add_argument('--split', required=True, choices=['train', 'validation'])
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--hz', type=float, default=12.5, choices=[12.5, 25.0])
    ap.add_argument('--mask', default='none', choices=['none', 'car'])
    ap.add_argument('--no-tta', action='store_true')
    ap.add_argument('--features', action='store_true', help='also save 512-d per-step features for the sequence stage')
    ap.add_argument('--audio', action='store_true', help='also save per-step log-mel of the engine audio')
    ap.add_argument('--tag', default='')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--chunk', type=int, default=400)
    ap.add_argument('--max-clips', type=int, default=0)
    ap.add_argument('--only', default=None, help='text file of clip ids to restrict to')
    a = ap.parse_args()

    import pandas as pd
    if a.audio:
        try:
            import soundfile
        except ImportError:
            raise SystemExit('--audio needs the soundfile package: pip install soundfile')
    dev = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
    out = os.path.join(a.root, 'out'); os.makedirs(out, exist_ok=True)
    name = f'{a.split}' + (f'_{a.tag}' if a.tag else '')
    parts = os.path.join(out, f'ego_{name}_parts'); os.makedirs(parts, exist_ok=True)
    csv = 'train.csv' if a.split == 'train' else 'sample_submission.csv'
    order = list(pd.read_csv(os.path.join(a.root, 'meta', csv), usecols=['clip_id']).clip_id)
    if a.max_clips:
        order = order[:a.max_clips]
    if a.only:
        keep = set(open(a.only).read().split())
        order = [c for c in order if c in keep]
    step = 2 if a.hz == 12.5 else 1

    done = {}
    for f in sorted(glob.glob(os.path.join(parts, 'part_*.npz'))):
        z = np.load(f, allow_pickle=False)
        for c in z['clip_ids']:
            done[str(c)] = f
    nfr = count_frames(a.root, a.split, order)
    fin = done_list(a.root, a.split)
    if fin is not None and not any(c in fin for c in order if nfr[c] > 0):
        fin = None
    ready = [c for c in order if c not in done and nfr[c] >= 2 * SPAN + 2 and (fin is None or c in fin)]
    print(f'{a.split}: {len(order)} clips, {len(done)} already done, {len(ready)} to run, '
          f'{len(order) - len(done) - len(ready)} without finished frames', flush=True)

    if ready:
        model, ck = load_model(a.ckpt or os.path.join(out, 'ego_s1.pt'), dev)
        print(f'model {ck.get("arch")} trained {ck.get("minutes", 0):.0f} min, holdout {ck.get("holdout")}')
        dl = DataLoader(ClipSet(a.root, a.split, ready, nfr, a.audio, step), batch_size=None, shuffle=False,
                        num_workers=a.workers, prefetch_factor=2 if a.workers else None)
        buf = dict(ids=[], n=[], t=[], v=[], yr=[], f=[], m=[])
        t0 = time.time(); k = 0; pid = int(time.time())

        def flush():
            nonlocal buf, pid
            if not buf['ids']:
                return
            d = dict(clip_ids=np.array(buf['ids']), n=np.array(buf['n']), t=np.concatenate(buf['t']),
                     speed=np.concatenate(buf['v']), yaw_rate=np.concatenate(buf['yr']))
            if a.features:
                d['feat'] = np.concatenate(buf['f'])
            if a.audio:
                d['mel'] = np.concatenate(buf['m'])
            p = os.path.join(parts, f'part_{pid}.npz'); pid += 1
            np.savez(p + '.tmp.npz', **d); os.replace(p + '.tmp.npz', p)
            buf = dict(ids=[], n=[], t=[], v=[], yr=[], f=[], m=[])

        for c, fr, mel in dl:
            if fr.shape[0] < 2 * SPAN + 2:
                continue
            idx, v, yr, f = predict_clip_frames(model, fr, dev, step=step, mask=a.mask, tta=not a.no_tta, want_feat=a.features)
            buf['ids'].append(c); buf['n'].append(len(idx)); buf['t'].append((idx / FPS).astype(np.float32))
            buf['v'].append(v); buf['yr'].append(yr)
            if a.features:
                buf['f'].append(f)
            if a.audio:
                buf['m'].append(mel if mel is not None and len(mel) == len(idx) else np.zeros((len(idx), 64), np.float16))
            k += 1
            if k % a.chunk == 0:
                flush()
                el = time.time() - t0
                print(f'{k}/{len(ready)} clips, {k / el:.1f} clips/s, eta {(len(ready) - k) / (k / el) / 60:.1f} min', flush=True)
        flush()

    rec = {}
    files = sorted(glob.glob(os.path.join(parts, 'part_*.npz')))
    for fi, f in enumerate(files):
        z = np.load(f, allow_pickle=False)
        o = np.r_[0, np.cumsum(z['n'])]
        for i, c in enumerate(z['clip_ids']):
            rec[str(c)] = (fi, int(o[i]), int(o[i + 1]))
    ids = [c for c in order if c in rec]
    if not ids:
        print('nothing to merge'); return
    lens = np.array([rec[c][2] - rec[c][1] for c in ids])
    off = np.r_[0, np.cumsum(lens)].astype(np.int64)
    N = int(off[-1])
    T = np.zeros(N, np.float32); V = np.zeros(N, np.float32); Y = np.zeros(N, np.float32)
    feat = mel = None
    z0 = np.load(files[0], allow_pickle=False)
    if 'feat' in z0.files:
        feat = np.lib.format.open_memmap(os.path.join(out, f'feat_{name}.npy'), mode='w+', dtype=np.float16, shape=(N, z0['feat'].shape[1]))
    if 'mel' in z0.files:
        mel = np.lib.format.open_memmap(os.path.join(out, f'mel_{name}.npy'), mode='w+', dtype=np.float16, shape=(N, z0['mel'].shape[1]))
    pos = {c: i for i, c in enumerate(ids)}
    for fi, f in enumerate(files):
        z = np.load(f, allow_pickle=False)
        t, v, y = z['t'], z['speed'], z['yaw_rate']
        fz = z['feat'] if feat is not None and 'feat' in z.files else None
        mz = z['mel'] if mel is not None and 'mel' in z.files else None
        o = np.r_[0, np.cumsum(z['n'])]
        for i, c in enumerate(z['clip_ids']):
            c = str(c)
            if c not in pos or rec[c][0] != fi:
                continue
            s, e = off[pos[c]], off[pos[c] + 1]
            T[s:e] = t[o[i]:o[i + 1]]; V[s:e] = v[o[i]:o[i + 1]]; Y[s:e] = y[o[i]:o[i + 1]]
            if fz is not None:
                feat[s:e] = fz[o[i]:o[i + 1]]
            if mz is not None:
                mel[s:e] = mz[o[i]:o[i + 1]]
    if feat is not None:
        feat.flush()
    if mel is not None:
        mel.flush()
    dst = os.path.join(out, f'ego_{name}.npz')
    np.savez(dst + '.tmp.npz', clip_ids=np.array(ids), offsets=off, t=T, speed=V, yaw_rate=Y,
             hz=np.float32(a.hz), mask=np.array(a.mask))
    os.replace(dst + '.tmp.npz', dst)
    print(f'wrote {dst}: {len(ids)}/{len(order)} clips, {N} steps' + ('' if len(ids) == len(order) else '  (INCOMPLETE: rerun when the rest is extracted)'))


if __name__ == '__main__':
    main()
