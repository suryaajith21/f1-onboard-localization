import argparse, os, time, math, sys
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, get_worker_info
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ego_common import *
from ego_infer import done_list


class TripletSet(Dataset):

    def __init__(self, root, clips, nfr, tel, pos, rng, shift=(8, 6)):
        self.root, self.clips, self.tel, self.shift = root, clips, tel, shift
        n = np.array([nfr[c] for c in clips]) - 2 * SPAN
        u = (rng.random((len(clips), 1)) + np.arange(pos)[None, :]) / pos
        j = SPAN + np.minimum((u * n[:, None]).astype(np.int64), n[:, None] - 1)
        ci = np.repeat(np.arange(len(clips)), pos)
        p = rng.permutation(len(ci))
        self.ci, self.j = ci[p], j.reshape(-1)[p]
        self.rng = None

    def __len__(self):
        return len(self.ci)

    def __getitem__(self, i):
        if self.rng is None:
            wi = get_worker_info()
            self.rng = np.random.default_rng((wi.seed if wi else int(time.time() * 1e6)) % (2 ** 32))
        r = self.rng
        c, j = self.clips[self.ci[i]], int(self.j[i])
        try:
            fr = np.stack([read_frame(frame_path(self.root, 'train', c, j + o)) for o in OFFS])
            wy = 1.0
        except Exception:
            fr = np.zeros((len(OFFS), H, W, 3), np.uint8); wy = -1.0
        dx = int(r.integers(-self.shift[0], self.shift[0] + 1)); dy = int(r.integers(-self.shift[1], self.shift[1] + 1))
        if dx or dy:
            fr = np.pad(fr, ((0, 0), (abs(dy), abs(dy)), (abs(dx), abs(dx)), (0, 0)), mode='edge')
            fr = fr[:, abs(dy) + dy:abs(dy) + dy + H, abs(dx) + dx:abs(dx) + dx + W]
        t = self.tel.clip(c)
        row = min(2 * j, len(t['lab_v']) - 1)
        v, yr = float(t['lab_v'][row]), float(t['lab_yr'][row])
        if wy > 0 and abs(yr) >= YR_MAX:
            wy = 0.0
        return torch.from_numpy(np.ascontiguousarray(fr)), torch.tensor([v / V_SCALE, np.clip(yr, -YR_MAX, YR_MAX) / Y_SCALE, wy],
                                                                      dtype=torch.float32)


class ClipSet(Dataset):

    def __init__(self, root, split, clips, nfr):
        self.root, self.split, self.clips, self.nfr = root, split, clips, nfr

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
        if not fr:
            return c, torch.zeros((0, H, W, 3), dtype=torch.uint8)
        return c, torch.from_numpy(np.stack(fr))


def gpu_augment(fr, y, p_mask, train=True):
    dev = fr.device
    B = fr.shape[0]
    x = fr.movedim(-1, 2).float().div_(255.0)
    if train:
        c = torch.empty(B, 1, 1, 1, 1, device=dev).uniform_(0.75, 1.3)
        b = torch.empty(B, 1, 1, 1, 1, device=dev).uniform_(-0.12, 0.12)
        g = torch.empty(B, 1, 1, 1, 1, device=dev).uniform_(0.7, 1.4)
        x = ((x.clamp_min(1e-4) ** g - 0.5) * c + 0.5 + b).clamp_(0, 1)
        sat = torch.empty(B, 1, 1, 1, 1, device=dev).uniform_(0.5, 1.3)
        gray = x.mean(2, keepdim=True)
        x = (gray + (x - gray) * sat).clamp_(0, 1)
    m = torch.tensor(MEAN, device=dev).view(1, 1, 3, 1, 1); s = torch.tensor(STD, device=dev).view(1, 1, 3, 1, 1)
    x = ((x - m) / s).flatten(1, 2)
    if train:
        flip = torch.rand(B, device=dev) < 0.5
        x = torch.where(flip.view(B, 1, 1, 1), torch.flip(x, dims=[-1]), x)
        y = y.clone()
        y[:, 1] = torch.where(flip, -y[:, 1], y[:, 1])
        mk = torch.rand(B, device=dev) < p_mask
        x[:, :, CAR_ROW:, :] = torch.where(mk.view(B, 1, 1, 1), torch.zeros((), device=dev), x[:, :, CAR_ROW:, :])
    return x.contiguous(memory_format=torch.channels_last), y


def loss_fn(o, y):
    ok = (y[:, 2] >= 0).float(); wy = (y[:, 2] > 0).float()
    lv = (F.smooth_l1_loss(o[:, 0], y[:, 0], beta=0.03, reduction='none') * ok).sum() / ok.sum().clamp_min(1)
    ly = (F.smooth_l1_loss(o[:, 1], y[:, 1], beta=0.05, reduction='none') * wy).sum() / wy.sum().clamp_min(1)
    return lv + ly, lv.detach(), ly.detach()


@torch.no_grad()
def evaluate(model, root, split, clips, nfr, tel, device, workers, masks=('none', 'car'), step=2, tta=True, title=''):
    model.eval()
    dl = DataLoader(ClipSet(root, split, clips, nfr), batch_size=None, shuffle=False, num_workers=workers)
    res = {m: [] for m in masks}
    per_track = {}
    for c, fr in dl:
        if fr.shape[0] < 2 * SPAN + 2:
            continue
        for m in masks:
            idx, v, yr, _ = predict_clip_frames(model, fr, device, step=step, mask=m, tta=tta)
            r = clip_metrics(tel.clip(c), idx, v, yr, tel.n50(c))
            res[m].append(r)
            if m == masks[0]:
                per_track.setdefault(tel.tracks[tel.idx[c]], []).append(r)
    out = {}
    for m in masks:
        out[m] = summarise(res[m], f'{title} mask={m} tta={tta} step={step}')
    for trk, rows in sorted(per_track.items()):
        a = lambda k: float(np.nanmean([r[k] for r in rows]))
        print(f'  {trk:24s} n={len(rows):4d} yr_mae={a("yr_mae"):.2f} v_mape={a("v_mape"):.1f}% drift={a("drift_deg"):.1f}deg '
              f'dist={a("dist_err_pct"):.1f}% e_path={a("e_path"):.4f} s_path={a("s_path"):.3f}')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/content/p5')
    ap.add_argument('--arch', default='resnet34')
    ap.add_argument('--holdout', default='', help='comma-separated circuits kept out of training for validation')
    ap.add_argument('--minutes', type=float, default=90)
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--lr', type=float, default=6e-4)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--p-mask', type=float, default=0.5, help='probability of blanking the car in training')
    ap.add_argument('--ckpt-min', type=float, default=4)
    ap.add_argument('--eval-min', type=float, default=15)
    ap.add_argument('--val-clips', type=int, default=240)
    ap.add_argument('--ema', type=float, default=0.999)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--eval-only', action='store_true')
    ap.add_argument('--no-pretrained', action='store_true')
    ap.add_argument('--name', default='ego_s1')
    ap.add_argument('--pos-per-clip', type=int, default=16, help='training positions drawn from each clip per epoch')
    ap.add_argument('--min-clips', type=int, default=1500, help='wait until this many train clips are extracted')
    a = ap.parse_args()

    dev = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
    amp = dev.type == 'cuda'
    torch.backends.cudnn.benchmark = True
    os.makedirs(os.path.join(a.root, 'out'), exist_ok=True)
    ck_path = os.path.join(a.root, 'out', a.name + '.pt')

    tel = Telemetry(a.root)
    hold = [s.strip() for s in a.holdout.split(',') if s.strip()]
    unknown = [h for h in hold if h not in set(tel.tracks)]
    if unknown:
        raise SystemExit(f'unknown holdout circuits {unknown}; have {sorted(set(tel.tracks))}')
    trk = dict(zip(tel.clips, tel.tracks))
    nfr, seen_bad = {}, set()

    def refresh():
        fin = done_list(a.root, 'train')
        cand = [c for c in tel.clips if c not in nfr and (fin is None or c in fin)]
        if cand:
            nj = count_frames(a.root, 'train', cand)
            for c in cand:
                exp = (tel.n50(c) + 1) // 2
                if nj[c] >= exp - 1 and nj[c] >= 2 * SPAN + 2:
                    nfr[c] = min(nj[c], exp)
                elif nj[c] > 0 and fin is not None:
                    seen_bad.add(c)
        tr_ = [c for c in tel.clips if c in nfr and trk[c] not in hold]
        ho_ = [c for c in tel.clips if c in nfr and trk[c] in hold]
        return tr_, ho_

    def pick_val(tr_, ho_):
        rng = np.random.default_rng(0)
        if ho_:
            by = {}
            for c in ho_:
                by.setdefault(trk[c], []).append(c)
            per = max(1, a.val_clips // len(by))
            return [c for t in sorted(by) for c in rng.choice(by[t], min(per, len(by[t])), replace=False)], 'HELD-OUT circuits'
        return list(rng.choice(tr_, min(a.val_clips, len(tr_)), replace=False)), 'in-sample clips (no holdout available; optimistic)'

    tr_clips, ho_clips = refresh()
    while len(tr_clips) < a.min_clips and not a.eval_only:
        if done_list(a.root, 'train') is None:
            break
        print(f'{len(tr_clips)} train clips ready, waiting for {a.min_clips} ...', flush=True)
        time.sleep(60)
        tr_clips, ho_clips = refresh()
    if not tr_clips:
        raise SystemExit('no train clips with frames under ' + os.path.join(a.root, 'fe', 'train'))
    print(f'clips ready {len(nfr)}/{len(tel.clips)} (short folders {len(seen_bad)}); train {len(tr_clips)}, held out {len(ho_clips)} on {hold}')
    val, val_title = pick_val(tr_clips, ho_clips)

    model = EgoNet(a.arch, pretrained=not a.no_pretrained).to(dev).to(memory_format=torch.channels_last)
    ema = EgoNet(a.arch, pretrained=False).to(dev).to(memory_format=torch.channels_last)
    ema.load_state_dict(model.state_dict())
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    used, step, last_eval = 0.0, 0, 0.0
    if (a.resume or a.eval_only) and os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model']); ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['opt']); scaler.load_state_dict(ck['scaler'])
        used, step, last_eval = ck['minutes'], ck['step'], ck.get('last_eval', 0.0)
        if ck.get('holdout', hold) != hold:
            print('WARNING: checkpoint was trained with holdout', ck.get('holdout'), 'but this run uses', hold)
        print(f'resumed {ck_path}: {used:.1f} min used, step {step}')
    elif a.eval_only:
        raise SystemExit('no checkpoint to evaluate')

    def save():
        save_atomic(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                         minutes=used, step=step, last_eval=last_eval, arch=a.arch, holdout=hold, args=vars(a)), ck_path)

    if a.eval_only:
        evaluate(ema, a.root, 'train', val, nfr, tel, dev, a.workers, title=val_title)
        return

    warm = 300
    t0 = time.time(); base_used = used; last_ck = used; seen = 0; t_log = time.time(); agg = np.zeros(3); n_agg = 0
    rng = np.random.default_rng(int(time.time()))
    epoch = 0; stop = False
    while not stop:
        if epoch:
            tr_clips, ho_clips = refresh()
        ds = TripletSet(a.root, tr_clips, nfr, tel, a.pos_per_clip, rng)
        dl = DataLoader(ds, batch_size=a.bs, shuffle=False, num_workers=a.workers, pin_memory=amp, drop_last=True,
                        prefetch_factor=4 if a.workers > 0 else None)
        print(f'epoch {epoch}: {len(tr_clips)} train clips, {len(ds)} samples', flush=True)
        epoch += 1
        model.train()
        for fr, y in dl:
            used = base_used + (time.time() - t0) / 60
            if used >= a.minutes:
                stop = True
                break
            prog = used / a.minutes
            lr = a.lr * min(1.0, (step + 1) / warm) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * prog)))
            for g in opt.param_groups:
                g['lr'] = lr
            fr = fr.to(dev, non_blocking=True); y = y.to(dev, non_blocking=True)
            x, y = gpu_augment(fr, y, a.p_mask)
            with torch.autocast(device_type=dev.type, enabled=amp):
                o, _ = model(x)
            loss, lv, ly = loss_fn(o.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update()
            step += 1; seen += fr.shape[0]
            d = min(a.ema, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(d).add_(pm.detach(), alpha=1 - d)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            agg += [loss.item(), lv.item(), ly.item()]; n_agg += 1
            if time.time() - t_log > 60 or step == 5:
                print(f'[{used:6.1f}/{a.minutes:.0f} min] step {step} lr {lr:.2e} loss {agg[0]/n_agg:.4f} '
                      f'(speed {agg[1]/n_agg:.4f}, yaw {agg[2]/n_agg:.4f}) {seen/(time.time()-t0):.0f} samples/s', flush=True)
                agg[:] = 0; n_agg = 0; t_log = time.time()
            if used - last_ck >= a.ckpt_min:
                save(); last_ck = used
            if used - last_eval >= a.eval_min:
                last_eval = used
                te = time.time()
                val, val_title = pick_val(tr_clips, ho_clips)
                evaluate(ema, a.root, 'train', val[::4] if len(val) > 80 else val, nfr, tel, dev, min(a.workers, 4), masks=('none',),
                         title=f'{val_title} @ {used:.0f} min (subset)')
                t0 += time.time() - te
                model.train()
        if len(ds) < a.bs:
            raise SystemExit('fewer samples than one batch; lower --bs')
    tr_clips, ho_clips = refresh()
    val, val_title = pick_val(tr_clips, ho_clips)
    used = max(used, a.minutes) if step > 0 else used
    save()
    print(f'training done: {step} steps, {seen} samples')
    evaluate(ema, a.root, 'train', val, nfr, tel, dev, a.workers, title=val_title)
    print('checkpoint:', ck_path)


if __name__ == '__main__':
    main()
