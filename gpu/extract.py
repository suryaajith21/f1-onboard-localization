import argparse, os, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

REPO = "https://huggingface.co/datasets/pxndey/csgy6643-p5/resolve/main/"
SIZES = {"validation": 115590338048, "train": 171842782208}
FC = ("[0:v]split=2[a][b];[a]fps=25,scale=320:180[e];"
      "[b]fps=5,crop=iw:ih/2:0:0,scale=784:224[r]")


def run_ffmpeg(mp4s, des, drs, hw):
    pre = ["-hwaccel", "cuda", "-c:v", "h264_cuvid", "-resize", "896x504"] if hw else ["-threads", "1"]
    cmd = ["ffmpeg", "-v", "error", "-y"]
    for m in mp4s:
        cmd += [*pre, "-i", m]
    fc = ";".join(f"[{k}:v]split=2[a{k}][b{k}];[a{k}]fps=25,scale=320:180[e{k}];"
                  f"[b{k}]fps=5,crop=iw:ih/2:0:0,scale=784:224[r{k}]" for k in range(len(mp4s)))
    cmd += ["-filter_complex", fc]
    for k, (de, dr) in enumerate(zip(des, drs)):
        cmd += ["-map", f"[e{k}]", "-q:v", "4", os.path.join(de, "%04d.jpg"),
                "-map", f"[r{k}]", "-q:v", "3", os.path.join(dr, "%04d.jpg"),
                "-map", f"{k}:a?", "-vn", "-ac", "1", "-ar", "16000", os.path.join(de, "audio.flac")]
    return subprocess.run(cmd, capture_output=True)


def njpg(d):
    return len([f for f in os.listdir(d) if f.endswith(".jpg")])


def job(mp4s, root, split, clips, hw):
    des = [os.path.join(root, "fe", split, c) for c in clips]
    drs = [os.path.join(root, "fr", split, c) for c in clips]
    for d in des + drs:
        os.makedirs(d, exist_ok=True)
    r = run_ffmpeg(mp4s, des, drs, hw)
    out = []
    for m, de, dr in zip(mp4s, des, drs):
        used = "hw" if hw else "sw"
        err = r.stderr.decode()[-200:]
        if hw and (r.returncode != 0 or njpg(de) < 50):
            r1 = run_ffmpeg([m], [de], [dr], False)
            used, err = "sw_fallback", r1.stderr.decode()[-200:]
        out.append((njpg(de), njpg(dr), used, err))
        os.unlink(m)
    return out


def read_exact(r, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = r.read(min(1 << 20, n - len(buf)))
        if not chunk:
            raise EOFError
        buf += chunk
    return bytes(buf)


def is_header(h):
    if h[257:262] != b"ustar":
        return False
    try:
        want = int(h[148:156].rstrip(b"\0 ") or b"0", 8)
    except ValueError:
        return False
    return sum(h[:148]) + 8 * 32 + sum(h[156:]) == want


def open_archive(split, offset, end=None, archive=None):
    """Open a local archive or the corresponding byte range of the hosted archive."""
    if archive is not None:
        stream = archive.open("rb")
        stream.seek(offset)
        return stream
    byte_range = f"bytes={offset}-" if end is None else f"bytes={offset}-{end - 1}"
    request = urllib.request.Request(REPO + split + ".tar", headers={"Range": byte_range})
    return urllib.request.urlopen(request, timeout=120)


def find_header(split, approx, size, archive):
    off = (approx // 512) * 512
    if off == 0:
        return 0
    while True:
        try:
            with open_archive(split, off, archive=archive) as stream:
                while True:
                    h = read_exact(stream, 512)
                    if is_header(h):
                        return off
                    off += 512
        except EOFError:
            return size
        except urllib.error.HTTPError:
            raise
        except OSError:
            if archive is not None:
                raise
            time.sleep(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=SIZES)
    ap.add_argument("--root", default="/content/p5")
    ap.add_argument("--archive", type=Path, help="local uncompressed tar archive for this split")
    ap.add_argument("--workers", type=int, default=12); ap.add_argument("--segments", type=int, default=8)
    ap.add_argument("--hw", type=int, default=1); ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--tmp", default=None); ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    split = a.split
    size = a.archive.stat().st_size if a.archive else SIZES[split]
    os.makedirs(os.path.join(a.root, "fe", split), exist_ok=True)
    os.makedirs(os.path.join(a.root, "fr", split), exist_ok=True)
    done_path = os.path.join(a.root, f"done_{split}.tsv")
    done_set, done_offs = set(), []
    if os.path.exists(done_path):
        for l in open(done_path).read().splitlines():
            if l:
                f = l.split("\t")
                done_set.add(f[0]); done_offs.append(int(f[1]) - 512)
    done_offs.sort()
    print(f"{split}: {len(done_set)} clips already done", flush=True)
    done = open(done_path, "a")
    tmp = a.tmp or tempfile.mkdtemp(prefix="p5clips_")
    os.makedirs(tmp, exist_ok=True)
    with ThreadPoolExecutor(a.segments) as ex:
        bounds = list(ex.map(lambda i: find_header(split, size * i // a.segments, size, a.archive), range(a.segments)))
    bounds.append(size)
    print("segment starts:", bounds, flush=True)

    lock = threading.Lock()
    pool = ThreadPoolExecutor(a.workers)
    sem = threading.Semaphore(a.workers + 4)
    st = {"n": 0, "skip": 0, "bytes": 0, "t0": time.time(), "sub": 0, "hw": 0, "sw": 0, "bad": 0}

    def finish(fut, items):
        res = fut.result()
        with lock:
            for (clip, off, sz), (ne, nr, used, err) in zip(items, res):
                done.write(f"{clip}\t{off}\t{sz}\t{ne}\t{nr}\t{used}\n"); done.flush()
                st["n"] += 1
                st["hw" if used == "hw" else "sw"] += 1
                if ne < 50:
                    st["bad"] += 1
                    print("BAD", clip, ne, nr, err, flush=True)
                if st["n"] % 200 == 0:
                    dt = time.time() - st["t0"]
                    print(f"{split} {st['n']} clips ({st['hw']} hw, {st['sw']} sw, {st['bad']} bad, {st['skip']} skipped), "
                          f"{st['bytes']/1e9:.1f} GB, {st['bytes']/dt/1e6:.0f} MB/s, {st['n']/dt*3600:.0f} clips/h", flush=True)
        sem.release()

    def submit(batch):
        if not batch:
            return
        sem.acquire()
        fut = pool.submit(job, [b[3] for b in batch], a.root, split, [b[0] for b in batch], bool(a.hw))
        items = [b[:3] for b in batch]
        fut.add_done_callback(lambda fu, it=items: finish(fu, it))

    def segment(i):
        off, end = bounds[i], bounds[i + 1]
        batch = []
        mine = [o for o in done_offs if off <= o < end]
        if len(mine) > 80:
            off = mine[-80]
        while off < end:
            try:
                with open_archive(split, off, end, a.archive) as r:
                    while off < end:
                        h = read_exact(r, 512)
                        if h == b"\0" * 512:
                            off = end
                            break
                        name = h[:100].rstrip(b"\0").decode()
                        sz = int(h[124:136].rstrip(b"\0 ") or b"0", 8)
                        padded = ((sz + 511) // 512) * 512
                        clip = os.path.basename(name)[:-4]
                        if h[156:157] in (b"0", b"\0") and name.endswith(".mp4") and clip not in done_set:
                            body = read_exact(r, padded)
                            p = os.path.join(tmp, clip + ".mp4")
                            with open(p, "wb") as f:
                                f.write(body[:sz])
                            batch.append((clip, off + 512, sz, p))
                            if len(batch) >= a.batch:
                                submit(batch); batch = []
                            with lock:
                                st["sub"] += 1
                        elif padded:
                            if clip in done_set:
                                with lock:
                                    st["skip"] += 1
                                    st["bytes"] += 512 + padded
                                off += 512 + padded
                                raise ConnectionResetError("skip")
                            read_exact(r, padded)
                        off += 512 + padded
                        with lock:
                            st["bytes"] += 512 + padded
                        if a.max_clips and st["sub"] >= a.max_clips:
                            submit(batch)
                            return
            except ConnectionResetError:
                continue
            except urllib.error.HTTPError:
                raise
            except (EOFError, OSError) as e:
                if a.archive is not None:
                    raise
                print("segment", i, "stream broke at", off, repr(e), flush=True)
                time.sleep(2)
        submit(batch)

    with ThreadPoolExecutor(a.segments) as ex:
        list(ex.map(segment, range(a.segments)))
    pool.shutdown(wait=True)
    dt = time.time() - st["t0"]
    print(f"FINISHED {split}: {st['n']} clips ({st['hw']} hw, {st['sw']} sw, {st['bad']} bad) in {dt:.0f}s, "
          f"{st['bytes']/dt/1e6:.0f} MB/s, {st['n']/dt*3600:.0f} clips/h", flush=True)


if __name__ == "__main__":
    main()
