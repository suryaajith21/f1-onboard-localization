import argparse, os, subprocess, sys, tempfile, time, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor

REPO = "https://huggingface.co/datasets/pxndey/csgy6643-p5/resolve/main/"
SIZES = {"validation": 115590338048, "train": 171842782208}


def ffmpeg_job(mp4, outdir, clip, fps, width, keep, audio=False):
    if fps < 0:
        os.replace(mp4, os.path.join(keep, clip + ".mp4"))
        return 1, ""
    d = os.path.join(outdir, clip)
    os.makedirs(d, exist_ok=True)
    vf = f"fps={fps},scale={width}:-2" if fps > 0 else f"scale={width}:-2"
    cmd = ["ffmpeg", "-v", "error", "-y", "-threads", "1", "-i", mp4, "-vf", vf, "-q:v", "3",
           os.path.join(d, "%04d.jpg")]
    if audio:
        cmd += ["-vn", "-ac", "1", "-ar", "16000", os.path.join(d, "audio.flac")]
    r = subprocess.run(cmd, capture_output=True)
    n = len([f for f in os.listdir(d) if f.endswith(".jpg")])
    if keep:
        os.replace(mp4, os.path.join(keep, clip + ".mp4"))
    else:
        os.unlink(mp4)
    return n, r.stderr.decode()[-200:]


def read_exact(r, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = r.read(min(1 << 20, n - len(buf)))
        if not chunk:
            raise EOFError
        buf += chunk
    return bytes(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split"); ap.add_argument("outdir")
    ap.add_argument("--fps", type=float, default=5); ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--start", type=int, default=None); ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--max-clips", type=int, default=0); ap.add_argument("--keep-mp4", default=None)
    ap.add_argument("--audio", action="store_true", help="also write 16 kHz mono audio.flac per clip (engine sound)")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    if a.keep_mp4:
        os.makedirs(a.keep_mp4, exist_ok=True)
    done_path = os.path.join(a.outdir, f"_done_{a.start or 0}.tsv")
    start = a.start or 0
    if os.path.exists(done_path):
        rows = [l.split("\t") for l in open(done_path).read().splitlines() if l]
        if rows:
            last = max(rows, key=lambda r: int(r[1]))
            start = int(last[1]) + ((int(last[2]) + 511) // 512) * 512
    end = a.end or SIZES[a.split]
    tmp = tempfile.mkdtemp(prefix="p5clips_")
    lock = threading.Lock()
    done = open(done_path, "a")
    pool = ThreadPoolExecutor(a.workers)
    sem = threading.Semaphore(a.workers * 3)
    stats = {"n": 0, "bytes": 0, "t0": time.time()}

    def finish(fut, clip, off, size):
        n, err = fut.result()
        with lock:
            done.write(f"{clip}\t{off}\t{size}\t{n}\n"); done.flush()
            stats["n"] += 1
            if stats["n"] % 100 == 0:
                dt = time.time() - stats["t0"]
                print(f"{stats['n']} clips, {stats['bytes']/1e9:.2f} GB, {stats['bytes']/dt/1e6:.1f} MB/s, "
                      f"{stats['n']/dt*3600:.0f} clips/h", flush=True)
        sem.release()

    off = start
    nsub = 0
    while off < end:
        req = urllib.request.Request(REPO + a.split + ".tar", headers={"Range": f"bytes={off}-"})
        try:
            r = urllib.request.urlopen(req, timeout=120)
            while off < end:
                h = read_exact(r, 512)
                if h == b"\0" * 512:
                    off = end
                    break
                name = h[:100].rstrip(b"\0").decode()
                size = int(h[124:136].rstrip(b"\0 ") or b"0", 8)
                padded = ((size + 511) // 512) * 512
                if h[156:157] in (b"0", b"\0") and name.endswith(".mp4"):
                    clip = os.path.basename(name)[:-4]
                    body = read_exact(r, padded)
                    p = os.path.join(tmp, clip + ".mp4")
                    with open(p, "wb") as f:
                        f.write(body[:size])
                    sem.acquire()
                    fut = pool.submit(ffmpeg_job, p, a.outdir, clip, a.fps, a.width, a.keep_mp4, a.audio)
                    fut.add_done_callback(lambda fu, c=clip, o=off + 512, s=size: finish(fu, c, o, s))
                    nsub += 1
                elif padded:
                    read_exact(r, padded)
                off += 512 + padded
                stats["bytes"] += 512 + padded
                if a.max_clips and nsub >= a.max_clips:
                    off = end
        except (EOFError, OSError) as e:
            print("stream broke at", off, repr(e), "- reconnecting", flush=True)
            time.sleep(2)
    pool.shutdown(wait=True)
    dt = time.time() - stats["t0"]
    print(f"finished: {stats['n']} clips, {stats['bytes']/1e9:.2f} GB in {dt:.0f}s "
          f"({stats['bytes']/dt/1e6:.1f} MB/s, {stats['n']/dt*3600:.0f} clips/h)")


if __name__ == "__main__":
    main()
