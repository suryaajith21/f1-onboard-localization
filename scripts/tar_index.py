import sys, os, http.client, urllib.parse, urllib.request

REPO = "https://huggingface.co/datasets/pxndey/csgy6643-p5/resolve/main/"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def resolve(name):
    op = urllib.request.build_opener(NoRedirect)
    try:
        op.open(REPO + name + ".tar")
    except urllib.error.HTTPError as e:
        return e.headers["location"], int(e.headers["x-linked-size"])
    raise RuntimeError("no redirect")


def main():
    split, out = sys.argv[1], sys.argv[2]
    url, total = resolve(split)
    u = urllib.parse.urlsplit(url)
    path = u.path + "?" + u.query
    conn = http.client.HTTPSConnection(u.netloc, timeout=60)
    off = 0
    n = 0
    if os.path.exists(out):
        rows = [l.split("\t") for l in open(out).read().splitlines() if l]
        if rows:
            last = rows[-1]
            off = int(last[1]) + ((int(last[2]) + 511) // 512) * 512
            n = len(rows)
    f = open(out, "a")
    while off + 512 <= total:
        for attempt in range(5):
            try:
                conn.request("GET", path, headers={"Range": f"bytes={off}-{off+511}"})
                r = conn.getresponse()
                h = r.read()
                if r.status != 206:
                    raise RuntimeError(r.status)
                break
            except Exception as e:
                conn.close()
                url, total = resolve(split)
                u = urllib.parse.urlsplit(url)
                path = u.path + "?" + u.query
                conn = http.client.HTTPSConnection(u.netloc, timeout=60)
        else:
            raise SystemExit("failed at %d" % off)
        if h == b"\0" * 512:
            break
        name = h[:100].rstrip(b"\0").decode()
        size = int(h[124:136].rstrip(b"\0 ") or b"0", 8)
        typ = h[156:157]
        if typ in (b"0", b"\0"):
            f.write(f"{name}\t{off+512}\t{size}\n")
            n += 1
            if n % 500 == 0:
                f.flush()
                print(n, off / total, flush=True)
        off += 512 + ((size + 511) // 512) * 512
    f.close()
    print("done", n, off, total)


if __name__ == "__main__":
    main()
