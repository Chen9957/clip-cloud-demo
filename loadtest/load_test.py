"""Simple load test for the CLIP API (standard library only).

Usage:
  python3 load_test.py --url http://<ip>:8000 --key <API_KEY> --workers 8 --seconds 420

Each worker sends POST /predict in a loop with the same small test image and
records latency + status. At the end it prints total requests, failures,
throughput and P50 / P95 / P99 latency.
"""
import argparse, struct, threading, time, urllib.request, uuid, zlib, statistics


def make_png(w=224, h=224):
    """A 224x224 RGB gradient PNG built with zlib only (no Pillow needed)."""
    rows = b"".join(b"\x00" + bytes(((x * 255 // w), (y * 255 // h), 128) [i] for x in range(w) for i in range(3)) for y in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b""))


def multipart(field, filename, data, ctype):
    b = uuid.uuid4().hex
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{filename}\"\r\n"
            f"Content-Type: {ctype}\r\n\r\n").encode() + data + f"\r\n--{b}--\r\n".encode()
    return body, f"multipart/form-data; boundary={b}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seconds", type=int, default=420)
    a = ap.parse_args()

    body, ctype = multipart("file", "test.png", make_png(), "image/png")
    results, lock = [], threading.Lock()
    stop_at = time.time() + a.seconds

    def worker():
        while time.time() < stop_at:
            req = urllib.request.Request(a.url.rstrip("/") + "/predict", data=body, method="POST",
                                         headers={"Content-Type": ctype, "X-API-Key": a.key})
            t0 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    r.read(); code = r.status
            except urllib.error.HTTPError as e:
                code = e.code
            except Exception:
                code = 0          # timeout / connection error
            with lock:
                results.append((code, (time.time() - t0) * 1000))

    start = time.time()
    threads = [threading.Thread(target=worker) for _ in range(a.workers)]
    for t in threads: t.start()
    last = start
    while any(t.is_alive() for t in threads):
        time.sleep(1)
        if time.time() - last >= 30:
            last = time.time()
            with lock: n = len(results)
            print(f"[{last-start:5.0f}s] {n} requests so far", flush=True)
    dur = time.time() - start

    ok = sorted(ms for c, ms in results if c == 200)
    fails = len(results) - len(ok)
    q = lambda p: ok[min(len(ok) - 1, int(p / 100 * len(ok)))] if ok else float("nan")
    print(f"\nworkers={a.workers} duration={dur:.0f}s")
    print(f"total={len(results)} ok={len(ok)} failed={fails} ({fails/max(1,len(results))*100:.2f}%)")
    print(f"throughput={len(results)/dur:.2f} req/s")
    print(f"latency ms: p50={q(50):.0f} p95={q(95):.0f} p99={q(99):.0f} max={ok[-1] if ok else float('nan'):.0f} mean={statistics.mean(ok) if ok else float('nan'):.0f}")


if __name__ == "__main__":
    main()
