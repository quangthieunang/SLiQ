#!/usr/bin/env python3
"""Download the pretrained ViT and the dataset archives with several connections per file.

Official files, saved where the prepare scripts look for them, so they skip their own
single-connection download:

  ~/.cache/torch/hub/checkpoints/B_16-i21k-...npz   ($TORCH_HOME is respected)
  <data-root>/cub_raw/CUB_200_2011.tgz
  <data-root>/inr_tar/imagenet-r.tar
  <data-root>/ina_tar/imagenet-a.tar
  <data-root>/cifar100/cifar-100-python.tar.gz      (Hugging Face copy: the Toronto server refuses parallel
                    connections; prepare_cifar100_local.py checks the official MD5)
  <data-root>/vtab_zip/vtab-cil.zip                 (Google Drive link of the LAMDA-PILOT README)

  python scripts/fast_download.py [--data-root DIR] [--connections 8] [vit] [cub] [inr] [ina] [cifar] [vtab]

Stop it at any time and run it again: finished pieces are kept.  Standard library only.
"""
import argparse
import os
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

NPZ = "B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0.npz"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
PIECE = 8 << 20


def open_range(url, start, end):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": f"bytes={start}-{end}"})
    r = urllib.request.urlopen(req, timeout=30)
    if r.status != 206:
        r.close()
        raise RuntimeError(f"server ignored the byte range (HTTP {r.status})")
    return r


class Download:
    def __init__(self, name, url, dest):
        self.name, self.url, self.dest = name, url, dest
        self.part, self.state = dest + ".mpart", dest + ".mpart.done"
        self.lock, self.got, self.size, self.error = threading.Lock(), 0, 0, None

    def piece(self, i):
        if self.error:
            return
        start = i * PIECE
        end = min(start + PIECE, self.size) - 1
        for attempt in range(10):
            n = 0
            try:
                with open_range(self.url, start, end) as r, open(self.part, "r+b") as f:
                    f.seek(start)
                    while n <= end - start:
                        buf = r.read(min(1 << 18, end - start + 1 - n))
                        if not buf:
                            raise IOError("connection closed early")
                        f.write(buf)
                        n += len(buf)
                        with self.lock:
                            self.got += len(buf)
                with self.lock, open(self.state, "a") as f:
                    f.write(f"{i}\n")
                return
            except Exception as exc:
                with self.lock:
                    self.got -= n
                if attempt == 9:
                    self.error = f"piece {i}: {exc}"
                else:
                    time.sleep(min(2 ** attempt, 20))

    def run(self, connections):
        try:
            for attempt in range(4):
                try:
                    with open_range(self.url, 0, 0) as r:
                        self.size = int(re.search(r"/(\d+)$", r.headers["Content-Range"]).group(1))
                    break
                except OSError:
                    if attempt == 3:
                        raise
                    time.sleep(3)
            if os.path.isfile(self.dest) and os.path.getsize(self.dest) == self.size:
                self.got = self.size
                return
            os.makedirs(os.path.dirname(self.dest), exist_ok=True)
            done = set()
            if os.path.isfile(self.part) and os.path.getsize(self.part) == self.size and os.path.isfile(self.state):
                done = {int(x) for x in open(self.state).read().split()}
            else:
                with open(self.part, "wb") as f:
                    f.truncate(self.size)
                open(self.state, "w").close()
            count = (self.size + PIECE - 1) // PIECE
            self.got = sum(min(PIECE, self.size - i * PIECE) for i in done)
            with ThreadPoolExecutor(connections) as ex:
                list(ex.map(self.piece, [i for i in range(count) if i not in done]))
            if self.error is None:
                os.replace(self.part, self.dest)      # an incomplete older file is replaced here
                os.remove(self.state)
        except Exception as exc:
            self.error = str(exc)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="*", help="vit, cub, inr, ina, cifar, vtab (default: all)")
    ap.add_argument("--data-root", default=os.path.abspath(os.path.join(here, "..", "..", "data")))
    ap.add_argument("--connections", type=int, default=8)
    a = ap.parse_args()
    root = os.path.abspath(os.path.expanduser(a.data_root))
    torch_home = os.environ.get("TORCH_HOME", os.path.expanduser("~/.cache/torch"))
    known = {
        "vit": ("https://storage.googleapis.com/vit_models/augreg/" + NPZ,
                os.path.join(torch_home, "hub", "checkpoints", NPZ)),
        "cub": ("https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1",
                os.path.join(root, "cub_raw", "CUB_200_2011.tgz")),
        "inr": ("https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar",
                os.path.join(root, "inr_tar", "imagenet-r.tar")),
        "ina": ("https://people.eecs.berkeley.edu/~hendrycks/imagenet-a.tar",
                os.path.join(root, "ina_tar", "imagenet-a.tar")),
        "cifar": ("https://huggingface.co/datasets/nakroy/cifar100-python/resolve/main/cifar-100-python.tar.gz",
                  os.path.join(root, "cifar100", "cifar-100-python.tar.gz")),
        "vtab": ("https://drive.usercontent.google.com/download?id=1xUiwlnx4k0oDhYi26KL5KwrCAya-mvJ_"
                 "&export=download&confirm=t", os.path.join(root, "vtab_zip", "vtab-cil.zip")),
    }
    names = a.what or list(known)
    if set(names) - set(known):
        ap.error("choose from: " + ", ".join(known))
    jobs = [Download(n, *known[n]) for n in names]
    threads = [threading.Thread(target=j.run, args=(a.connections,), daemon=True) for j in jobs]
    for t in threads:
        t.start()
    last, t_last = 0, time.time()
    while any(t.is_alive() for t in threads):
        for t in threads:
            t.join(2 / len(threads))
        total, now = sum(j.got for j in jobs), time.time()
        line = "  ".join(f"{j.name} {j.got / 1e6:.0f}/{j.size / 1e6:.0f} MB" for j in jobs)
        print(f"\r{line}  {max(total - last, 0) / 1e6 / max(now - t_last, 1e-6):.1f} MB/s   ", end="", flush=True)
        last, t_last = total, now
    print()
    for j in jobs:
        print(f"{'FAILED ' + j.error if j.error else 'OK'}  {j.dest}")
    return 1 if any(j.error for j in jobs) else 0


if __name__ == "__main__":
    try:
        code = main()
    except KeyboardInterrupt:
        print("\nstopped; run the same command again to continue")
        code = 130
    sys.stdout.flush()
    os._exit(code)        # do not wait for sockets that are still reading
