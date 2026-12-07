#!/usr/bin/env python3
"""
Fetch individual UCF-Crime videos from the official 103 GB archive by HTTP
range requests, so only the needed members are downloaded.

The CRCV server answers `Accept-Ranges: bytes`, so `zipfile` can read the
central directory and single members through a seekable HTTP file object.
Each member is written by its basename only (no archive paths, so no path
traversal); zipfile checks the CRC when the member is read to the end, and
a partial file is never left behind under the final name.

Usage:
  python3 evaluation/ucf_crime_fetch.py --list > members.tsv
  python3 evaluation/ucf_crime_fetch.py --out DIR Abuse028_x264.mp4 ...
"""

import argparse
import io
import os
import sys
import time
import urllib.request
import zipfile

URL = "https://www.crcv.ucf.edu/data1/chenchen/UCF_Crimes.zip"
UA = "ucf-crime-range-fetch/1.0"


class HTTPRangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file via HTTP Range requests,
    with a one-block read cache and retries."""

    def __init__(self, url, block=8 << 20, retries=6):
        self.url, self.block, self.retries = url, block, retries
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as r:
            if r.headers.get("Accept-Ranges", "").lower() != "bytes":
                raise RuntimeError("server does not support range requests")
            self.size = int(r.headers["Content-Length"])
        self.pos = 0
        self._c0, self._cbuf = -1, b""
        self.fetched = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _get(self, a, b):
        for k in range(self.retries):
            try:
                req = urllib.request.Request(
                    self.url, headers={"Range": f"bytes={a}-{b - 1}", "User-Agent": UA})
                with urllib.request.urlopen(req, timeout=120) as r:
                    if r.status != 206:
                        raise RuntimeError(f"expected 206, got {r.status}")
                    data = r.read()
                if len(data) != b - a:
                    raise RuntimeError(f"short read {len(data)} != {b - a}")
                self.fetched += len(data)
                return data
            except Exception as e:  # network hiccups: back off and retry
                if k == self.retries - 1:
                    raise
                print(f"[ucf] range {a}-{b} failed ({e}); retry {k + 1}", file=sys.stderr)
                time.sleep(5 * (k + 1))

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        out = bytearray()
        while n > 0:
            if not (self._c0 <= self.pos < self._c0 + len(self._cbuf)):
                a = self.pos
                b = min(self.size, a + max(self.block, n))
                self._c0, self._cbuf = a, self._get(a, b)
            off = self.pos - self._c0
            take = self._cbuf[off:off + n]
            out += take
            self.pos += len(take)
            n -= len(take)
        return bytes(out)

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def open_archive(url=URL):
    f = HTTPRangeFile(url)
    return f, zipfile.ZipFile(f)


def fetch(zf, info, out_dir):
    name = os.path.basename(info.filename)
    dst = os.path.join(out_dir, name)
    if os.path.exists(dst) and os.path.getsize(dst) == info.file_size:
        return dst
    tmp = dst + ".part"
    with zf.open(info) as src, open(tmp, "wb") as fo:
        while True:
            chunk = src.read(4 << 20)
            if not chunk:
                break
            fo.write(chunk)
    if os.path.getsize(tmp) != info.file_size:
        os.remove(tmp)
        raise RuntimeError(f"size mismatch for {name}")
    os.replace(tmp, dst)
    return dst


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--list", action="store_true", help="print member path, size (TSV)")
    p.add_argument("--out", help="directory for fetched videos")
    p.add_argument("names", nargs="*", help="video basenames to fetch")
    a = p.parse_args()
    f, zf = open_archive()
    if a.list:
        for i in zf.infolist():
            if not i.is_dir():
                print(f"{i.filename}\t{i.file_size}\t{i.compress_type}")
        return
    # Some basenames occur twice in the archive (e.g. a normal video in both
    # the training and testing folders): full member paths are unambiguous,
    # basenames are accepted only when unique.
    files = [i for i in zf.infolist() if not i.is_dir()]
    by_path = {i.filename: i for i in files}
    by_name = {}
    for i in files:
        by_name.setdefault(os.path.basename(i.filename), []).append(i)
    os.makedirs(a.out, exist_ok=True)
    for n in a.names:
        hits = [by_path[n]] if n in by_path else by_name.get(n, [])
        if len(hits) != 1:
            print(f"[ucf] {'AMBIGUOUS' if hits else 'MISSING'} {n}", file=sys.stderr)
            continue
        print(fetch(zf, hits[0], a.out), flush=True)


if __name__ == "__main__":
    main()
