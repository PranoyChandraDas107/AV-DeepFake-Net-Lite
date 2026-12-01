"""Streaming access to the LAV-DF archive (HuggingFace, gated) without storing the 25.6 GB tar.

* ResumableHTTP: a file-like object that re-connects with an HTTP Range header when the
  connection drops, so a full pass over the archive survives network hiccups.
* load_metadata(): metadata.json is read from the archive (a quick scan; the archive is
  scanned only until the file is found) and cached as JSON.
* iter_videos(): yields (split, filename, mp4_bytes) for every video in the archive.
"""
import io, json, os, sys, tarfile, time

DEFAULT_URL = "https://huggingface.co/datasets/ControlNet/LAV-DF/resolve/main/LAV-DF.tar"


class ResumableHTTP(io.RawIOBase):
    def __init__(self, url, token="", chunk=1 << 20, max_retries=50):
        import requests
        self.requests = requests
        self.url, self.token, self.chunk, self.max_retries = url, token, chunk, max_retries
        self.pos, self.resp, self.it, self.buf = 0, None, None, b""
        self._open()

    def _open(self):
        h = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        if self.pos:
            h["Range"] = f"bytes={self.pos}-"
        r = self.requests.get(self.url, headers=h, stream=True, timeout=120)
        if r.status_code not in (200, 206):
            sys.exit(f"Download failed (HTTP {r.status_code}). Accept the LAV-DF terms on HuggingFace and set HF_TOKEN.")
        if self.pos and r.status_code == 200:      # server ignored Range: skip what we already have
            skip = self.pos
            for c in r.iter_content(self.chunk):
                if skip >= len(c):
                    skip -= len(c); continue
                self.buf = c[skip:]; break
        self.resp, self.it = r, r.iter_content(self.chunk)

    def readable(self):
        return True

    def readinto(self, b):
        n = len(b)
        tries = 0
        while not self.buf:
            try:
                self.buf = next(self.it)
            except StopIteration:
                return 0
            except Exception as e:                  # connection dropped -> resume from self.pos
                tries += 1
                if tries > self.max_retries:
                    raise
                print(f"  [stream] connection error at byte {self.pos:,} ({type(e).__name__}); retry {tries}", flush=True)
                time.sleep(min(60, 5 * tries))
                try:
                    self.resp.close()
                except Exception:
                    pass
                self._open()
        k = min(n, len(self.buf))
        b[:k] = self.buf[:k]
        self.buf = self.buf[k:]
        self.pos += k
        return k


def open_tar(source, token=""):
    """source: a local .tar path or an http(s) URL."""
    if source.startswith("http"):
        raw = io.BufferedReader(ResumableHTTP(source, token), buffer_size=1 << 22)
        return tarfile.open(fileobj=raw, mode="r|")
    return tarfile.open(source, mode="r|")


def _norm(name):
    return name.replace("\\", "/")


def load_metadata(source, token="", cache=None):
    """Return {"split/file.mp4": meta}. Uses the cache file when it exists."""
    if cache and os.path.exists(cache):
        return json.load(open(cache))
    meta = None
    with open_tar(source, token) as tf:
        for k, m in enumerate(tf):
            if os.path.basename(_norm(m.name)) in ("metadata.json", "metadata.min.json") and m.isfile():
                meta = json.load(tf.extractfile(m))
                break
            if k and k % 20000 == 0:
                print(f"  [meta] scanned {k} archive entries ...", flush=True)
    if meta is None:
        sys.exit("metadata.json not found in the archive")
    out = {}
    for d in meta:
        f = "/".join(_norm(d["file"]).split("/")[-2:])
        out[f] = dict(fake_periods=d.get("fake_periods", []) or [], modify_video=bool(d.get("modify_video", False)),
                      modify_audio=bool(d.get("modify_audio", False)), split=d.get("split", f.split("/")[0]))
    if cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        json.dump(out, open(cache, "w"))
    print(f"metadata: {len(out)} videos", flush=True)
    return out


def iter_videos(source, token="", splits=("train", "dev", "test")):
    with open_tar(source, token) as tf:
        for m in tf:
            name = _norm(m.name)
            if not (m.isfile() and name.endswith(".mp4")):
                continue
            parts = name.split("/")
            if len(parts) < 2 or parts[-2] not in splits:
                continue
            yield parts[-2], parts[-1], tf.extractfile(m).read()
