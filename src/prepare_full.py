"""Pre-process the FULL LAV-DF training set (and a validation subset) for training.

The archive is streamed (never stored). Every video is decoded in parallel worker processes, and
one training window of TS frames (default 56 = 2.24 s, randomly cropped to T = 48 during training)
is kept per video:
  * frames: 96 x 96 face crops, stored as ONE JPEG "film strip" (TS*96 x 96) -> ~150 KB per clip
  * audio : 16 kHz int16 for the same window
  * labels: per-frame visual / audio manipulation labels
Fake videos: with probability 0.75 the window is placed around a random forged segment (random
offset, so segments also appear at window borders), otherwise uniformly; real videos: uniform.

Records are appended to shard files (<out>/shards/train_000.bin ...) with an index (index_train.npz),
so the output stays far below Kaggle's 20 GB limit when split into two parts (--part 1/2 of --nparts 2).
Part 1 also writes the validation subset (index_dev.npz).

python prepare_full.py --part 1 --nparts 2 --out /kaggle/working/lavdf_full_part1
"""
import argparse, json, os, random, subprocess, sys, tempfile, time, zlib
import multiprocessing as mp
import threading
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DataCfg
from lavdf_stream import DEFAULT_URL, load_metadata, iter_videos

TS = 56
JPEG_Q = 88
SHARD_BYTES = 1 << 30          # 1 GB per shard file


def face_crop(frame, size):
    h, w = frame.shape[:2]
    s = int(min(h, w) * 0.9)
    y0, x0 = (h - s) // 2, (w - s) // 2
    crop = cv2.resize(frame[y0:y0 + s, x0:x0 + s], (size, size), interpolation=cv2.INTER_AREA)
    return crop                                   # BGR (JPEG encoder expects BGR)


def frames_label(periods, n, fps):
    lab = np.zeros(n, np.uint8)
    for s, e in periods:
        a, b = int(np.floor(s * fps)), int(np.ceil(e * fps))
        lab[max(a, 0):min(b, n)] = 1
    return lab


def choose_start(n, periods, fps, ts, rng, p_center=0.75):
    if n <= ts:
        return 0
    if periods and rng.random() < p_center:
        s, e = periods[rng.randrange(len(periods))]
        c = int(((s + e) / 2) * fps) + rng.randint(-ts // 2, ts // 2)
        return int(np.clip(c - ts // 2, 0, n - ts))
    return rng.randint(0, n - ts)


def process_video(job):
    """Worker: mp4 bytes -> record dict (or None)."""
    split, fname, data, meta, seed, cfg = job
    rng = random.Random(seed)
    fd, path = tempfile.mkstemp(suffix=".mp4", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or cfg.fps
        fps = fps if 10 < fps < 61 else cfg.fps
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        periods = meta["fake_periods"]
        if n <= 0:                                    # unknown length: decode everything
            frames = []
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                frames.append(f)
            n = len(frames)
            start = choose_start(n, periods, fps, TS, rng)
            sel = frames[start:start + TS]
        else:
            start = choose_start(n, periods, fps, TS, rng)
            if start:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            sel = []
            while len(sel) < TS:
                ok, f = cap.read()
                if not ok:
                    break
                sel.append(f)
        cap.release()
        if len(sel) < 8:
            return None
        while len(sel) < TS:                          # short video: repeat the last frame
            sel.append(sel[-1])
        strip = np.concatenate([face_crop(f, cfg.size) for f in sel], 0)          # (TS*S, S, 3)
        ok, jpg = cv2.imencode(".jpg", strip, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
        if not ok:
            return None
        spf = int(round(cfg.sr / cfg.fps))
        cmd = ["ffmpeg", "-v", "quiet", "-ss", f"{start / fps:.4f}", "-i", path, "-t", f"{TS / fps + 0.1:.4f}",
               "-f", "s16le", "-ac", "1", "-ar", str(cfg.sr), "-"]
        try:
            wav = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.int16)
        except subprocess.CalledProcessError:
            wav = np.zeros(0, np.int16)
        wav = wav[:TS * spf]
        if len(wav) < TS * spf:
            wav = np.pad(wav, (0, TS * spf - len(wav)))
        yfull = frames_label(periods, max(n, start + TS), fps)
        yf = yfull[start:start + TS]
        if len(yf) < TS:
            yf = np.pad(yf, (0, TS - len(yf)))
        mv, ma = meta["modify_video"], meta["modify_audio"]
        return dict(split=split, file=fname, jpg=jpg.tobytes(), wav=wav.astype(np.int16).tobytes(),
                    yv=(yf * np.uint8(mv)).astype(np.uint8), ya=(yf * np.uint8(ma)).astype(np.uint8),
                    mv=int(mv), ma=int(ma), start=start, n=n, fps=float(fps))
    except Exception as e:
        print(f"  worker error on {split}/{fname}: {e}", flush=True)
        return None
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


class ShardWriter:
    def __init__(self, out, split):
        self.out, self.split = out, split
        os.makedirs(os.path.join(out, "shards"), exist_ok=True)
        self.k, self.fh, self.size = -1, None, 0
        self.rec = {k: [] for k in ("shard", "off", "jl", "wl", "yv", "ya", "mv", "ma", "file", "start", "n", "fps")}
        self._next()

    def _next(self):
        if self.fh:
            self.fh.close()
        self.k += 1
        self.fh = open(os.path.join(self.out, "shards", f"{self.split}_{self.k:03d}.bin"), "wb")
        self.size = 0

    def add(self, r):
        if self.size > SHARD_BYTES:
            self._next()
        off = self.fh.tell()
        self.fh.write(r["jpg"]); self.fh.write(r["wav"])
        self.size += len(r["jpg"]) + len(r["wav"])
        for k, v in (("shard", self.k), ("off", off), ("jl", len(r["jpg"])), ("wl", len(r["wav"])), ("yv", r["yv"]),
                     ("ya", r["ya"]), ("mv", r["mv"]), ("ma", r["ma"]), ("file", r["file"]), ("start", r["start"]),
                     ("n", r["n"]), ("fps", r["fps"])):
            self.rec[k].append(v)

    def close(self):
        self.fh.close()
        R = self.rec
        np.savez(os.path.join(self.out, f"index_{self.split}.npz"), shard=np.array(R["shard"], np.int16),
                 off=np.array(R["off"], np.int64), jl=np.array(R["jl"], np.int32), wl=np.array(R["wl"], np.int32),
                 yv=np.array(R["yv"], np.uint8).reshape(-1, TS), ya=np.array(R["ya"], np.uint8).reshape(-1, TS),
                 mv=np.array(R["mv"], np.uint8), ma=np.array(R["ma"], np.uint8), fname=np.array(R["file"]),
                 start=np.array(R["start"], np.int32), n=np.array(R["n"], np.int32), fps=np.array(R["fps"], np.float32),
                 ts=np.int32(TS), size=np.int32(DataCfg.size))
        return len(R["file"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=DEFAULT_URL, help="HuggingFace URL or a local LAV-DF.tar")
    ap.add_argument("--out", default="/kaggle/working/lavdf_full_part1")
    ap.add_argument("--part", type=int, default=1)
    ap.add_argument("--nparts", type=int, default=2)
    ap.add_argument("--n_dev", type=int, default=5000, help="validation videos (written by part 1)")
    ap.add_argument("--max_train", type=int, default=0, help="debug: stop after this many train videos")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4)))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_test_raw", default="", help="also store the raw test .mp4 files here (one archive pass for everything)")
    a = ap.parse_args()
    token = os.environ.get("HF_TOKEN", "")
    cfg = DataCfg()
    os.makedirs(a.out, exist_ok=True)
    meta = load_metadata(a.source, token, cache=os.path.join(a.out, "lavdf_meta.json"))
    dev_files = sorted(f for f, m in meta.items() if f.startswith("dev/"))
    random.Random(a.seed).shuffle(dev_files)
    dev_keep = set(dev_files[: a.n_dev]) if a.part == 1 else set()
    n_train_total = sum(1 for f in meta if f.startswith("train/"))
    print(f"part {a.part}/{a.nparts}: train videos in this part ~{n_train_total // a.nparts}, dev subset {len(dev_keep)}", flush=True)

    writers = {"train": ShardWriter(a.out, "train")}
    if dev_keep:
        writers["dev"] = ShardWriter(a.out, "dev")
    sem = threading.BoundedSemaphore(a.workers * 4)      # bounds the number of videos held in memory
    counter = {"train": 0}

    def jobs():
        splits = ("train", "dev", "test") if a.save_test_raw else ("train", "dev")
        if a.save_test_raw:
            os.makedirs(a.save_test_raw, exist_ok=True)
        for split, fname, data in iter_videos(a.source, token, splits=splits):
            key = f"{split}/{fname}"
            if split == "test":
                with open(os.path.join(a.save_test_raw, fname), "wb") as fh:
                    fh.write(data)
                continue
            m = meta.get(key)
            if m is None:
                continue
            if split == "train":
                i = counter["train"]; counter["train"] += 1
                if i % a.nparts != a.part - 1:
                    continue
                if a.max_train and i >= a.max_train * a.nparts:
                    break
            elif key not in dev_keep:
                continue
            sem.acquire()
            yield (split, fname, data, m, zlib.crc32(key.encode()) ^ a.seed, cfg)

    t0, done, bad = time.time(), {"train": 0, "dev": 0}, 0
    ctx = mp.get_context("fork")
    with ctx.Pool(a.workers) as pool:
        for r in pool.imap(process_video, jobs(), chunksize=1):
            sem.release()
            if r is None:
                bad += 1
                continue
            writers[r["split"]].add(r)
            done[r["split"]] += 1
            tot = done["train"] + done["dev"]
            if tot % 1000 == 0:
                el = time.time() - t0
                print(f"  {tot} clips ({done}) in {el / 60:.1f} min, {tot / el:.1f} clips/s, failed {bad}", flush=True)
    counts = {s: w.close() for s, w in writers.items()}
    info = dict(part=a.part, nparts=a.nparts, counts=counts, failed=bad, ts=TS, jpeg_quality=JPEG_Q,
                minutes=(time.time() - t0) / 60)
    json.dump(info, open(os.path.join(a.out, "prep_info.json"), "w"), indent=2)
    print("done:", info, flush=True)


if __name__ == "__main__":
    main()
