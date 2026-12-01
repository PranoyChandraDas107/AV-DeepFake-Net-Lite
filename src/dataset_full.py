"""Dataset over the sharded full-LAV-DF records written by prepare_full.py.

Several prepared parts (e.g. part 1 and part 2) can be combined. Returns exactly the same
dictionary as dataset.AVClips, so the training, evaluation and XAI code is unchanged.
"""
import os
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

from dataset import frames_to_tensor, boundary_targets


class ShardClips(Dataset):
    def __init__(self, roots, split, T=48, train=False):
        self.T, self.train, self.split = T, train, split
        self.items, self.roots = [], []
        for root in roots:
            p = os.path.join(root, f"index_{split}.npz")
            if not os.path.exists(p):
                continue
            ix = dict(np.load(p))
            ri = len(self.roots)
            self.roots.append(dict(root=root, ix=ix))
            self.items += [(ri, j) for j in range(len(ix["fname"]))]
        if not self.items:
            raise FileNotFoundError(f"no index_{split}.npz found in {roots}")
        self.ts = int(self.roots[0]["ix"]["ts"]); self.S = int(self.roots[0]["ix"]["size"])
        self._fh = {}
        # clip types (for the per-type breakdown)
        self.types = []
        for ri, j in self.items:
            ix = self.roots[ri]["ix"]
            y = (ix["yv"][j] | ix["ya"][j]).any()
            self.types.append("real" if not y else ("both" if ix["mv"][j] and ix["ma"][j] else "video" if ix["mv"][j] else "audio"))
        self.rows = [dict(type=t, file=str(self.roots[ri]["ix"]["fname"][j])) for t, (ri, j) in zip(self.types, self.items)]

    def __len__(self):
        return len(self.items)

    def _read(self, ri, shard, off, n):
        key = (ri, shard)
        fd = self._fh.get(key)
        if fd is None:
            fd = os.open(os.path.join(self.roots[ri]["root"], "shards", f"{self.split}_{shard:03d}.bin"), os.O_RDONLY)
            self._fh[key] = fd
        return os.pread(fd, n, off)

    def __getitem__(self, i):
        ri, j = self.items[i]
        ix = self.roots[ri]["ix"]
        buf = self._read(ri, int(ix["shard"][j]), int(ix["off"][j]), int(ix["jl"][j]) + int(ix["wl"][j]))
        jl = int(ix["jl"][j])
        strip = cv2.imdecode(np.frombuffer(buf[:jl], np.uint8), cv2.IMREAD_COLOR)
        frames = strip.reshape(self.ts, self.S, self.S, 3)[..., ::-1]            # BGR -> RGB
        wave = np.frombuffer(buf[jl:], np.int16)
        T, spf = self.T, len(wave) // self.ts
        o = np.random.randint(0, self.ts - T + 1) if self.train else (self.ts - T) // 2
        frames, wave = frames[o:o + T], wave[o * spf:(o + T) * spf]
        yv, ya = ix["yv"][j][o:o + T], ix["ya"][j][o:o + T]
        yf = (yv | ya).astype(np.uint8)
        if self.train:
            if np.random.rand() < 0.5:
                frames = frames[:, :, ::-1]
            if np.random.rand() < 0.5:
                frames = np.clip(frames.astype(np.float32) * np.random.uniform(0.8, 1.2), 0, 255).astype(np.uint8)
        ys, ye = boundary_targets(yf)
        ysv, yev = boundary_targets(yv)
        ysa, yea = boundary_targets(ya)
        return dict(
            video=frames_to_tensor(np.ascontiguousarray(frames)),
            wave=torch.from_numpy(wave.astype(np.float32) / 32768.0),
            y=torch.tensor(float(yf.any())), y_v=torch.tensor(float(yv.any())), y_a=torch.tensor(float(ya.any())),
            yf=torch.from_numpy(yf.astype(np.float32)), yv=torch.from_numpy(yv.astype(np.float32)),
            ya=torch.from_numpy(ya.astype(np.float32)),
            ys=torch.from_numpy(ys), ye=torch.from_numpy(ye),
            ys_v=torch.from_numpy(ysv), ye_v=torch.from_numpy(yev), ys_a=torch.from_numpy(ysa), ye_a=torch.from_numpy(yea),
            idx=i,
        )
