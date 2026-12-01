import csv, os
import numpy as np
import torch
from torch.utils.data import Dataset

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def frames_to_tensor(frames_uint8):
    """(T,H,W,3) uint8 -> (3,T,H,W) float normalised."""
    x = frames_uint8.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(x).permute(3, 0, 1, 2).contiguous()


def boundary_targets(yf, sigma=1.5):
    """Gaussian-smoothed start / end targets from a binary frame-label vector."""
    T = len(yf)
    d = np.diff(np.concatenate([[0], yf.astype(np.int8), [0]]))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    t = np.arange(T)[None, :]
    def g(pts):
        if len(pts) == 0:
            return np.zeros(T, np.float32)
        return np.exp(-((t - pts[:, None]) ** 2) / (2 * sigma ** 2)).max(0).astype(np.float32)
    return g(starts), g(ends)


class AVClips(Dataset):
    def __init__(self, root, split, train=False, transform=None):
        self.dir = os.path.join(root, split)
        with open(os.path.join(root, f"{split}.csv")) as fh:
            self.rows = list(csv.DictReader(fh))
        self.train = train
        self.transform = transform  # optional callable(frames_uint8, wave_int16) -> (frames, wave)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        d = np.load(os.path.join(self.dir, r["id"] + ".npz"))
        frames, wave = d["frames"], d["wave"]
        if self.transform is not None:
            frames, wave = self.transform(frames, wave)
        if self.train:
            if np.random.rand() < 0.5:
                frames = frames[:, :, ::-1]
            if np.random.rand() < 0.5:
                frames = np.clip(frames.astype(np.float32) * np.random.uniform(0.8, 1.2), 0, 255).astype(np.uint8)
        yf = d["yf"].astype(np.float32)
        ys, ye = boundary_targets(d["yf"])
        ysv, yev = boundary_targets(d["yv"])
        ysa, yea = boundary_targets(d["ya"])
        return dict(
            video=frames_to_tensor(np.ascontiguousarray(frames)),
            wave=torch.from_numpy(wave.astype(np.float32) / 32768.0),
            y=torch.tensor(float(d["y"])), y_v=torch.tensor(float(d["y_v"])), y_a=torch.tensor(float(d["y_a"])),
            yf=torch.from_numpy(yf), yv=torch.from_numpy(d["yv"].astype(np.float32)),
            ya=torch.from_numpy(d["ya"].astype(np.float32)),
            ys=torch.from_numpy(ys), ye=torch.from_numpy(ye),
            ys_v=torch.from_numpy(ysv), ye_v=torch.from_numpy(yev), ys_a=torch.from_numpy(ysa), ye_a=torch.from_numpy(yea),
            idx=i,
        )
