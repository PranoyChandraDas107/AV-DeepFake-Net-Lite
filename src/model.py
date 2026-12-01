"""AV-DeepFake-Net Lite.

A lightweight, explainable re-implementation of the AV-DeepFake-Net idea (Saleem et al., IJIMAI 2026):
  * 3D-CNN visual encoder + 2D-CNN log-mel audio encoder           (Sec. II-A)
  * frame-level authenticity heads, concatenated to the features    (Sec. II-B)
  * lightweight temporal boundary module with grouped dilated convs; a 1-D manipulation map
    replaces the 2-D boundary-matching map of BSN++ to fit 4-16 GB GPUs, and a bidirectional
    start/end generator fused by geometric mean                      (Sec. II-C, Eq. 13)
  * attention fusion + entropy-based uncertainty weighting           (Sec. II-D, Eq. 15-19)
  * temporal gate + learnable soft top-k AVClipHead                  (Sec. II-E, Eq. 20-22)
  * modality-specific clip heads for CMDM                            (Eq. 23-25)
All intermediate quantities needed for explanation are returned.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelCfg, DataCfg


# ----------------------------------------------------------------------------- audio front-end
def mel_filterbank(sr, n_fft, n_mels, fmin=0.0, fmax=None):
    fmax = fmax or sr / 2
    hz2mel = lambda f: 2595.0 * math.log10(1.0 + f / 700.0)
    mels = torch.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz = 700.0 * (10 ** (mels / 2595.0) - 1.0)
    bins = torch.linspace(0, sr / 2, n_fft // 2 + 1)
    fb = torch.zeros(n_mels, n_fft // 2 + 1)
    for m in range(n_mels):
        l, c, r = hz[m], hz[m + 1], hz[m + 2]
        up = (bins - l) / (c - l)
        down = (r - bins) / (r - c)
        fb[m] = torch.clamp(torch.minimum(up, down), min=0)
    return fb


class LogMel(nn.Module):
    def __init__(self, d: DataCfg):
        super().__init__()
        self.n_fft, self.hop = d.n_fft, d.hop
        self.register_buffer("fb", mel_filterbank(d.sr, d.n_fft, d.n_mels), persistent=False)
        self.register_buffer("win", torch.hann_window(d.n_fft), persistent=False)

    def forward(self, wave, n_frames):
        with torch.autocast(device_type=wave.device.type, enabled=False):
            return self._forward(wave.float(), n_frames)

    def _forward(self, wave, n_frames):
        spec = torch.stft(wave.float(), self.n_fft, self.hop, window=self.win, return_complex=True).abs() ** 2
        mel = torch.log(torch.matmul(self.fb, spec) + 1e-6)              # B, n_mels, N
        mel = mel[..., :n_frames]
        if mel.shape[-1] < n_frames:
            mel = F.pad(mel, (0, n_frames - mel.shape[-1]), mode="replicate")
        mel = (mel - mel.mean(dim=(1, 2), keepdim=True)) / (mel.std(dim=(1, 2), keepdim=True) + 1e-5)
        return mel.unsqueeze(1)                                         # B,1,n_mels,4T


# ----------------------------------------------------------------------------- encoders
def block3d(i, o, k, s):
    return nn.Sequential(nn.Conv3d(i, o, k, s, tuple(x // 2 for x in k), bias=False), nn.BatchNorm3d(o), nn.ReLU(inplace=True))


def block2d(i, o, s):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class VisualEncoder(nn.Module):
    """Lightweight C3D-style encoder: keeps temporal resolution, reduces space 96 -> 6."""
    def __init__(self, C):
        super().__init__()
        self.body = nn.Sequential(
            block3d(3, 32, (3, 5, 5), (1, 2, 2)),
            block3d(32, 64, (3, 3, 3), (1, 2, 2)),
            block3d(64, 96, (3, 3, 3), (1, 2, 2)),
        )
        self.last = block3d(96, C, (3, 3, 3), (1, 2, 2))   # Grad-CAM target layer

    def forward(self, x):                                   # B,3,T,H,W
        a = self.last(self.body(x))                          # B,C,T,h,w
        return a.mean(dim=(3, 4))                            # B,C,T


class AudioEncoder(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.body = nn.Sequential(block2d(1, 32, (2, 2)), block2d(32, 64, (2, 2)), block2d(64, 96, (2, 1)))
        self.last = block2d(96, C, (2, 1))                  # Grad-CAM target layer

    def forward(self, mel, T):                              # B,1,F,4T
        a = self.last(self.body(mel))                        # B,C,F/16,T
        f = a.mean(dim=2)
        if f.shape[-1] != T:
            f = F.interpolate(f, size=T, mode="linear", align_corners=False)
        return f                                             # B,C,T


# ----------------------------------------------------------------------------- temporal module
class GroupedResBlock(nn.Module):
    def __init__(self, C, dil, groups=4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(C, C, 3, padding=dil, dilation=dil, groups=groups, bias=False), nn.BatchNorm1d(C), nn.ReLU(inplace=True),
            nn.Conv1d(C, C, 1, bias=False), nn.BatchNorm1d(C))

    def forward(self, x):
        return F.relu(x + self.conv(x))


class BoundaryModule(nn.Module):
    """Produces a frame-wise manipulation map M (logits) and, if bidirectional, start/end maps S,E."""
    def __init__(self, C_in, C, bidir):
        super().__init__()
        self.bidir = bidir
        self.inp = nn.Sequential(nn.Conv1d(C_in, C, 1, bias=False), nn.BatchNorm1d(C), nn.ReLU(inplace=True))
        self.body = nn.Sequential(GroupedResBlock(C, 1), GroupedResBlock(C, 2), GroupedResBlock(C, 4))
        self.map_head = nn.Conv1d(C, 1, 1)
        if bidir:
            self.se_head = nn.Conv1d(C, 2, 1)

    def _pass(self, x):
        h = self.body(self.inp(x))
        out = dict(h=h, M=self.map_head(h).squeeze(1))
        if self.bidir:
            se = self.se_head(h)
            out["S"], out["E"] = se[:, 0], se[:, 1]
        return out

    def forward(self, x):
        f = self._pass(x)
        if not self.bidir:
            return dict(h=f["h"], M=f["M"])
        b = self._pass(x.flip(-1))
        # in reversed time a start becomes an end and vice-versa
        Sb, Eb = b["E"].flip(-1), b["S"].flip(-1)
        Sf, Ef = torch.sigmoid(f["S"]), torch.sigmoid(f["E"])
        Sb, Eb = torch.sigmoid(Sb), torch.sigmoid(Eb)
        return dict(
            h=0.5 * (f["h"] + b["h"].flip(-1)),
            M=0.5 * (f["M"] + b["M"].flip(-1)),
            S=torch.sqrt((Sf * Sb).clamp(min=1e-6)), E=torch.sqrt((Ef * Eb).clamp(min=1e-6)),   # Eq. (13) geometric mean
            S_f=Sf, S_b=Sb, E_f=Ef, E_b=Eb)


# ----------------------------------------------------------------------------- heads / fusion
class SoftTopK(nn.Module):
    """Learnable soft top-k pooling (Eq. 20): s = sum softmax(p / tau) * p."""
    def __init__(self, tau):
        super().__init__()
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau)))

    def forward(self, p):                                   # B,T probabilities
        w = torch.softmax(p / self.log_tau.exp(), dim=-1)
        return (w * p).sum(-1).clamp(1e-6, 1 - 1e-6)


def binary_entropy(p):
    p = p.clamp(1e-6, 1 - 1e-6)
    return -(p * p.log() + (1 - p) * (1 - p).log()) / math.log(2.0)   # normalised to [0,1]


class AVDeepFakeNetLite(nn.Module):
    def __init__(self, m: ModelCfg, d: DataCfg = DataCfg()):
        super().__init__()
        self.m, self.d = m, d
        C = m.width
        if m.use_video:
            self.venc = VisualEncoder(C)
            self.vhead = nn.Conv1d(C, 1, 1)
            self.vbd = BoundaryModule(C + 1, C, m.use_bidir)
            self.vclip = SoftTopK(m.tau_init)
        if m.use_audio:
            self.logmel = LogMel(d)
            self.aenc = AudioEncoder(C)
            self.ahead = nn.Conv1d(C, 1, 1)
            self.abd = BoundaryModule(C + 1, C, m.use_bidir)
            self.aclip = SoftTopK(m.tau_init)
        if m.use_video and m.use_audio and m.fusion == "attn":
            self.attn = nn.Sequential(nn.Conv1d(2 * C, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv1d(64, 2, 1))
        self.avclip = SoftTopK(m.tau_init)

    # ---- single-modality stream: encoder -> frame head -> concat -> boundary module
    def _stream(self, feat, head, bd):
        Y = head(feat).squeeze(1)                                         # frame logits (Eq. 5)
        X = torch.cat([feat, torch.sigmoid(Y).unsqueeze(1)], dim=1)       # Eq. (7)
        o = bd(X)
        o["Y"] = Y
        o["P"] = torch.sigmoid(o["M"])
        return o

    def forward(self, video=None, wave=None, mel=None):
        T0 = video.shape[2] if video is not None else (mel.shape[-1] // 4 if mel is not None else int(wave.shape[-1] * self.d.fps // self.d.sr))
        feats = {}
        if self.m.use_video:
            feats["v"] = self.venc(video)                      # encoders may run in fp16 (AMP)
        mel_in = mel
        if self.m.use_audio:
            if mel_in is None:
                mel_in = self.logmel(wave, 4 * int(T0))
            feats["a"] = self.aenc(mel_in, int(T0))
        dev_type = next(iter(feats.values())).device.type
        with torch.autocast(device_type=dev_type, enabled=False):  # heads, fusion and pooling in fp32
            return self._head({k: f.float() for k, f in feats.items()}, mel_in, int(T0))

    def _head(self, feats, mel, T):
        out = {}
        streams = {}
        if "v" in feats:
            streams["v"] = self._stream(feats["v"], self.vhead, self.vbd)
        if "a" in feats:
            out["mel"] = mel
            streams["a"] = self._stream(feats["a"], self.ahead, self.abd)
        for k, o in streams.items():
            for n, val in o.items():
                if n != "h":
                    out[f"{n}_{k}"] = val
        B = next(iter(streams.values()))["P"].shape[0]
        dev = next(iter(streams.values()))["P"].device

        if len(streams) == 1:
            k = next(iter(streams))
            o = streams[k]
            Pf = o["P"]
            w = torch.ones(B, 1, T, device=dev)
            alpha = torch.ones(B, 1, device=dev)
            S, E = o.get("S"), o.get("E")
        else:
            v, a = streams["v"], streams["a"]
            if self.m.fusion == "attn":                                   # Eq. (15)
                w = torch.softmax(self.attn(torch.cat([v["h"], a["h"]], 1)), dim=1)
            else:
                w = torch.full((B, 2, T), 0.5, device=dev)
            if self.m.use_uncertainty:                                    # Eq. (17)-(18)
                H = torch.stack([binary_entropy(v["P"]).mean(-1), binary_entropy(a["P"]).mean(-1)], 1)
                alpha = torch.exp(-self.m.unc_lambda * H.detach())
            else:
                alpha = torch.ones(B, 2, device=dev)
            g = w * alpha.unsqueeze(-1)                                   # B,2,T
            Pm = torch.stack([v["P"], a["P"]], 1)
            Pf = (g * Pm).sum(1) / (g.sum(1) + 1e-6)                      # Eq. (16)/(19)
            S = E = None
            if self.m.use_bidir:
                gn = g / (g.sum(1, keepdim=True) + 1e-6)
                S = (gn * torch.stack([v["S"], a["S"]], 1)).sum(1)
                E = (gn * torch.stack([v["E"], a["E"]], 1)).sum(1)
        out["w"], out["alpha"] = w, alpha
        if S is not None:                                                 # temporal gate (Eq. 21-22)
            after_start = torch.cummax(S, dim=-1).values
            before_end = torch.cummax(E.flip(-1), dim=-1).values.flip(-1)
            G = after_start * before_end
            out["S"], out["E"], out["G"] = S, E, G
            Pg = Pf * (0.5 + 0.5 * G)
        else:
            Pg = Pf
        out["P_f"], out["P_g"] = Pf, Pg
        out["s_av"] = self.avclip(Pg)                                     # AVClipHead
        if "v" in streams:
            out["s_v"] = self.vclip(streams["v"]["P"])
        if "a" in streams:
            out["s_a"] = self.aclip(streams["a"]["P"])
        return out


def count_params(model):
    return sum(p.numel() for p in model.parameters())
