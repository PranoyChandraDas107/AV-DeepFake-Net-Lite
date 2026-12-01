"""Inference engine for the web app: one video in, REAL / FAKE decision + explanation out.
Uses exactly the same preprocessing, model and sliding-window protocol as src/eval_full.py."""
import base64, json, os, subprocess, sys, tempfile, threading
import numpy as np
import cv2
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
from config import DataCfg, model_cfg_for          # noqa: E402
from model import AVDeepFakeNetLite                # noqa: E402
from dataset import MEAN, STD                      # noqa: E402
from metrics import segments                       # noqa: E402
from eval_full import face_crop_rgb, infer_video   # noqa: E402
from xai import GradCAM, explain_figure, to_np     # noqa: E402


class Detector:
    def __init__(self, ckpt=None, device=None):
        self.cfg = DataCfg()
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = ckpt or os.path.join(ROOT, "checkpoints", "best.pt")
        self.model = AVDeepFakeNetLite(model_cfg_for("FULL"), self.cfg).to(self.dev)
        self.model.load_state_dict(torch.load(ckpt, map_location=self.dev))
        self.model.eval()
        try:   # decision threshold chosen on the validation set during training
            self.thr = float(json.load(open(os.path.join(ROOT, "results", "train_log.json")))["threshold"])
        except Exception:
            self.thr = 0.501
        self.lock = threading.Lock()

    # ------------------------------------------------------------------ input
    def _load(self, path, max_seconds):
        cfg = self.cfg
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise ValueError("The video file could not be opened.")
        fps = cap.get(cv2.CAP_PROP_FPS) or cfg.fps
        fps = fps if 5 < fps < 121 else cfg.fps
        limit = int(max_seconds * fps)
        frames, truncated = [], False
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if len(frames) >= limit:
                truncated = True
                break
            frames.append(face_crop_rgb(f, cfg.size))
        cap.release()
        if len(frames) < 8:
            raise ValueError("The video is too short or has no readable frames (need at least 8).")
        frames = np.stack(frames)
        if abs(fps - cfg.fps) > 1.0:                      # the model works at 25 fps
            idx = np.round(np.arange(0, len(frames) / fps * cfg.fps) * fps / cfg.fps).astype(int)
            frames = frames[np.clip(idx, 0, len(frames) - 1)]
        cmd = ["ffmpeg", "-v", "quiet", "-t", str(max_seconds), "-i", path, "-vn", "-f", "s16le", "-ac", "1",
               "-ar", str(cfg.sr), "-"]
        try:
            wave = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True, timeout=120).stdout,
                                 np.int16).copy()
        except Exception:
            wave = np.zeros(0, np.int16)
        return frames, wave, truncated

    # ---------------------------------------------------------------- predict
    def predict(self, path, explain=True, max_seconds=120):
        cfg, dev = self.cfg, self.dev
        frames, wave, truncated = self._load(path, max_seconds)
        has_audio = bool(len(wave) > cfg.sr // 2 and np.abs(wave).max() > 50)
        n = len(frames)
        with self.lock:
            o = infer_video(self.model, frames, wave, cfg, dev)
            P = o["P"]
            fake = o["s_av"] >= self.thr
            segs = [(s / cfg.fps, e / cfg.fps) for s, e in segments(P >= 0.5)] if fake else []
            if fake:
                kind = ("video and audio" if o["s_v"] >= 0.5 and o["s_a"] >= 0.5
                        else "video" if o["s_v"] >= o["s_a"] else "audio")
            else:
                kind = "none"
            res = dict(
                decision="FAKE" if fake else "REAL", score=round(o["s_av"], 4), threshold=round(self.thr, 4),
                duration_s=round(n / cfg.fps, 2), frames=n, fps=cfg.fps, truncated=truncated, has_audio=has_audio,
                forged_segments_s=[[round(s, 2), round(e, 2)] for s, e in segs],
                manipulated_modality=kind,
                video_score=round(o["s_v"], 4), audio_score=round(o["s_a"], 4),
                alpha=dict(video=round(float(o["alpha"][0]), 3), audio=round(float(o["alpha"][1]), 3)),
                weight=dict(video=round(float(o["w"][0]), 3), audio=round(float(o["w"][1]), 3)),
                timeline=[round(float(x), 3) for x in self._resample(P, 400)])
            if explain:
                try:
                    res["explanation_png"] = self._explain(frames, wave, P, res)
                except Exception as e:          # the decision is still valid without the figure
                    res["explanation_error"] = str(e)
        return res

    @staticmethod
    def _resample(P, k):
        if len(P) <= k:
            return P
        idx = np.linspace(0, len(P) - 1, k).astype(int)
        return P[idx]

    def _explain(self, frames, wave, P, res):
        """Grad-CAM + temporal + modality explanation of the most suspicious 48-frame window."""
        cfg, dev = self.cfg, self.dev
        n, T, spf = len(frames), cfg.T, int(round(cfg.sr / cfg.fps))
        if n >= T:
            st = int(np.clip(int(np.argmax(np.convolve(P, np.ones(T), "valid"))), 0, n - T))
        else:
            st = 0
            frames = np.concatenate([frames, np.repeat(frames[-1:], T - n, 0)])
        w = wave[st * spf:(st + T) * spf]
        w = np.pad(w, (0, max(0, T * spf - len(w))))
        x = (frames[st:st + T].astype(np.float32) / 255.0 - MEAN) / STD
        v = torch.from_numpy(x).permute(3, 0, 1, 2)[None].contiguous().to(dev)
        wt = torch.from_numpy(w.astype(np.float32) / 32768.0)[None].to(dev)
        mel = self.model.logmel(wt, 4 * T)
        out, cams = GradCAM(self.model)(video=v, mel=mel)
        yf = (np.atleast_1d(to_np(out["P_f"])) >= 0.5).astype(np.uint8)
        with tempfile.TemporaryDirectory() as d:
            fp = os.path.join(d, "x.png")
            explain_figure(fp, frames[st:st + T], to_np(out["mel"])[0], cams, out, yf,
                           f"{res['decision']} (score {res['score']:.3f}) | window {st / cfg.fps:.2f}-{(st + T) / cfg.fps:.2f} s"
                           f" | shaded = predicted forged frames")
            return base64.b64encode(open(fp, "rb").read()).decode()
