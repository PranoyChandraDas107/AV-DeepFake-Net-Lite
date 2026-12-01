"""Run the complete methodology on ONE video and explain the decision.

Steps (Figure 3.1):
  (1) input            : face frames (96 x 96, 25 fps) and 16 kHz audio -> log-mel spectrogram
  (2) encoders         : 3D CNN (video) and 2D CNN (audio)
  (3) frame heads      : Y_v, Y_a, concatenated with the features
  (4) boundary modules : bidirectional, 1D manipulation map + start / end probabilities
  (5) fusion           : attention weights w x entropy reliability alpha -> P_f, S, E;
                         temporal gate + soft top-k -> clip score; modality heads s_v, s_a
  (6) explainability   : spatial (3D Grad-CAM), spectral (audio Grad-CAM), temporal (maps), modality (w, alpha)
Output: REAL / FAKE, the forged time segments, a JSON report and an explanation figure.

python infer_explain.py --video my_clip.mp4 --run runs_full/FULL --out explain_out
"""
import argparse, json, os, subprocess, sys
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DataCfg, model_cfg_for
from model import AVDeepFakeNetLite
from dataset import MEAN, STD
from metrics import segments
from eval_full import face_crop_rgb, infer_video
from xai import GradCAM, explain_figure, to_np


def load_video(path, cfg):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or cfg.fps
    fps = fps if 10 < fps < 61 else cfg.fps
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(face_crop_rgb(f, cfg.size))
    cap.release()
    if len(frames) < 8:
        sys.exit("could not read enough frames from the video")
    cmd = ["ffmpeg", "-v", "quiet", "-i", path, "-f", "s16le", "-ac", "1", "-ar", str(cfg.sr), "-"]
    try:
        wave = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.int16).copy()
    except subprocess.CalledProcessError:
        wave = np.zeros(0, np.int16)
    return np.stack(frames), wave, fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--run", required=True, help="folder with best.pt and train_log.json")
    ap.add_argument("--out", default="explain_out")
    a = ap.parse_args()
    cfg = DataCfg()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = json.load(open(os.path.join(a.run, "train_log.json")))
    mcfg = model_cfg_for(log.get("name", "FULL"))
    model = AVDeepFakeNetLite(mcfg, cfg).to(dev)
    model.load_state_dict(torch.load(os.path.join(a.run, "best.pt"), map_location=dev))
    model.eval()
    thr = float(log["threshold"])

    frames, wave, fps = load_video(a.video, cfg)
    n = len(frames)
    o = infer_video(model, frames, wave, cfg, dev)                     # steps (1)-(5) over the whole video
    P = o["P"]
    segs = [(s / cfg.fps, e / cfg.fps) for s, e in segments(P >= 0.5)]
    fake = o["s_av"] >= thr
    report = dict(video=os.path.basename(a.video), frames=n, duration_s=round(n / cfg.fps, 2),
                  decision="FAKE" if fake else "REAL", score=round(o["s_av"], 4), threshold=round(thr, 4),
                  forged_segments_s=[[round(s, 2), round(e, 2)] for s, e in segs] if fake else [],
                  visual_manipulation_score=round(o["s_v"], 4), audio_manipulation_score=round(o["s_a"], 4),
                  manipulated_modality=("none (real)" if not fake else "video and audio" if o["s_v"] >= 0.5 and o["s_a"] >= 0.5 else
                                        "video" if o["s_v"] >= o["s_a"] else "audio"),
                  reliability_alpha=dict(video=round(float(o["alpha"][0]), 3), audio=round(float(o["alpha"][1]), 3)),
                  attention_w=dict(video=round(float(o["w"][0]), 3), audio=round(float(o["w"][1]), 3)))

    # step (6): explain the most suspicious 48-frame window
    T, spf = cfg.T, int(round(cfg.sr / cfg.fps))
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
    mel = model.logmel(wt, 4 * T)
    cam = GradCAM(model)
    out, cams = cam(video=v, mel=mel)
    yf_pred = (np.atleast_1d(to_np(out["P_f"])) >= 0.5).astype(np.uint8)          # predicted interval drawn as reference
    fig = os.path.join(a.out, "explanation.png")
    explain_figure(fig, frames[st:st + T], to_np(out["mel"])[0], cams, out, yf_pred,
                   f"{report['decision']} (score {report['score']:.3f}) | window {st / cfg.fps:.2f}-{(st + T) / cfg.fps:.2f} s"
                   f" | shaded = predicted forged frames")
    report["explained_window_s"] = [round(st / cfg.fps, 2), round((st + T) / cfg.fps, 2)]
    report["explanation_figure"] = fig
    json.dump(report, open(os.path.join(a.out, "report.json"), "w"), indent=2)
    np.save(os.path.join(a.out, "frame_probabilities.npy"), P)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
