"""Test-set evaluation: clip-level detection, temporal localisation, robustness, efficiency,
and modality-reliability statistics (alpha / attention weights).

python evaluate.py --data /kaggle/working/data --run /kaggle/working/runs/FULL [--robustness] [--efficiency]
"""
import argparse, json, os, subprocess, sys, tempfile, time
import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DataCfg, TrainCfg, model_cfg_for
from dataset import AVClips
from model import AVDeepFakeNetLite, count_params
from metrics import clip_metrics, localisation_metrics
from train import predict, forward


# ----------------------------------------------------------------------------- degradations
def motion_blur(frames, k=9):
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0 / k
    return np.stack([cv2.filter2D(f, -1, ker) for f in frames])


def h264(frames, kbps=64, fps=25):
    T, H, W, _ = frames.shape
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "c.mp4")
        cmd = ["ffmpeg", "-v", "quiet", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
               "-i", "-", "-c:v", "libx264", "-b:v", f"{kbps}k", "-pix_fmt", "yuv420p", p]
        try:
            subprocess.run(cmd, input=frames.tobytes(), check=True)
            cap = cv2.VideoCapture(p)
            out = []
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            cap.release()
            if len(out) >= T:
                return np.stack(out[:T])
        except Exception:
            pass
    # fallback: strong JPEG compression per frame
    return np.stack([cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 15])[1], 1) for f in frames])


def add_noise(wave, snr_db=10, seed=0):
    w = wave.astype(np.float32)
    p = np.mean(w ** 2) + 1e-9
    n = np.random.default_rng(seed).normal(0, np.sqrt(p / 10 ** (snr_db / 10)), w.shape)
    return np.clip(w + n, -32768, 32767).astype(np.int16)


DEGRADATIONS = {
    "clean": None,
    "video_blur": lambda f, w: (motion_blur(f), w),
    "video_h264": lambda f, w: (h264(f), w),
    "audio_noise_10dB": lambda f, w: (f, add_noise(w)),
}


# ----------------------------------------------------------------------------- helpers
def load_run(run_dir, dev):
    log = json.load(open(os.path.join(run_dir, "train_log.json")))
    mcfg = model_cfg_for(log["name"])
    model = AVDeepFakeNetLite(mcfg, DataCfg()).to(dev)
    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location=dev))
    model.eval()
    return model, mcfg, log


def type_breakdown(ds, pr, thr):
    types = np.array([ds.rows[i]["type"] for i in pr["idx"]])
    out = {}
    for t in ["real", "video", "audio", "both"]:
        m = types == t
        if m.sum():
            out[t] = dict(n=int(m.sum()), acc=float(((pr["s_av"][m] >= thr).astype(int) == pr["y"][m]).mean()),
                          mean_score=float(pr["s_av"][m].mean()))
            if "alpha" in pr and pr["alpha"].shape[1] == 2:
                out[t]["alpha_v"], out[t]["alpha_a"] = map(float, pr["alpha"][m].mean(0))
                out[t]["w_v"], out[t]["w_a"] = map(float, pr["w"][m].mean(0))
    return out


@torch.no_grad()
def efficiency(model, mcfg, dev, T=48, size=96, runs=100):
    from torch.utils.flop_counter import FlopCounterMode
    v = torch.randn(1, 3, T, size, size, device=dev) if mcfg.use_video else None
    w = torch.randn(1, T * 640, device=dev) if mcfg.use_audio else None
    def call():
        if not mcfg.use_video:
            return model(mel=model.logmel(w, 4 * T))
        return model(video=v, wave=w)
    res = dict(params_M=count_params(model) / 1e6,
               size_MB=sum(p.numel() * p.element_size() for p in model.parameters()) / 2 ** 20)
    try:
        with FlopCounterMode(display=False) as fc:
            call()
        res["GFLOPs"] = fc.get_total_flops() / 1e9
    except Exception as e:
        res["GFLOPs"] = None
    for mode in ["fp32", "fp16"]:
        if mode == "fp16" and dev.type != "cuda":
            continue
        with torch.autocast(device_type=dev.type, enabled=(mode == "fp16")):
            for _ in range(10):
                call()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(runs):
                call()
            if dev.type == "cuda":
                torch.cuda.synchronize()
        res[f"latency_ms_{mode}"] = (time.perf_counter() - t0) / runs * 1000
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        call()
        res["peak_mem_MB_bs1"] = torch.cuda.max_memory_allocated() / 2 ** 20
        res["device"] = torch.cuda.get_device_name(0)
    else:
        res["device"] = "cpu"
    return res


def evaluate(run_dir, data_root, robustness=False, eff=False, batch_size=8, num_workers=2):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, mcfg, log = load_run(run_dir, dev)
    thr = log["threshold"]
    result = dict(name=log["name"], threshold=thr)
    degr = DEGRADATIONS if robustness else {"clean": None}
    for dname, fn in degr.items():
        if fn is not None and ((dname.startswith("video") and not mcfg.use_video) or (dname.startswith("audio") and not mcfg.use_audio)):
            continue
        ds = AVClips(data_root, "test", transform=fn)
        dl = DataLoader(ds, batch_size, shuffle=False, num_workers=num_workers)
        pr = predict(model, dl, mcfg, dev)
        r = dict(clip=clip_metrics(pr["y"], pr["s_av"], thr))
        if dname == "clean":
            r["localisation"] = localisation_metrics(pr["P_f"], pr["yf"])
            r["by_type"] = type_breakdown(ds, pr, thr)
            for k in ("s_v", "s_a"):
                if k in pr:
                    lab = pr["y_v" if k == "s_v" else "y_a"]
                    r[f"modality_head_{k}"] = dict(AUC_vs_own_label=clip_metrics(lab, pr[k], 0.5)["AUC"],
                                                   AUC_vs_any_fake=clip_metrics(pr["y"], pr[k], 0.5)["AUC"])
            np.savez(os.path.join(run_dir, "test_predictions.npz"), **pr)
        else:
            r["by_type"] = type_breakdown(ds, pr, thr)
        result[dname] = r
        print(f"[{log['name']}] {dname:18s} AUC={r['clip']['AUC']:.4f} EER={r['clip']['EER']:.4f} F1={r['clip']['F1']:.4f}", flush=True)
    if eff:
        result["efficiency"] = efficiency(model, mcfg, dev)
        print(f"[{log['name']}] efficiency {result['efficiency']}", flush=True)
    with open(os.path.join(run_dir, "test_results.json"), "w") as fh:
        json.dump(result, fh, indent=2)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/kaggle/working/data")
    ap.add_argument("--run", required=True)
    ap.add_argument("--robustness", action="store_true")
    ap.add_argument("--efficiency", action="store_true")
    a = ap.parse_args()
    evaluate(a.run, a.data, a.robustness, a.efficiency)
