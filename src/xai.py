"""Multi-level explainability for AV-DeepFake-Net Lite.

Level 1  spatial   : 3D Grad-CAM on the last visual conv block   -> where on the face
Level 2  spectral  : Grad-CAM on the last audio conv block       -> which time-frequency region
Level 3  temporal  : intrinsic frame-level maps (Y_v, Y_a, P_f, S, E) -> when
Level 4  modality  : attention weights w and entropy reliability alpha -> which modality was trusted

Quantitative evaluation of the explanations
  * temporal pointing game (does the most salient frame fall inside the forged interval?)
  * temporal IoU of the intrinsic map vs. ground truth
  * deletion test (masking the top-20 % salient region vs. a random 20 % region)
  * reliability weights under controlled degradations (empirical version of Fig. 2 of the base paper)

python xai.py --data /kaggle/working/data --run /kaggle/working/runs/FULL --out /kaggle/working/results/xai
"""
import argparse, json, os, sys
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import AVClips, frames_to_tensor
from evaluate import load_run
from metrics import segments


class GradCAM:
    """Grad-CAM for both streams.

    * each modality is explained by its OWN decision head (visual map from s_v, audio map from s_a),
      because the fused score is dominated by whichever modality the attention trusts;
      maps w.r.t. the fused score s_av are also returned for comparison;
    * the target layer is the penultimate block (12 x 12 spatial cells for video, 8 mel bands for
      audio) instead of the final 6 x 6 block, which gives finer maps.
    """
    def __init__(self, model, layer="body"):
        self.model, self.acts, self.h = model, {}, []
        for name, mod in (("v", getattr(model, "venc", None)), ("a", getattr(model, "aenc", None))):
            if mod is not None:
                tgt = mod.body if layer == "body" else mod.last
                self.h.append(tgt.register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def fn(m, i, o):
            self.acts[name] = o
        return fn

    @staticmethod
    def _cam(A, G, dims):
        cam = F.relu((G.mean(dim=dims, keepdim=True) * A).sum(1, keepdim=True))
        return cam

    def __call__(self, video=None, wave=None, mel=None):
        self.model.zero_grad(set_to_none=True)
        self.acts = {}
        with torch.enable_grad():
            if video is not None:
                video = video.detach().requires_grad_(False)
            out = self.model(video=video, wave=wave, mel=mel)
            cams = {}
            for k in ("v", "a"):
                if k not in self.acts or not self.acts[k].requires_grad:
                    continue
                A = self.acts[k]
                for tname, target in ((k, f"s_{k}"), (k + "_av", "s_av")):
                    if target not in out:
                        continue
                    G = torch.autograd.grad(out[target].sum(), A, retain_graph=True)[0]
                    if k == "v":
                        cam = self._cam(A.detach(), G, (2, 3, 4))
                        cam = F.interpolate(cam, size=(video.shape[2], video.shape[3], video.shape[4]), mode="trilinear", align_corners=False)[0, 0]
                    else:
                        cam = self._cam(A.detach(), G, (2, 3))
                        cam = F.interpolate(cam, size=out["mel"].shape[-2:], mode="bilinear", align_corners=False)[0, 0]
                    cams[tname] = (cam / (cam.max() + 1e-8)).cpu().numpy()
        out = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in out.items()}
        return out, cams

    def remove(self):
        for h in self.h:
            h.remove()


def to_np(x):
    return x[0].float().cpu().numpy() if torch.is_tensor(x) else x


def temporal_saliency(cams, T):
    def to_T(x):
        return x.reshape(T, -1).mean(1) if len(x) % T == 0 else np.interp(np.linspace(0, len(x) - 1, T), np.arange(len(x)), x)
    s = {}
    for k in ("v", "v_av"):
        if k in cams:
            s["gradcam_" + k] = cams[k].mean(axis=(1, 2))
    for k in ("a", "a_av"):
        if k in cams:
            s["gradcam_" + k] = to_T(cams[k].mean(0))
    for k in list(s):
        s[k] = s[k] / (s[k].max() + 1e-8)
    return s


def explain_figure(path, frames, mel, cams, out, yf, title, n_show=6):
    T = len(yf)
    has_a = "a" in cams
    rows = 4 if has_a else 3
    fig = plt.figure(figsize=(14, 2.6 * rows))
    gs = fig.add_gridspec(rows, n_show)
    gt = segments(yf)
    centre = int(np.mean([(s + e) / 2 for s, e in gt])) if gt else T // 2
    idx = np.clip(np.linspace(centre - T // 3, centre + T // 3, n_show).astype(int), 0, T - 1)
    for j, t in enumerate(idx):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(frames[t])
        if "v" in cams:
            ax.imshow(cams["v"][t], cmap="jet", alpha=0.45, vmin=0, vmax=1)
        ax.set_title(f"frame {t}" + (" (fake)" if yf[t] else ""), fontsize=9, color="red" if yf[t] else "black")
        ax.axis("off")
    r = 1
    if has_a:
        ax = fig.add_subplot(gs[1, :])
        ax.imshow(mel, aspect="auto", origin="lower", cmap="gray")
        ax.imshow(cams["a"], aspect="auto", origin="lower", cmap="jet", alpha=0.45, vmin=0, vmax=1)
        for s, e in gt:
            ax.axvspan(4 * s, 4 * e, color="red", alpha=0.15)
        ax.set_ylabel("mel bin"); ax.set_title("Audio Grad-CAM on log-mel spectrogram (red = forged interval)", fontsize=10)
        r = 2
    ax = fig.add_subplot(gs[r, :])
    t = np.arange(T)
    for s, e in gt:
        ax.axvspan(s, e, color="red", alpha=0.15, label="ground-truth forged" if s == gt[0][0] else None)
    for k, lab, st in (("Y_v", "visual frame prob.", "--"), ("Y_a", "audio frame prob.", ":")):
        if k in out:
            ax.plot(t, 1 / (1 + np.exp(-to_np(out[k]))), st, label=lab)
    ax.plot(t, to_np(out["P_f"]), lw=2, label="fused map P_f")
    if "S" in out:
        ax.plot(t, to_np(out["S"]), lw=1, alpha=0.7, label="start S")
        ax.plot(t, to_np(out["E"]), lw=1, alpha=0.7, label="end E")
    ax.set_ylim(-0.02, 1.02); ax.set_xlim(0, T - 1); ax.set_xlabel("frame"); ax.legend(fontsize=7, ncol=6, loc="upper right")
    ax.set_title("Temporal explanation", fontsize=10)
    ax = fig.add_subplot(gs[r + 1, :2])
    w, a = to_np(out["w"]).mean(-1), to_np(out["alpha"])
    if len(w) == 2:
        x = np.arange(2)
        ax.bar(x - 0.2, w, 0.4, label="attention w"); ax.bar(x + 0.2, a, 0.4, label="reliability alpha")
        ax.set_xticks(x); ax.set_xticklabels(["video", "audio"]); ax.set_ylim(0, 1.05); ax.legend(fontsize=7)
        ax.set_title("Modality contribution", fontsize=10)
    else:
        ax.axis("off")
    ax = fig.add_subplot(gs[r + 1, 2:])
    ax.axis("off")
    txt = f"clip score s_av = {float(to_np(out['s_av'])):.3f}"
    for k in ("s_v", "s_a"):
        if k in out:
            txt += f"\n{k} = {float(to_np(out[k])):.3f}"
    ax.text(0.0, 0.5, txt, fontsize=11, va="center", family="monospace")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def mask_video(frames, cam, frac, rng=None):
    """Replace exactly `frac` of the pixels of every frame (the most salient ones, or random ones)
    with a strongly blurred version."""
    out = frames.copy()
    H, W = frames.shape[1:3]
    k = int(round(frac * H * W))
    for t in range(len(frames)):
        blur = cv2.GaussianBlur(frames[t], (21, 21), 10)
        if rng is None:
            idx = np.argsort(-cam[t].ravel(), kind="stable")[:k]
        else:
            idx = rng.choice(H * W, k, replace=False)
        m = np.zeros(H * W, bool); m[idx] = True; m = m.reshape(H, W)
        out[t][m] = blur[m]
    return out


def run(run_dir, data_root, out_dir, n_quant=300, n_fig=4, seed=0):
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, mcfg, log = load_run(run_dir, dev)
    thr = log["threshold"]
    ds = AVClips(data_root, "test")
    pr = np.load(os.path.join(run_dir, "test_predictions.npz"))
    cam = GradCAM(model)
    rng = np.random.default_rng(seed)

    scores, y = pr["s_av"], pr["y"]
    types = np.array([ds.rows[i]["type"] for i in pr["idx"]])
    # ---------- qualitative figures: best detected example of every type + one failure
    picks = []
    for t in ["video", "audio", "both"]:
        m = np.where((types == t) & (scores >= thr))[0]
        if len(m):
            picks.append((t, m[np.argmax(scores[m])]))
    m = np.where((types == "real") & (scores < thr))[0]
    if len(m):
        picks.append(("real", m[np.argmin(scores[m])]))
    m = np.where((y == 1) & (scores < thr))[0]
    if len(m):
        picks.append(("missed_fake", m[np.argmin(scores[m])]))
    for name, k in picks[: n_fig + 1]:
        item = ds[int(pr["idx"][k])]
        d = np.load(os.path.join(ds.dir, ds.rows[int(pr["idx"][k])]["id"] + ".npz"))
        v = item["video"][None].to(dev) if mcfg.use_video else None
        w = item["wave"][None].to(dev) if mcfg.use_audio else None
        mel = model.logmel(w, 4 * len(d["yf"])) if mcfg.use_audio else None
        out, cams = cam(video=v, mel=mel)
        explain_figure(os.path.join(out_dir, f"xai_{name}.png"), d["frames"], to_np(out["mel"])[0] if "mel" in out else None,
                       cams, out, d["yf"], f"{log['name']}  |  type = {name}  |  file = {ds.rows[int(pr['idx'][k])]['file']}")

    # ---------- quantitative: pointing game, temporal IoU, deletion
    # Each explanation is evaluated only where it CAN be right: the visual map on clips whose video
    # was manipulated, the audio map on clips whose audio was manipulated.
    fake_idx = np.where((y == 1) & (scores >= thr))[0]
    rng.shuffle(fake_idx)
    fake_idx = fake_idx[:n_quant]
    hits, base, tious = {}, {}, []
    FR = (0.1, 0.2, 0.3)
    dele = {f"{m}_{kind}_{int(f * 100)}": [] for m in ("video_pixels", "audio_frames", "audio_bins")
            for kind in ("top", "rand") for f in FR}
    dele_fused = {"video_pixels_top_20": [], "video_pixels_rand_20": [], "audio_frames_top_20": [], "audio_frames_rand_20": []}
    for k in fake_idx:
        i = int(pr["idx"][k])
        item = ds[i]
        d = np.load(os.path.join(ds.dir, ds.rows[i]["id"] + ".npz"))
        yf = d["yf"]; T = len(yf)
        mv, ma = bool(d["modify_video"]), bool(d["modify_audio"])
        v = item["video"][None].to(dev) if mcfg.use_video else None
        w = item["wave"][None].to(dev) if mcfg.use_audio else None
        mel = model.logmel(w, 4 * T) if mcfg.use_audio else None
        out, cams = cam(video=v, mel=mel)
        tol = np.convolve(yf, np.ones(3), "same") > 0                     # +-1 frame tolerance
        sal = temporal_saliency(cams, T)
        sal["intrinsic_P_f"] = to_np(out["P_f"])
        if mv and "gradcam_v" in sal and "gradcam_a" in sal and ma:
            sal["gradcam_manipulated_modality"] = 0.5 * (sal["gradcam_v"] + sal["gradcam_a"])
        elif mv and "gradcam_v" in sal:
            sal["gradcam_manipulated_modality"] = sal["gradcam_v"]
        elif ma and "gradcam_a" in sal:
            sal["gradcam_manipulated_modality"] = sal["gradcam_a"]
        for name, sv in sal.items():
            if name.startswith("gradcam_v") and not mv:
                continue
            if name.startswith("gradcam_a") and not ma:
                continue
            hits.setdefault(name, []).append(bool(tol[int(np.argmax(sv))]))
            base.setdefault(name, []).append(float(tol.mean()))
        pb = to_np(out["P_f"]) >= 0.5
        inter, union = (pb & (yf > 0)).sum(), (pb | (yf > 0)).sum()
        tious.append(inter / union if union else 0.0)
        with torch.no_grad():
            if "v" in cams and mv:
                s0v, s0 = float(to_np(out["s_v"])), float(to_np(out["s_av"]))
                for f in FR:
                    for kind, r in (("top", None), ("rand", rng)):
                        fm = mask_video(d["frames"], cams["v"], f, r)
                        o = model(video=frames_to_tensor(fm)[None].to(dev), mel=mel)
                        dele[f"video_pixels_{kind}_{int(f * 100)}"].append(s0v - float(o["s_v"][0]))
                        if f == 0.2:
                            dele_fused[f"video_pixels_{kind}_20"].append(s0 - float(o["s_av"][0]))
            if "a" in cams and ma:
                s0a, s0 = float(to_np(out["s_a"])), float(to_np(out["s_av"]))
                ca = torch.from_numpy(cams["a"]).to(dev)
                col = ca.mean(0)                                           # saliency of each mel frame
                for f in FR:
                    n_col = max(1, int(round(f * col.numel())))
                    for kind in ("top", "rand"):
                        # (1) delete whole time frames (columns), filled with the mean (0 after normalisation)
                        idx = torch.topk(col, n_col).indices if kind == "top" else torch.randperm(col.numel(), device=dev)[:n_col]
                        mel2 = mel.clone(); mel2[0, 0][:, idx] = 0.0
                        o = model(video=v, mel=mel2)
                        dele[f"audio_frames_{kind}_{int(f * 100)}"].append(s0a - float(o["s_a"][0]))
                        if f == 0.2:
                            dele_fused[f"audio_frames_{kind}_20"].append(s0 - float(o["s_av"][0]))
                        # (2) delete time-frequency bins, filled with the mean
                        nb = int(round(f * ca.numel()))
                        flat = torch.topk(ca.flatten(), nb).indices if kind == "top" else torch.randperm(ca.numel(), device=dev)[:nb]
                        mel3 = mel.clone(); mel3[0, 0].view(-1)[flat] = 0.0
                        o = model(video=v, mel=mel3)
                        dele[f"audio_bins_{kind}_{int(f * 100)}"].append(s0a - float(o["s_a"][0]))
    cam.remove()
    mean = lambda v: float(np.mean(v)) if len(v) else None
    win = {}
    for m in ("video_pixels", "audio_frames", "audio_bins"):
        for f in FR:
            t_, r_ = dele[f"{m}_top_{int(f * 100)}"], dele[f"{m}_rand_{int(f * 100)}"]
            if t_:
                win[f"{m}_{int(f * 100)}"] = float(np.mean(np.array(t_) > np.array(r_)))
    res = dict(
        n_fake_clips_evaluated=int(len(fake_idx)),
        pointing_game={k: mean(v) for k, v in hits.items()},
        pointing_game_n={k: len(v) for k, v in hits.items()},
        pointing_game_random_baseline={k: mean(v) for k, v in base.items()},
        temporal_IoU_Pf=mean(tious),
        deletion_mean_drop_own_modality_score=({k: mean(v) for k, v in dele.items()}),
        deletion_top_beats_random_fraction=win,
        deletion_mean_drop_fused_score=({k: mean(v) for k, v in dele_fused.items()}),
        deletion_n={k: len(v) for k, v in dele.items() if k.endswith("_20")},
    )
    # deletion curves figure
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    for ax, m, ttl in zip(axes, ("video_pixels", "audio_frames", "audio_bins"),
                          ("Visual: delete pixels (blur)", "Audio: delete time frames (mean fill)", "Audio: delete T-F bins (mean fill)")):
        tops = [res["deletion_mean_drop_own_modality_score"][f"{m}_top_{int(f * 100)}"] for f in FR]
        rnds = [res["deletion_mean_drop_own_modality_score"][f"{m}_rand_{int(f * 100)}"] for f in FR]
        if None in tops:
            ax.axis("off"); continue
        x = [int(f * 100) for f in FR]
        ax.plot(x, tops, "o-", label="most salient first (Grad-CAM)")
        ax.plot(x, rnds, "s--", label="random")
        ax.set_xlabel("% of input deleted"); ax.set_ylabel("drop in modality score"); ax.set_title(ttl, fontsize=10); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "deletion_curves.png"), dpi=150); plt.close(fig)

    # ---------- reliability under degradation (needs evaluate.py --robustness first)
    tr = os.path.join(run_dir, "test_results.json")
    if os.path.exists(tr):
        R = json.load(open(tr))
        rel = {}
        for cond in ["clean", "video_blur", "video_h264", "audio_noise_10dB"]:
            if cond in R and "by_type" in R[cond]:
                bt = R[cond]["by_type"]
                vals = [(b["n"], b.get("alpha_v"), b.get("alpha_a"), b.get("w_v"), b.get("w_a")) for b in bt.values() if "alpha_v" in b]
                if vals:
                    n = np.array([x[0] for x in vals], float)
                    rel[cond] = {nm: float(np.sum(n * np.array([x[j] for x in vals])) / n.sum())
                                 for j, nm in ((1, "alpha_v"), (2, "alpha_a"), (3, "w_v"), (4, "w_a"))}
        res["reliability_under_degradation"] = rel
        if rel:
            fig, axes = plt.subplots(1, len(rel), figsize=(3.2 * len(rel), 3), sharey=True)
            axes = np.atleast_1d(axes)
            for ax, (cond, r) in zip(axes, rel.items()):
                ax.bar(["video", "audio"], [r["alpha_v"], r["alpha_a"]], color=["#4C72B0", "#DD8452"])
                for x, val in enumerate([r["alpha_v"], r["alpha_a"]]):
                    ax.text(x, val + 0.02, f"{val:.2f}", ha="center", fontsize=9)
                ax.set_title(cond, fontsize=10); ax.set_ylim(0, 1.1)
            axes[0].set_ylabel("mean reliability weight alpha")
            fig.suptitle("Measured entropy-based reliability weights under degradation (test set)")
            fig.tight_layout(); fig.savefig(os.path.join(out_dir, "reliability_weights.png"), dpi=150); plt.close(fig)
        bt = R["clean"].get("by_type", {})
        if bt and "w_v" in next(iter(bt.values()), {}):
            ks = [k for k in ["real", "video", "audio", "both"] if k in bt]
            fig, ax = plt.subplots(figsize=(6, 3.2))
            x = np.arange(len(ks))
            ax.bar(x - 0.2, [bt[k]["w_v"] for k in ks], 0.4, label="w_video")
            ax.bar(x + 0.2, [bt[k]["w_a"] for k in ks], 0.4, label="w_audio")
            ax.set_xticks(x); ax.set_xticklabels(ks); ax.set_ylabel("mean attention weight"); ax.legend()
            ax.set_title("Attention weights by manipulation type (test set)")
            fig.tight_layout(); fig.savefig(os.path.join(out_dir, "attention_by_type.png"), dpi=150); plt.close(fig)
    with open(os.path.join(out_dir, "xai_results.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/kaggle/working/data")
    ap.add_argument("--run", default="/kaggle/working/runs/FULL")
    ap.add_argument("--out", default="/kaggle/working/results/xai")
    ap.add_argument("--n_quant", type=int, default=300)
    a = ap.parse_args()
    run(a.run, a.data, a.out, a.n_quant)
