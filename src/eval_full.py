"""Evaluate the trained FULL model on the COMPLETE LAV-DF test set (26,100 videos) with the
standard full-video protocol, and compare with the numbers reported by the base paper.

* Every test video is decoded completely; the model slides over it with 48-frame windows
  (stride 12, plus a horizontally flipped pass) and the maps of overlapping windows are averaged.
* Video-level detection: score = max over windows -> AUC, EER, accuracy, F1 (threshold from validation).
* Temporal localisation on the whole video: proposals from the frame map ->
  AP@0.5 / 0.7 / 0.75 / 0.95, AR@100 / 50 / 20 / 10, boundary F1.
* Robustness on a fixed ~1/9 subset of the test videos (motion blur, H.264 64 kbps, audio noise 10 dB).
* Efficiency (parameters, GFLOPs, latency), XAI on 300 fake + 100 real test clips, comparison table.

python eval_full.py --out /kaggle/working/results_full
"""
import argparse, csv, glob, json, os, random, shutil, subprocess, sys, tempfile, threading, time, zlib
import multiprocessing as mp
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DataCfg, model_cfg_for
from model import AVDeepFakeNetLite, count_params
from dataset import MEAN, STD
from metrics import (clip_metrics, safe_auc, segments, average_precision, average_recall, boundary_f1)
from evaluate import motion_blur, h264, add_noise, efficiency
from lavdf_stream import DEFAULT_URL, load_metadata, iter_videos

BASE = {  # Saleem et al. (2026), AV-DeepFake-Net: Table III (LAV-DF), Table IV (FF++), Table VI (efficiency)
    "AP50": 78.5, "AP70": 64.9, "AR100": 77.8, "Boundary_F1": 81.2,
    "AUC_FFpp": 97.1, "EER_FFpp": 5.2, "F1_FFpp": 95.6, "params_M": 21.7, "GFLOPs": 18.5, "latency_ms": 42.0}
THRS = tuple(np.round(np.arange(0.10, 0.951, 0.05), 2))


def face_crop_rgb(frame, size):
    h, w = frame.shape[:2]
    s = int(min(h, w) * 0.9)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return cv2.cvtColor(cv2.resize(frame[y0:y0 + s, x0:x0 + s], (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def frames_label(periods, n, fps):
    lab = np.zeros(n, np.uint8)
    for s, e in periods:
        a, b = int(np.floor(s * fps)), int(np.ceil(e * fps))
        lab[max(a, 0):min(b, n)] = 1
    return lab


def decode_job(job):
    fname, data, robust, cfg = job
    fd, path = tempfile.mkstemp(suffix=".mp4", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or cfg.fps
        fps = fps if 10 < fps < 61 else cfg.fps
        fr = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            fr.append(face_crop_rgb(f, cfg.size))
        cap.release()
        if len(fr) < 8:
            return dict(file=fname, ok=False)
        frames = np.stack(fr)
        cmd = ["ffmpeg", "-v", "quiet", "-i", path, "-f", "s16le", "-ac", "1", "-ar", str(cfg.sr), "-"]
        try:
            wave = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.int16).copy()
        except subprocess.CalledProcessError:
            wave = np.zeros(0, np.int16)
        out = dict(file=fname, ok=True, frames=frames, wave=wave, fps=float(fps))
        if robust:
            out["video_blur"] = motion_blur(frames)
            out["video_h264"] = h264(frames, fps=int(round(fps)))
            out["audio_noise_10dB"] = add_noise(wave, seed=zlib.crc32(fname.encode()))
        return out
    except Exception as e:
        print(f"  decode error {fname}: {e}", flush=True)
        return dict(file=fname, ok=False)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


@torch.no_grad()
def infer_video(model, frames, wave, cfg, dev, stride=12, tta=True):
    """Sliding 48-frame windows (stride 12) over the whole video; frame maps of overlapping windows are
    averaged. Test-time augmentation: the horizontally flipped video is evaluated as well and averaged."""
    T, spf = cfg.T, int(round(cfg.sr / cfg.fps))
    n = len(frames)
    if n < T:
        frames = np.concatenate([frames, np.repeat(frames[-1:], T - n, 0)], 0)
    N = len(frames)
    need = N * spf
    wave = wave[:need] if len(wave) >= need else np.pad(wave, (0, need - len(wave)))
    starts = list(range(0, N - T + 1, stride))
    if starts[-1] != N - T:
        starts.append(N - T)
    x = (frames.astype(np.float32) / 255.0 - MEAN) / STD
    vid = torch.from_numpy(np.stack([x[s:s + T] for s in starts])).permute(0, 4, 1, 2, 3).contiguous()
    aud = torch.from_numpy(np.stack([wave[s * spf:(s + T) * spf] for s in starts]).astype(np.float32) / 32768.0)
    views = [vid, vid.flip(-1)] if tta else [vid]
    keys = ("P_f", "S", "E", "s_av", "s_v", "s_a", "alpha")
    acc_o = None
    for vv in views:
        outs = []
        for b in range(0, len(starts), 32):
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                o = model(video=vv[b:b + 32].to(dev), wave=aud[b:b + 32].to(dev))
            d = {k: o[k].float().cpu().numpy() for k in keys if k in o}
            d["w"] = o["w"].float().mean(-1).cpu().numpy()
            outs.append(d)
        o = {k: np.concatenate([d[k] for d in outs]) for k in outs[0]}
        acc_o = o if acc_o is None else {k: acc_o[k] + o[k] for k in o}
    o = {k: v / len(views) for k, v in acc_o.items()}
    maps = {}
    for k in ("P_f", "S", "E"):
        if k not in o:
            continue
        acc, cnt = np.zeros(N, np.float32), np.zeros(N, np.float32)
        for i, s in enumerate(starts):
            acc[s:s + T] += o[k][i]; cnt[s:s + T] += 1
        maps[k] = (acc / np.maximum(cnt, 1))[:n]
    return dict(P=maps["P_f"], S=maps.get("S"), E=maps.get("E"), s_av=float(o["s_av"].max()), s_v=float(o["s_v"].max()),
                s_a=float(o["s_a"].max()), alpha=o["alpha"].mean(0), w=o["w"].mean(0))


def local_peaks(x, thr=0.05, k=15):
    if x is None or len(x) < 3:
        return []
    p = [i for i in range(len(x)) if x[i] >= thr and (i == 0 or x[i] >= x[i - 1]) and (i == len(x) - 1 or x[i] >= x[i + 1])]
    return sorted(p, key=lambda i: -x[i])[:k]


def soft_nms(props, sigma=0.5, top=100):
    props = sorted(props, key=lambda p: -p[2])
    out = []
    while props and len(out) < top:
        b = props.pop(0)
        out.append(b)
        rest = []
        for s, e, sc in props:
            inter = max(0, min(e, b[1]) - max(s, b[0])); union = max(e, b[1]) - min(s, b[0])
            o = inter / union if union > 0 else 0.0
            rest.append((s, e, sc * float(np.exp(-(o * o) / sigma))))
        props = sorted(rest, key=lambda p: -p[2])
    return out


def proposals_full(prob, S=None, E=None, max_len=150):
    """Proposals from (a) thresholding the fused map at 0.10 ... 0.95 and (b) pairing peaks of the
    start and end maps; scored by the mean fused probability (x boundary confidence), Soft-NMS, top 100."""
    best = {}
    for t in THRS:
        for s, e in segments(prob >= t):
            sc = float(prob[s:e].mean())
            if S is not None:
                sc = sc * float(max(S[max(s - 1, 0):s + 2].max(), 1e-3) * max(E[max(e - 2, 0):e + 1].max(), 1e-3)) ** 0.25
            best[(s, e)] = max(sc, best.get((s, e), 0.0))
    if S is not None and E is not None:
        for s in local_peaks(S):
            for e_last in local_peaks(E):
                e = e_last + 1
                if 0 < e - s <= max_len:
                    sc = float(prob[s:e].mean()) * float(np.sqrt(S[s] * E[e_last]))
                    best[(s, e)] = max(sc, best.get((s, e), 0.0))
    return soft_nms([(s, e, sc) for (s, e), sc in best.items()])


def loc_metrics(P_list, Y_list, S_list=None, E_list=None):
    S_list = S_list or [None] * len(P_list)
    E_list = E_list or [None] * len(P_list)
    props = [proposals_full(p, s, e) for p, s, e in zip(P_list, S_list, E_list)]
    gts = [segments(y) for y in Y_list]
    yall, pall = np.concatenate(Y_list), np.concatenate(P_list)
    r = dict(frame_AUC=safe_auc(yall, pall))
    for t in (0.5, 0.7, 0.75, 0.95):
        r[f"AP{int(round(t * 100))}"] = average_precision(props, gts, t)
    for k in (100, 50, 20, 10):
        r[f"AR{k}"] = average_recall(props, gts, k)
    seg05 = [[(s, e, 1.0) for s, e in segments(p >= 0.5)] for p in P_list]     # predicted segments
    r["Boundary_F1"] = boundary_f1(seg05, gts)
    return r


def save_xai_clip(d, frames, wave, yfull, mv, ma, fps, cfg, rng, xdir, rows):
    T, spf = cfg.T, int(round(cfg.sr / cfg.fps))
    n = len(frames)
    if n < T:
        return
    periods = segments(yfull)
    if periods:
        s, e = periods[rng.randrange(len(periods))]
        c = (s + e) // 2 + rng.randint(-T // 4, T // 4)
        st = int(np.clip(c - T // 2, 0, n - T))
    else:
        st = rng.randint(0, n - T)
    w = wave[st * spf:(st + T) * spf]
    if len(w) < T * spf:
        w = np.pad(w, (0, T * spf - len(w)))
    yf = yfull[st:st + T]
    yv, ya = yf * np.uint8(mv), yf * np.uint8(ma)
    cid = os.path.splitext(d)[0]
    np.savez(os.path.join(xdir, "test", cid + ".npz"), frames=frames[st:st + T], wave=w.astype(np.int16), yf=yf, yv=yv, ya=ya,
             y=np.uint8(yf.any()), y_v=np.uint8(yv.any()), y_a=np.uint8(ya.any()), modify_video=np.uint8(mv), modify_audio=np.uint8(ma))
    t = "real" if not yf.any() else ("both" if mv and ma else "video" if mv else "audio")
    rows.append(dict(id=cid, file=f"test/{d}", y=int(yf.any()), y_v=int(yv.any()), y_a=int(ya.any()), type=t))


def find_run(arg):
    if arg:
        return arg
    c = sorted(glob.glob("/kaggle/input/**/runs_full/FULL/train_log.json", recursive=True)
               + glob.glob("/kaggle/working/runs_full/FULL/train_log.json"), key=os.path.getmtime)
    if not c:
        sys.exit("train_log.json not found: attach the output of the training notebook (after TRAINING COMPLETE).")
    return os.path.dirname(c[-1])


def pct(x):
    return "–" if x is None or x != x else f"{100 * x:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=DEFAULT_URL)
    ap.add_argument("--run", default="")
    ap.add_argument("--out", default="/kaggle/working/results_full")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4)))
    ap.add_argument("--robust_mod", type=int, default=9, help="robustness on videos with crc32(name) %% mod == 0")
    ap.add_argument("--n_xai_fake", type=int, default=300)
    ap.add_argument("--n_xai_real", type=int, default=100)
    ap.add_argument("--max_videos", type=int, default=0, help="debug only")
    ap.add_argument("--test_dir", default="", help="folder with the raw test .mp4 files (skips the second download)")
    a = ap.parse_args()
    token = os.environ.get("HF_TOKEN", "")
    cfg = DataCfg()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = find_run(a.run)
    log = json.load(open(os.path.join(run, "train_log.json")))
    mcfg = model_cfg_for("FULL")
    model = AVDeepFakeNetLite(mcfg, cfg).to(dev)
    model.load_state_dict(torch.load(os.path.join(run, "best.pt"), map_location=dev))
    model.eval()
    thr = log["threshold"]
    print(f"model from {run} | threshold {thr:.4f} | device {dev}", flush=True)

    meta = load_metadata(a.source, token, cache=os.path.join(a.out, "lavdf_meta.json"))
    test_files = {f for f in meta if f.startswith("test/")}
    print(f"test videos in metadata: {len(test_files)}", flush=True)

    xdir = os.path.join(a.out, "xai_data")
    os.makedirs(os.path.join(xdir, "test"), exist_ok=True)
    xrows, xcount, rng = [], {"fake": 0, "real": 0}, random.Random(0)
    R = {k: [] for k in ("file", "y", "mv", "ma", "s_av", "s_v", "s_a", "alpha", "w")}
    P_list, Y_list, S_list, E_list = [], [], [], []
    rob = {k: dict(y=[], s=[], P=[], Y=[], S=[], E=[]) for k in ("clean", "video_blur", "video_h264", "audio_noise_10dB")}
    sem = threading.BoundedSemaphore(a.workers * 3)
    seen = {"n": 0}

    def test_videos():
        if a.test_dir and os.path.isdir(a.test_dir):
            for fname in sorted(os.listdir(a.test_dir)):
                if fname.endswith(".mp4"):
                    yield "test", fname, open(os.path.join(a.test_dir, fname), "rb").read()
        else:
            yield from iter_videos(a.source, token, splits=("test",))

    def jobs():
        for split, fname, data in test_videos():
            if f"test/{fname}" not in test_files:
                continue
            if a.max_videos and seen["n"] >= a.max_videos:
                break
            seen["n"] += 1
            sem.acquire()
            yield (fname, data, zlib.crc32(fname.encode()) % a.robust_mod == 0, cfg)

    t0, failed = time.time(), 0
    with mp.get_context("fork").Pool(a.workers) as pool:
        for d in pool.imap(decode_job, jobs(), chunksize=1):
            sem.release()
            if not d["ok"]:
                failed += 1
                continue
            m = meta[f"test/{d['file']}"]
            n, fps = len(d["frames"]), d["fps"]
            yfull = frames_label(m["fake_periods"], n, fps)
            o = infer_video(model, d["frames"], d["wave"], cfg, dev)
            R["file"].append(d["file"]); R["y"].append(int(len(m["fake_periods"]) > 0))
            R["mv"].append(int(m["modify_video"])); R["ma"].append(int(m["modify_audio"]))
            for k in ("s_av", "s_v", "s_a", "alpha", "w"):
                R[k].append(o[k])
            P_list.append(o["P"].astype(np.float16)); Y_list.append(yfull)
            S_list.append(None if o["S"] is None else o["S"].astype(np.float16))
            E_list.append(None if o["E"] is None else o["E"].astype(np.float16))
            if "video_blur" in d:
                rob["clean"]["y"].append(R["y"][-1]); rob["clean"]["s"].append(o["s_av"])
                rob["clean"]["P"].append(o["P"]); rob["clean"]["Y"].append(yfull)
                rob["clean"]["S"].append(o["S"]); rob["clean"]["E"].append(o["E"])
                for k in ("video_blur", "video_h264", "audio_noise_10dB"):
                    fr = d[k] if k.startswith("video") else d["frames"]
                    wv = d[k] if k.startswith("audio") else d["wave"]
                    if len(fr) != n:
                        fr = fr[:n] if len(fr) > n else np.concatenate([fr, np.repeat(fr[-1:], n - len(fr), 0)])
                    ok = infer_video(model, fr, wv, cfg, dev)
                    rob[k]["y"].append(R["y"][-1]); rob[k]["s"].append(ok["s_av"]); rob[k]["P"].append(ok["P"]); rob[k]["Y"].append(yfull)
                    rob[k]["S"].append(ok["S"]); rob[k]["E"].append(ok["E"])
            kind = "fake" if R["y"][-1] else "real"
            lim = a.n_xai_fake if kind == "fake" else a.n_xai_real
            if xcount[kind] < lim and zlib.crc32(d["file"].encode()) % 7 == 3:
                save_xai_clip(d["file"], d["frames"], d["wave"], yfull, m["modify_video"], m["modify_audio"], fps, cfg, rng, xdir, xrows)
                xcount[kind] += 1
            k = len(R["file"])
            if k % 1000 == 0:
                el = time.time() - t0
                print(f"  {k} test videos in {el / 60:.1f} min ({k / el:.1f}/s), failed {failed}", flush=True)
    print(f"evaluated {len(R['file'])} videos, failed {failed}", flush=True)

    # ------------------------------------------------------------------ metrics
    y, s = np.array(R["y"]), np.array(R["s_av"])
    mv, ma = np.array(R["mv"]), np.array(R["ma"])
    P32 = [p.astype(np.float32) for p in P_list]
    res = dict(n_videos=int(len(y)), n_fake=int(y.sum()), failed=failed, threshold=thr, protocol="full-video, sliding 48-frame windows, stride 12, flip TTA, threshold + boundary-pair proposals, Soft-NMS")
    res["video_level"] = clip_metrics(y, s, thr)
    f32 = lambda L: [None if x is None else x.astype(np.float32) for x in L]
    res["localisation"] = loc_metrics(P32, Y_list, f32(S_list), f32(E_list))
    res["modality_heads"] = dict(AUC_s_v_vs_modify_video=safe_auc(mv, np.array(R["s_v"])),
                                 AUC_s_a_vs_modify_audio=safe_auc(ma, np.array(R["s_a"])))
    types = np.where(y == 0, "real", np.where(mv & ma, "both", np.where(mv == 1, "video", "audio")))
    al, ww = np.array(R["alpha"]), np.array(R["w"])
    res["by_type"] = {t: dict(n=int((types == t).sum()), acc=float(((s[types == t] >= thr).astype(int) == y[types == t]).mean()),
                              alpha_v=float(al[types == t, 0].mean()), alpha_a=float(al[types == t, 1].mean()),
                              w_v=float(ww[types == t, 0].mean()), w_a=float(ww[types == t, 1].mean()))
                      for t in ("real", "video", "audio", "both") if (types == t).any()}
    res["robustness_subset"] = {}
    for k, v in rob.items():
        if v["y"]:
            res["robustness_subset"][k] = dict(n=len(v["y"]), **clip_metrics(np.array(v["y"]), np.array(v["s"]), thr),
                                               AP50=loc_metrics(v["P"], v["Y"], v["S"], v["E"])["AP50"])
    res["efficiency"] = efficiency(model, mcfg, dev)
    json.dump(res, open(os.path.join(a.out, "test_results_full.json"), "w"), indent=2)
    np.savez_compressed(os.path.join(a.out, "test_video_scores.npz"), fname=np.array(R["file"]), y=y, s_av=s,
                        s_v=np.array(R["s_v"]), s_a=np.array(R["s_a"]), mv=mv, ma=ma)

    # ------------------------------------------------------------------ comparison with the base paper
    V, L, E = res["video_level"], res["localisation"], res["efficiency"]
    rows = [("mAP@0.5 (LAV-DF, %)", BASE["AP50"], 100 * L["AP50"], True),
            ("mAP@0.7 (LAV-DF, %)", BASE["AP70"], 100 * L["AP70"], True),
            ("AR@100 (LAV-DF, %)", BASE["AR100"], 100 * L["AR100"], True),
            ("Boundary F1 (LAV-DF, %)", BASE["Boundary_F1"], 100 * L["Boundary_F1"], True),
            ("AUC (%) [base: FF++, ours: LAV-DF]", BASE["AUC_FFpp"], 100 * V["AUC"], True),
            ("EER (%) [base: FF++, ours: LAV-DF]", BASE["EER_FFpp"], 100 * V["EER"], False),
            ("F1 (%) [base: FF++, ours: LAV-DF]", BASE["F1_FFpp"], 100 * V["F1"], True),
            ("Parameters (M)", BASE["params_M"], E["params_M"], False),
            ("GFLOPs", BASE["GFLOPs"], E["GFLOPs"] or float("nan"), False),
            ("Latency per clip (ms) [base: RTX 4050, ours: " + E.get("device", "") + "]", BASE["latency_ms"], E.get("latency_ms_fp32", float("nan")), False)]
    with open(os.path.join(a.out, "comparison_vs_base_paper.md"), "w") as fh:
        fh.write("| Metric | AV-DeepFake-Net (reported) | Ours (full LAV-DF test) | Ours better? |\n|---|---|---|---|\n")
        for nm, b, o, hi in rows:
            better = (o > b) if hi else (o < b)
            fh.write(f"| {nm} | {b:.2f} | {o:.2f} | {'yes' if better else 'no'} |\n")
        fh.write("\nAUC/EER/F1 of the base paper are measured on FaceForensics++; ours are video-level results on the "
                 "full LAV-DF test set, so these three rows are not a like-for-like comparison.\n")
    with open(os.path.join(a.out, "table_full_results.md"), "w") as fh:
        fh.write(f"Full LAV-DF test set: {res['n_videos']} videos ({res['n_fake']} fake)\n\n")
        fh.write("| AUC | EER | ACC | F1 | AP@0.5 | AP@0.7 | AP@0.75 | AP@0.95 | AR@100 | AR@50 | AR@20 | AR@10 | BF1 |\n|" + "---|" * 13 + "\n")
        fh.write("| " + " | ".join(pct(V[k]) for k in ("AUC", "EER", "ACC", "F1")) + " | "
                 + " | ".join(pct(L[k]) for k in ("AP50", "AP70", "AP75", "AP95", "AR100", "AR50", "AR20", "AR10", "Boundary_F1")) + " |\n\n")
        fh.write("Robustness subset (video-level AUC / AP@0.5):\n\n| Condition | n | AUC | AP@0.5 |\n|---|---|---|---|\n")
        for k, v in res["robustness_subset"].items():
            fh.write(f"| {k} | {v['n']} | {pct(v['AUC'])} | {pct(v['AP50'])} |\n")
    print(open(os.path.join(a.out, "comparison_vs_base_paper.md")).read(), flush=True)

    # ------------------------------------------------------------------ explainability on saved test clips
    with open(os.path.join(xdir, "test.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["id", "file", "y", "y_v", "y_a", "type"])
        wr.writeheader(); wr.writerows(xrows)
    try:
        from evaluate import evaluate as eval_clips
        import xai
        xr = os.path.join(a.out, "xai_run")
        os.makedirs(xr, exist_ok=True)
        shutil.copy(os.path.join(run, "best.pt"), xr); shutil.copy(os.path.join(run, "train_log.json"), xr)
        eval_clips(xr, xdir)
        xai.run(xr, xdir, os.path.join(a.out, "xai"))
        os.remove(os.path.join(xr, "best.pt"))
    except Exception as e:
        print("XAI step failed:", repr(e), flush=True)
    shutil.copy(os.path.join(run, "train_log.json"), os.path.join(a.out, "train_log.json"))
    shutil.rmtree(xdir, ignore_errors=True)
    shutil.make_archive(a.out, "zip", a.out)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {a.out}.zip", flush=True)


if __name__ == "__main__":
    main()
