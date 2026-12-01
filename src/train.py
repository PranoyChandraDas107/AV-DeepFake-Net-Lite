"""Train one configuration of AV-DeepFake-Net Lite.

python train.py --data /kaggle/working/data --name FULL --out /kaggle/working/runs
"""
import argparse, json, os, random, sys, time
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DataCfg, TrainCfg, model_cfg_for, to_dict, ABLATIONS
from dataset import AVClips
from model import AVDeepFakeNetLite, count_params
from losses import total_loss
from metrics import clip_metrics, best_f1_threshold, safe_auc


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def to_dev(batch, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def augment(batch, mcfg, tcfg):
    """Audio-noise augmentation and modality dropout (with consistent relabelling)."""
    B = batch["y"].shape[0]
    dev = batch["y"].device
    if mcfg.use_audio and tcfg.p_noise > 0:
        w = batch["wave"]
        m = (torch.rand(B, device=dev) < tcfg.p_noise).float().unsqueeze(1)
        snr = torch.empty(B, 1, device=dev).uniform_(*tcfg.snr_range)
        p = w.pow(2).mean(1, keepdim=True) + 1e-8
        noise = torch.randn_like(w) * torch.sqrt(p / 10 ** (snr / 10))
        batch["wave"] = w + m * noise
    if mcfg.use_audio and mcfg.use_video and tcfg.p_drop > 0:
        r = torch.rand(B, device=dev)
        drop_a = r < tcfg.p_drop
        drop_v = (r >= tcfg.p_drop) & (r < 2 * tcfg.p_drop)
        if drop_a.any():
            batch["wave"][drop_a] = 0
            for k_to, k_from in (("y", "y_v"), ("yf", "yv"), ("ys", "ys_v"), ("ye", "ye_v")):
                batch[k_to][drop_a] = batch[k_from][drop_a]
            batch["y_a"][drop_a] = 0; batch["ya"][drop_a] = 0
        if drop_v.any():
            batch["video"][drop_v] = 0
            for k_to, k_from in (("y", "y_a"), ("yf", "ya"), ("ys", "ys_a"), ("ye", "ye_a")):
                batch[k_to][drop_v] = batch[k_from][drop_v]
            batch["y_v"][drop_v] = 0; batch["yv"][drop_v] = 0
    return batch


def model_inputs(batch, mcfg):
    return dict(video=batch["video"] if mcfg.use_video else None,
                wave=batch["wave"] if mcfg.use_audio else None)


def forward(model, batch, mcfg):
    if not mcfg.use_video:  # audio-only: give the model T via a mel of the right length
        T = batch["yf"].shape[1]
        mel = model.logmel(batch["wave"], 4 * T)
        return model(video=None, wave=None, mel=mel)
    return model(**model_inputs(batch, mcfg))


@torch.no_grad()
def predict(model, loader, mcfg, dev, amp=True):
    model.eval()
    keys = ["s_av", "s_v", "s_a", "P_f", "alpha", "w"]
    acc = {k: [] for k in keys + ["y", "y_v", "y_a", "yf", "idx"]}
    for batch in loader:
        batch = to_dev(batch, dev)
        with torch.autocast(device_type=dev.type, enabled=amp and dev.type == "cuda"):
            out = forward(model, batch, mcfg)
        for k in keys:
            if k in out:
                v = out[k].float()
                if k == "w":
                    v = v.mean(-1)
                acc[k].append(v.cpu().numpy())
        for k in ["y", "y_v", "y_a", "yf", "idx"]:
            acc[k].append(batch[k].cpu().numpy())
    return {k: np.concatenate(v) for k, v in acc.items() if len(v)}


def train(name, data_root, out_root, tcfg=TrainCfg(), dcfg=DataCfg(), max_batches=None, run_name=None):
    set_seed(tcfg.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mcfg = model_cfg_for(name)
    run_name = run_name or name
    out_dir = os.path.join(out_root, run_name)
    os.makedirs(out_dir, exist_ok=True)
    tr = AVClips(data_root, "train", train=True)
    va = AVClips(data_root, "dev")
    pin = dev.type == "cuda"
    tl = DataLoader(tr, tcfg.batch_size, shuffle=True, num_workers=tcfg.num_workers, pin_memory=pin, drop_last=True)
    vl = DataLoader(va, tcfg.batch_size, shuffle=False, num_workers=tcfg.num_workers, pin_memory=pin)

    model = AVDeepFakeNetLite(mcfg, dcfg).to(dev)
    print(f"[{name}] params = {count_params(model) / 1e6:.2f} M  | device = {dev}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    use_amp = tcfg.amp and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    hist, best, bad = [], -1.0, 0
    for ep in range(1, tcfg.epochs + 1):
        model.train()
        t0, logs, n_skipped = time.time(), [], 0
        for bi, batch in enumerate(tl):
            if max_batches and bi >= max_batches:
                break
            batch = augment(to_dev(batch, dev), mcfg, tcfg)
            with torch.autocast(device_type=dev.type, enabled=use_amp):
                out = forward(model, batch, mcfg)
            loss, parts = total_loss(out, batch, mcfg, tcfg)   # computed in fp32
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                n_skipped += 1
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            logs.append(parts)
        pr = predict(model, vl, mcfg, dev, use_amp)
        auc = safe_auc(pr["y"], pr["s_av"])
        fauc = safe_auc(pr["yf"].ravel(), pr["P_f"].ravel())
        sched.step(auc if auc == auc else 0)
        if n_skipped:
            print(f"[{name}] warning: skipped {n_skipped} non-finite batches", flush=True)
        tl_mean = {k: float(np.mean([l[k] for l in logs if k in l])) for k in logs[0]}
        rec = dict(epoch=ep, time_s=time.time() - t0, lr=opt.param_groups[0]["lr"], val_AUC=auc, val_frame_AUC=fauc, **{f"train_{k}": v for k, v in tl_mean.items()})
        hist.append(rec)
        print(f"[{name}] ep {ep:02d}  loss {tl_mean['total']:.4f}  val AUC {auc:.4f}  frame-AUC {fauc:.4f}  ({rec['time_s']:.0f}s)", flush=True)
        score = auc + 0.5 * fauc if fauc == fauc else auc
        if score > best:
            best, bad = score, 0
            torch.save(model.state_dict(), os.path.join(out_dir, "best.pt"))
        else:
            bad += 1
            if bad >= tcfg.patience:
                print(f"[{name}] early stop at epoch {ep}", flush=True)
                break
    # decision threshold chosen on the validation split (never on test)
    model.load_state_dict(torch.load(os.path.join(out_dir, "best.pt"), map_location=dev))
    pr = predict(model, vl, mcfg, dev, use_amp)
    thr = best_f1_threshold(pr["y"], pr["s_av"])
    val = clip_metrics(pr["y"], pr["s_av"], thr)
    with open(os.path.join(out_dir, "train_log.json"), "w") as fh:
        json.dump(dict(name=name, run_name=run_name, seed=tcfg.seed, history=hist, val=val, threshold=thr, params=count_params(model),
                       cfg=to_dict(mcfg, tcfg, dcfg)), fh, indent=2)
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/kaggle/working/data")
    ap.add_argument("--out", default="/kaggle/working/runs")
    ap.add_argument("--name", default="FULL", choices=list(ABLATIONS))
    ap.add_argument("--epochs", type=int, default=TrainCfg.epochs)
    ap.add_argument("--batch_size", type=int, default=TrainCfg.batch_size)
    ap.add_argument("--num_workers", type=int, default=TrainCfg.num_workers)
    a = ap.parse_args()
    train(a.name, a.data, a.out, TrainCfg(epochs=a.epochs, batch_size=a.batch_size, num_workers=a.num_workers))
