"""Train the FULL AV-DeepFake-Net Lite model on the complete LAV-DF training set.

* Combines all prepared parts (e.g. part 1 + part 2 from prepare_full.py).
* Uses both GPUs of a Kaggle "T4 x2" session (DataParallel) when available.
* AdamW, linear warm-up + cosine learning-rate schedule, mixed precision.
* Checkpoints every epoch (last.pt) and keeps the best model on the validation split (best.pt).
* Stops cleanly before the Kaggle session limit (--hours) and RESUMES automatically in the next
  session when the previous output (last.pt) is attached as input.

python train_full.py --data_glob "/kaggle/input/**/index_train.npz" --out /kaggle/working/runs_full
"""
import argparse, glob, json, math, os, sys, time
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DataCfg, TrainCfg, model_cfg_for, to_dict
from dataset_full import ShardClips
from model import AVDeepFakeNetLite, count_params
from losses import total_loss
from metrics import clip_metrics, best_f1_threshold, safe_auc, localisation_metrics
from train import set_seed, to_dev, augment, forward, predict


def mem_info():
    try:
        import psutil
        vm = psutil.virtual_memory()
        rss = sum(p.memory_info().rss for p in [psutil.Process()] + psutil.Process().children(recursive=True))
        return f"[RAM used {vm.used / 2**30:.1f}/{vm.total / 2**30:.1f} GB, this job {rss / 2**30:.1f} GB]"
    except Exception:
        return ""


def find_roots(pattern):
    roots = sorted({os.path.dirname(p) for p in glob.glob(pattern, recursive=True)})
    if not roots:
        sys.exit(f"No prepared data found for pattern {pattern}. Attach the prepare-notebook outputs as input.")
    return roots


def find_resume(out_dir, pattern):
    own = os.path.join(out_dir, "last.pt")
    if os.path.exists(own):
        return own
    c = sorted(glob.glob(pattern, recursive=True), key=os.path.getmtime)
    return c[-1] if c else None


def lr_at(step, total, warm, base, floor=1e-6):
    if step < warm:
        return base * (step + 1) / warm
    p = (step - warm) / max(1, total - warm)
    return floor + 0.5 * (base - floor) * (1 + math.cos(math.pi * min(1.0, p)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_glob", default="/kaggle/input/**/index_train.npz")
    ap.add_argument("--out", default="/kaggle/working/runs_full")
    ap.add_argument("--resume_glob", default="/kaggle/input/**/runs_full/FULL/last.pt")
    ap.add_argument("--epochs", type=int, default=60, help="upper limit; the real number is planned from --total_hours")
    ap.add_argument("--total_hours", type=float, default=21.0, help="GPU hours for training over ALL sessions (30 h quota - preparation - evaluation - margin)")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--warmup_steps", type=int, default=1500)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--hours", type=float, default=11.0, help="stop and save before this many hours (Kaggle limit is 12 h)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_batches", type=int, default=0, help="debug only")
    ap.add_argument("--finalize_only", action="store_true",
                    help="no training: take best.pt, choose the threshold on validation and write train_log.json")
    ap.add_argument("--ckpt_every", type=int, default=600, help="also save last.pt every N steps inside an epoch")
    a = ap.parse_args()
    t_start = time.time()

    name = "FULL"
    out_dir = os.path.join(a.out, name)
    os.makedirs(out_dir, exist_ok=True)
    set_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mcfg, dcfg = model_cfg_for(name), DataCfg()
    tcfg = TrainCfg(epochs=a.epochs, batch_size=a.batch_size, lr=a.lr, patience=a.patience, num_workers=a.num_workers, seed=a.seed)

    roots = find_roots(a.data_glob)
    print("data parts:", roots, flush=True)
    tr = ShardClips(roots, "train", T=dcfg.T, train=True)
    va = ShardClips(roots, "dev", T=dcfg.T, train=False)
    print(f"train clips = {len(tr):,} | validation clips = {len(va):,}", flush=True)
    pin = dev.type == "cuda"
    tl = DataLoader(tr, a.batch_size, shuffle=True, num_workers=a.num_workers, pin_memory=pin, drop_last=True,
                    persistent_workers=a.num_workers > 0, prefetch_factor=2 if a.num_workers > 0 else None)
    vl = DataLoader(va, a.batch_size, shuffle=False, num_workers=a.num_workers, pin_memory=pin)

    core = AVDeepFakeNetLite(mcfg, dcfg).to(dev)
    n_gpu = torch.cuda.device_count()
    model = torch.nn.DataParallel(core) if n_gpu > 1 else core
    print(f"params = {count_params(core) / 1e6:.2f} M | device = {dev} x{max(n_gpu, 1)}", flush=True)
    opt = torch.optim.AdamW(core.parameters(), lr=a.lr, weight_decay=tcfg.weight_decay)
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    steps_per_epoch = len(tl) if not a.max_batches else min(len(tl), a.max_batches)

    state = dict(epoch=0, step=0, best=-1.0, bad=0, hist=[], train_seconds=0.0, planned_epochs=a.epochs)
    rp = find_resume(out_dir, a.resume_glob)
    if rp:
        ck = torch.load(rp, map_location=dev, weights_only=False)
        core.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        state.setdefault("train_seconds", sum(h["time_s"] for h in state["hist"]))
        state.setdefault("planned_epochs", a.epochs)
        print(f"RESUMED from {rp}: epoch {state['epoch']} done, best score {state['best']:.4f}", flush=True)
        src_best = os.path.join(os.path.dirname(rp), "best.pt")
        if os.path.exists(src_best) and os.path.abspath(src_best) != os.path.abspath(os.path.join(out_dir, "best.pt")):
            import shutil; shutil.copy(src_best, os.path.join(out_dir, "best.pt"))

    def save_last():
        torch.save(dict(model=core.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), state=state),
                   os.path.join(out_dir, "last.pt"))

    def is_finished():
        return (state["bad"] >= a.patience or state["epoch"] >= state["planned_epochs"]
                or state["train_seconds"] >= a.total_hours * 3600)
    if a.finalize_only:
        finished = True
    else:
        finished = is_finished()
    ep_times = [h["time_s"] for h in state["hist"]]
    print(f"plan: up to {state['planned_epochs']} epochs within {a.total_hours} GPU hours "
          f"(used so far {state['train_seconds'] / 3600:.2f} h)", flush=True)
    while not finished:
        ep = state["epoch"] + 1
        est = (np.mean(ep_times[-3:]) if ep_times else 0) * 1.1
        if state["train_seconds"] + est > a.total_hours * 3600 and ep_times:
            print(f"total training budget of {a.total_hours} h reached; finishing", flush=True)
            state["planned_epochs"] = state["epoch"]; finished = True
            break
        if time.time() - t_start + est > a.hours * 3600:
            save_last()
            json.dump(state["hist"], open(os.path.join(out_dir, "history.json"), "w"), indent=2)
            print(f"time budget reached before epoch {ep}; saved last.pt -> resume in the next session", flush=True)
            break
        model.train()
        t0, logs, skipped = time.time(), [], 0
        for bi, batch in enumerate(tl):
            if a.max_batches and bi >= a.max_batches:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(state["step"], state["planned_epochs"] * steps_per_epoch, a.warmup_steps, a.lr)
            batch = augment(to_dev(batch, dev), mcfg, tcfg)
            with torch.autocast(device_type=dev.type, enabled=use_amp):
                out = forward(model, batch, mcfg)
            loss, parts = total_loss(out, batch, mcfg, tcfg)
            opt.zero_grad(set_to_none=True)
            state["step"] += 1
            if not torch.isfinite(loss):
                skipped += 1
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(core.parameters(), tcfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            logs.append(parts)
            if bi % 500 == 0:
                print(f"  ep {ep} step {bi}/{steps_per_epoch} loss {parts['total']:.4f} lr {opt.param_groups[0]['lr']:.2e}"
                      f" ({(time.time() - t0) / 60:.1f} min) {mem_info()}", flush=True)
            if a.ckpt_every and bi and bi % a.ckpt_every == 0:
                save_last()      # mid-epoch safety copy (a crash then loses at most a few minutes)
        pr = predict(core, vl, mcfg, dev, use_amp)
        auc = safe_auc(pr["y"], pr["s_av"])
        loc = localisation_metrics(pr["P_f"], pr["yf"])
        score = loc["AP50"] + loc["frame_AUC"] + 0.5 * (auc if auc == auc else 0)
        tl_mean = {k: float(np.mean([l[k] for l in logs if k in l])) for k in logs[0]} if logs else {}
        rec = dict(epoch=ep, time_s=time.time() - t0, lr=opt.param_groups[0]["lr"], val_AUC=auc,
                   val_frame_AUC=loc["frame_AUC"], val_AP50=loc["AP50"], val_BF1=loc["Boundary_F1"], skipped=skipped,
                   **{f"train_{k}": v for k, v in tl_mean.items()})
        state["hist"].append(rec); ep_times.append(rec["time_s"]); state["epoch"] = ep
        state["train_seconds"] += rec["time_s"]
        if ep == 1:   # plan the number of epochs that fits into the GPU budget
            plan = int((a.total_hours * 3600) // (rec["time_s"] * 1.05))
            state["planned_epochs"] = max(2, min(a.epochs, plan))
            print(f"  one epoch takes {rec['time_s'] / 60:.1f} min -> planned epochs = {state['planned_epochs']} "
                  f"(~{state['planned_epochs'] * rec['time_s'] / 3600:.1f} GPU hours)", flush=True)
        print(f"[FULL] ep {ep:02d}  loss {tl_mean.get('total', float('nan')):.4f}  val AUC {auc:.4f}  "
              f"frame-AUC {loc['frame_AUC']:.4f}  AP@0.5 {loc['AP50']:.4f}  BF1 {loc['Boundary_F1']:.4f}  "
              f"({rec['time_s'] / 60:.1f} min)", flush=True)
        if score > state["best"]:
            state["best"], state["bad"] = score, 0
            torch.save(core.state_dict(), os.path.join(out_dir, "best.pt"))
            print(f"  new best model (score {score:.4f})", flush=True)
        else:
            state["bad"] += 1
        save_last()
        json.dump(state["hist"], open(os.path.join(out_dir, "history.json"), "w"), indent=2)
        finished = is_finished()
        if state["bad"] >= a.patience:
            print(f"early stopping after epoch {ep}", flush=True)

    if finished:
        if not os.path.exists(os.path.join(out_dir, "best.pt")):
            save_last()
            torch.save(core.state_dict(), os.path.join(out_dir, "best.pt"))
        core.load_state_dict(torch.load(os.path.join(out_dir, "best.pt"), map_location=dev))
        pr = predict(core, vl, mcfg, dev, use_amp)
        thr = best_f1_threshold(pr["y"], pr["s_av"])
        val = clip_metrics(pr["y"], pr["s_av"], thr)
        val["localisation"] = localisation_metrics(pr["P_f"], pr["yf"])
        json.dump(dict(name=name, run_name=name, seed=a.seed, history=state["hist"], val=val, threshold=thr,
                       params=count_params(core), data_parts=roots, n_train=len(tr), n_val=len(va),
                       cfg=to_dict(mcfg, tcfg, dcfg)), open(os.path.join(out_dir, "train_log.json"), "w"), indent=2)
        open(os.path.join(a.out, "TRAINING_COMPLETE"), "w").write(time.ctime())
        print(f"TRAINING COMPLETE. validation: {val}", flush=True)
    else:
        open(os.path.join(a.out, "TRAINING_INCOMPLETE_RESUME_NEXT_SESSION"), "w").write(
            f"epochs done: {state['epoch']} / {state['planned_epochs']}, GPU hours used for training: {state['train_seconds'] / 3600:.2f}\n")
        print(f"Session ended after epoch {state['epoch']}. Attach this output and run the notebook again to resume.", flush=True)


if __name__ == "__main__":
    main()
