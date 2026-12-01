"""ONE-CLICK overnight pipeline for a single Kaggle GPU session (Save & Run All, then go to sleep).

  Stage 1  stream LAV-DF once: pre-process ALL 78,703 training videos + 5,000 validation videos,
           and keep the raw 26,100 test videos on the scratch disk (outside /kaggle/working)
  Stage 2  train the FULL model; the number of epochs is planned automatically so that training
           ends in time for the evaluation (whole run < Kaggle's 12-hour limit)
  Stage 3  full-video evaluation on the complete test set, robustness, efficiency, XAI and the
           comparison table with the base paper  ->  /kaggle/working/results_full.zip

Checkpoints (best.pt, last.pt, train_log.json) are saved in /kaggle/working/runs_full, so the model
can be trained further later with notebooks 1a / 1b / 2 if you wish.

python run_overnight.py
"""
import argparse, json, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd, log):
    print("\n$ " + " ".join(cmd), flush=True)
    with open(log, "a") as fh:
        p = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            print(line, end="", flush=True)
            fh.write(line)
        return p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session_hours", type=float, default=11.4, help="whole run must finish before Kaggle's 12 h limit")
    ap.add_argument("--eval_reserve_hours", type=float, default=2.5, help="time kept for stage 3")
    ap.add_argument("--scratch", default="/tmp/avdf_scratch", help="large temporary disk (not saved)")
    ap.add_argument("--work", default="/kaggle/working")
    ap.add_argument("--source", default="")
    ap.add_argument("--max_train", type=int, default=0, help="debug only")
    a = ap.parse_args()
    t0 = time.time()
    data, test_raw = os.path.join(a.scratch, "lavdf_full"), os.path.join(a.scratch, "test_raw")
    runs, res = os.path.join(a.work, "runs_full"), os.path.join(a.work, "results_full")
    log = os.path.join(a.work, "pipeline_log.txt")
    os.makedirs(a.scratch, exist_ok=True); os.makedirs(a.work, exist_ok=True)
    free = shutil.disk_usage(a.scratch).free / 2 ** 30
    print(f"free scratch disk: {free:.0f} GB (needs about 30 GB)", flush=True)
    src = ["--source", a.source] if a.source else []
    status = {}

    # ---------------- stage 1: data
    if not os.path.exists(os.path.join(data, "index_train.npz")):
        rc = run([sys.executable, "prepare_full.py", "--part", "1", "--nparts", "1", "--out", data,
                  "--save_test_raw", test_raw] + src + (["--max_train", str(a.max_train)] if a.max_train else []), log)
        if rc != 0:
            sys.exit("stage 1 (data preparation) failed - see the log above")
    status["stage1_hours"] = (time.time() - t0) / 3600
    print(f"\n=== stage 1 done after {status['stage1_hours']:.2f} h", flush=True)

    # ---------------- stage 2: training with an automatic epoch plan (crash-safe: resumes automatically)
    log_json = os.path.join(runs, "FULL", "train_log.json")
    base = [sys.executable, "train_full.py", "--data_glob", os.path.join(data, "index_train.npz"), "--out", runs,
            "--resume_glob", "/kaggle/input/**/runs_full/FULL/last.pt", "--epochs", "60", "--batch_size", "32", "--num_workers", "4"]
    total = None
    for attempt in range(1, 6):
        left = a.session_hours - (time.time() - t0) / 3600 - a.eval_reserve_hours
        if left < 0.3:
            break
        if total is None:
            total = left                      # GPU hours for the whole training plan of this session
        print(f"=== stage 2 (attempt {attempt}): {left:.2f} h left for training", flush=True)
        rc = run(base + ["--total_hours", f"{total:.3f}", "--hours", f"{left:.3f}"], log)
        print(f"training process exit code: {rc}", flush=True)
        if os.path.exists(log_json):
            break
        if not os.path.exists(os.path.join(runs, "FULL", "last.pt")):
            sys.exit("stage 2 (training) failed before the first checkpoint - see the log above")
        print("training stopped early -> resuming from the last checkpoint", flush=True)
    if not os.path.exists(log_json):
        print("=== no time left for more training: finalising the best checkpoint", flush=True)
        run(base + ["--finalize_only", "--total_hours", "1", "--hours", "1"], log)
    if not os.path.exists(log_json):
        sys.exit("stage 2 (training) failed - see the log above")
    status["stage2_hours"] = (time.time() - t0) / 3600 - status["stage1_hours"]

    # ---------------- stage 3: evaluation + XAI + comparison
    print(f"=== stage 3: evaluation (elapsed {(time.time() - t0) / 3600:.2f} h)", flush=True)
    rc = run([sys.executable, "eval_full.py", "--run", os.path.join(runs, "FULL"), "--out", res, "--test_dir", test_raw] + src, log)
    status["stage3_hours"] = (time.time() - t0) / 3600 - status["stage1_hours"] - status["stage2_hours"]
    status["total_hours"] = (time.time() - t0) / 3600
    json.dump(status, open(os.path.join(a.work, "pipeline_status.json"), "w"), indent=2)
    if rc != 0:
        sys.exit("stage 3 (evaluation) failed - the trained model is in runs_full; run notebook 3 to evaluate it")
    print("\n=== ALL DONE", status, flush=True)
    print(open(os.path.join(res, "comparison_vs_base_paper.md")).read(), flush=True)


if __name__ == "__main__":
    main()
