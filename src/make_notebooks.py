import json, os
H = os.path.dirname(os.path.abspath(__file__))
FILES = ["run_overnight.py", "config.py", "model.py", "losses.py", "metrics.py", "dataset.py", "train.py", "evaluate.py", "xai.py",
         "lavdf_stream.py", "dataset_full.py", "prepare_full.py", "train_full.py", "eval_full.py"]
def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
def write_cells(files):
    cells = [code("import os\nos.makedirs('/kaggle/working/avdf_full', exist_ok=True)")]
    for f in files:
        cells.append(code(f"%%writefile /kaggle/working/avdf_full/{f}\n" + open(os.path.join(H, f)).read()))
    return cells
TOKEN = code("from kaggle_secrets import UserSecretsClient\nimport os\nos.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')\nprint('token loaded:', len(os.environ['HF_TOKEN']) > 0)")
def nb(cells):
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}

for part in (1, 2):
    cells = [md(f"# Step {part}: prepare FULL LAV-DF training data — part {part} of 2\n"
                "**Settings:** Accelerator = **GPU T4 x2**, Internet = **On**, "
                "Add-ons → Secrets → **HF_TOKEN**.\n\nThen **Save Version → Save & Run All (Commit)**. "
                + ("Part 1 also writes the 5,000-video validation subset." if part == 1 else "")),
             md("## 1. Code files")] + write_cells(["config.py", "lavdf_stream.py", "prepare_full.py"]) + [
             md("## 2. Environment"), code("!nvidia-smi\nimport os; print('CPU cores:', os.cpu_count())"),
             md("## 3. HuggingFace token"), TOKEN,
             md("## 4. Stream the archive and pre-process (the 25.6 GB tar is never stored)"),
             code(f"!cd /kaggle/working/avdf_full && python prepare_full.py --part {part} --nparts 2 --out /kaggle/working/lavdf_full_part{part}"),
             code(f"!du -sh /kaggle/working/lavdf_full_part{part}; cat /kaggle/working/lavdf_full_part{part}/prep_info.json")]
    json.dump(nb(cells), open(os.path.join(H, "notebooks", f"1{'ab'[part-1]}_prepare_full_part{part}.ipynb"), "w"), indent=1)

cells = [md("# Step 2: train AV-DeepFake-Net Lite (FULL) on the complete LAV-DF training set\n"
            "**Settings:** Accelerator = **GPU T4 x2**, Internet = Off (not needed).\n\n"
            "**Inputs (Add Input → Your Work → Notebooks):** the outputs of *both* preparation notebooks (part 1 and part 2).\n\n"
            "Then **Save Version → Save & Run All (Commit)**. Each session stops by itself before Kaggle's 12-hour limit (about 3 sessions in total).\n\n"
            "* If the output contains `TRAINING_COMPLETE` → go to Step 3.\n"
            "* If it contains `TRAINING_INCOMPLETE_RESUME_NEXT_SESSION` → add **this notebook's own output** as an extra input and "
            "run Save & Run All again; training resumes from `last.pt`."),
         md("## 1. Code files")] + write_cells(FILES) + [
         md("## 2. Environment"), code("!nvidia-smi\nimport torch; print(torch.__version__, torch.cuda.device_count(), 'GPU(s)')\n!ls /kaggle/input"),
         md("## 3. Train: the number of epochs is planned automatically so that training uses at most 21 GPU hours in total (30 h quota − data preparation − evaluation − margin); automatic resume between sessions"),
         code("!cd /kaggle/working/avdf_full && python train_full.py --data_glob '/kaggle/input/**/index_train.npz' --out /kaggle/working/runs_full --epochs 60 --total_hours 21 --batch_size 32 --num_workers 4 --hours 11.0"),
         code("!ls -la /kaggle/working/runs_full /kaggle/working/runs_full/FULL\n!tail -c 1500 /kaggle/working/runs_full/FULL/history.json")]
json.dump(nb(cells), open(os.path.join(H, "notebooks", "2_train_full.ipynb"), "w"), indent=1)

cells = [md("# Step 3: evaluate on the COMPLETE LAV-DF test set (26,100 videos) + XAI + comparison with the base paper\n"
            "**Settings:** Accelerator = **GPU T4 x2** (or P100), Internet = **On**, Secret **HF_TOKEN**.\n\n"
            "**Input:** the output of the training notebook (the version that says `TRAINING_COMPLETE`).\n\n"
            "Then **Save Version → Save & Run All (Commit)**. Download `results_full.zip` from the Output tab."),
         md("## 1. Code files")] + write_cells(FILES) + [
         md("## 2. HuggingFace token"), TOKEN,
         md("## 3. Full-video evaluation, robustness, efficiency, XAI"),
         code("!cd /kaggle/working/avdf_full && python eval_full.py --out /kaggle/working/results_full"),
         md("## 4. Results"),
         code("print(open('/kaggle/working/results_full/comparison_vs_base_paper.md').read())\nprint(open('/kaggle/working/results_full/table_full_results.md').read())")]
json.dump(nb(cells), open(os.path.join(H, "notebooks", "3_evaluate_full.ipynb"), "w"), indent=1)
cells = [md("# ONE-CLICK overnight pipeline: data -> training -> evaluation -> XAI -> comparison with the base paper\n"
            "**Settings (right panel):** Accelerator = **GPU T4 x2**, Internet = **On**, Add-ons → Secrets → **HF_TOKEN** (tick it).\n\n"
            "Then **Save Version → Save & Run All (Commit) → Save** and close the browser. Everything runs in ONE session "
            "(< 12 h): stage 1 prepares the full LAV-DF data on the scratch disk, stage 2 trains with an automatic epoch plan, "
            "stage 3 evaluates on all 26,100 test videos. Next morning download **results_full.zip** from the Output tab.\n\n"
            "**Continue an interrupted run:** Edit → Add Input → Your Work → Notebooks → add THIS notebook (its previous version). "
            "Training then resumes from `runs_full/FULL/last.pt` instead of starting from epoch 1. If training crashes inside a session, "
            "the pipeline resumes it automatically and always continues to the evaluation."),
         md("## 1. Code files")] + write_cells(FILES) + [
         md("## 2. Environment"), code("!nvidia-smi\nimport os, shutil; print('CPU cores:', os.cpu_count(), '| free disk GB:', shutil.disk_usage('/tmp').free // 2**30)"),
         md("## 3. HuggingFace token"), TOKEN,
         md("## 4. Run everything (about 11 hours)"),
         code("!cd /kaggle/working/avdf_full && python run_overnight.py"),
         md("## 5. Results"),
         code("import os\nfor p in ['/kaggle/working/results_full/comparison_vs_base_paper.md', '/kaggle/working/results_full/table_full_results.md', '/kaggle/working/pipeline_status.json']:\n    if os.path.exists(p):\n        print(open(p).read())\n!ls -la /kaggle/working")]
json.dump(nb(cells), open(os.path.join(H, "notebooks", "0_ONE_CLICK_overnight.ipynb"), "w"), indent=1)
print("notebooks written")
