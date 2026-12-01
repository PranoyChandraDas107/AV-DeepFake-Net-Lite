# AV-DeepFake-Net Lite

## Installation

### Requirements

- Python 3.10 or newer
- An NVIDIA GPU with CUDA
- FFmpeg

### Steps

1. Open a terminal in the repository folder:

```bash
cd AV-DeepFake-Net-Lite
```

2. Create and activate a virtual environment (optional):

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

3. Install PyTorch with CUDA support. Choose the command for your CUDA version at https://pytorch.org/get-started/locally/, for example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

4. Install the remaining packages:

```bash
pip install -r requirements.txt
```

5. Install FFmpeg:

```bash
sudo apt install ffmpeg         # Ubuntu / Debian
# Windows: download FFmpeg from https://ffmpeg.org and add it to PATH
```

6. Set your HuggingFace access token (needed to download the LAV-DF dataset):

```bash
export HF_TOKEN=your_token      # Windows: set HF_TOKEN=your_token
```

The trained weights are already included in `checkpoints/best.pt`.

### Installation on Kaggle

1. Import `notebooks/0_ONE_CLICK_overnight.ipynb` into a new Kaggle notebook.
2. In the notebook settings, choose Accelerator = GPU T4 x2 and Internet = On.
3. Under Add-ons → Secrets, add your HuggingFace token as `HF_TOKEN` and enable it.
4. Click Save Version → Save & Run All (Commit).
