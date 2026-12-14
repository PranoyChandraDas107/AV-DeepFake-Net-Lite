
---
title: AV Deepfake Detector
emoji: 🎥
colorFrom: blue
colorTo: purple
sdk: gradio
python_version: "3.12"
app_file: app.py
---

# AV-DeepFake-Net Lite

## Installation

### Requirements

- Python 3.10 or newer
- Git
- An NVIDIA GPU with CUDA (needed for training and evaluation; the web app also runs on CPU)
- FFmpeg

### Steps

**1. Download the repository**

```bash
git clone https://github.com/PranoyChandraDas107/AV-DeepFake-Net-Lite.git
cd AV-DeepFake-Net-Lite
```

Alternatively, click **Code → Download ZIP** on GitHub, extract it, and open the extracted folder in VS Code (File → Open Folder).

**2. Create and activate a virtual environment**

Windows (PowerShell):

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

If PowerShell blocks the script, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Linux / macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

**3. Install PyTorch with CUDA support**

Choose the command for your CUDA version at https://pytorch.org/get-started/locally/, for example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

**4. Install the remaining packages**

```bash
pip install -r requirements.txt
```

**5. Install FFmpeg**

Windows:

```powershell
winget install Gyan.FFmpeg
```

Ubuntu / Debian:

```bash
sudo apt install ffmpeg
```

macOS:

```bash
brew install ffmpeg
```

Close and reopen the terminal, then check the installation:

```bash
ffmpeg -version
```

**6. Set your HuggingFace access token**

The token is needed only to download the LAV-DF dataset for training or evaluation. Create one at https://huggingface.co/settings/tokens.

Windows (PowerShell):

```powershell
$env:HF_TOKEN = "your_token"
```

Linux / macOS:

```bash
export HF_TOKEN=your_token
```

**7. Check the installation**

The trained weights are included in `checkpoints/best.pt`. This command loads the model and prints its parameter count:

```bash
python -c "import sys, torch; sys.path.insert(0, 'src'); from config import ModelCfg, DataCfg; from model import AVDeepFakeNetLite; m = AVDeepFakeNetLite(ModelCfg(), DataCfg()); m.load_state_dict(torch.load('checkpoints/best.pt', map_location='cpu')); print('OK, parameters:', sum(p.numel() for p in m.parameters()))"
```

Expected output: `OK, parameters: 1005069`

### Run the web app

Upload a video and get a REAL / FAKE decision, the forged time segments and an explanation.

```bash
python webapp/app.py
