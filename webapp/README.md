# Web app

A small web page where anyone can upload a video and get a REAL / FAKE decision, the forged time segments, and an explanation.

## Run

From the repository root (after the installation steps in the main README):

```bash
pip install -r requirements.txt
python webapp/app.py
```

Open http://127.0.0.1:5000 in a browser. Press Ctrl+C in the terminal to stop it.

Options: `--host 0.0.0.0` (make it reachable from other computers on the network), `--port 8000`, `--ckpt path/to/best.pt`.
