"""AV-DeepFake-Net Lite web app.   python webapp/app.py   ->  http://127.0.0.1:5000"""
import argparse, os, tempfile, uuid
from flask import Flask, jsonify, render_template, request
from engine import Detector

ALLOWED = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
MAX_MB, MAX_SECONDS = 200, 120

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024
detector = None


@app.route("/")
def index():
    return render_template("index.html", max_mb=MAX_MB, max_s=MAX_SECONDS, thr=detector.thr, device=str(detector.dev))


@app.route("/predict", methods=["POST"])
def predict():
    f = request.files.get("video")
    if f is None or f.filename == "":
        return jsonify(error="Please choose a video file."), 400
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in ALLOWED:
        return jsonify(error="Unsupported file type. Use: " + ", ".join(sorted(ALLOWED))), 400
    path = os.path.join(tempfile.gettempdir(), f"avdf_{uuid.uuid4().hex}{ext}")
    try:
        f.save(path)
        res = detector.predict(path, explain=request.form.get("explain", "1") == "1", max_seconds=MAX_SECONDS)
        return jsonify(res)
    except ValueError as e:
        return jsonify(error=str(e)), 422
    except Exception as e:
        return jsonify(error=f"Prediction failed: {e}"), 500
    finally:
        if os.path.exists(path):
            os.remove(path)          # uploaded videos are never kept


@app.errorhandler(413)
def too_big(_):
    return jsonify(error=f"File too large (limit {MAX_MB} MB)."), 413


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--ckpt", default=None)
    a = ap.parse_args()
    detector = Detector(a.ckpt)
    print(f"Model loaded on {detector.dev}. Open http://{a.host}:{a.port}")
    app.run(host=a.host, port=a.port, threaded=True)
