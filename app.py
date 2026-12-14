
import base64
from io import BytesIO

import gradio as gr
import spaces
from PIL import Image

from webapp.engine import Detector

# Load the trained model at startup
detector = Detector()

MAX_SECONDS = 30


@spaces.GPU(duration=120)
def analyze_video(video_path, explain):
    if not video_path:
        return {"error": "Please upload a video."}, None

    result = detector.predict(
        video_path,
        explain=explain,
        max_seconds=MAX_SECONDS
    )

    encoded = result.pop("explanation_png", None)
    explanation = None

    if encoded:
        explanation = Image.open(
            BytesIO(base64.b64decode(encoded))
        ).convert("RGB")

    return result, explanation


with gr.Blocks(title="AV Deepfake Detector") as demo:

    gr.Markdown(
        "# AV-DeepFake-Net Lite\n"
        "Upload a video to detect audiovisual deepfakes."
    )

    video = gr.File(
        label="Upload Video",
        file_types=[
            ".mp4", ".avi", ".mov",
            ".mkv", ".webm", ".m4v"
        ],
        type="filepath"
    )

    explain = gr.Checkbox(
        label="Generate Explainability (Grad-CAM)",
        value=True
    )

    button = gr.Button("Analyze Video", variant="primary")

    output = gr.JSON(label="Detection Results")
    explanation_output = gr.Image(
        label="Explainability Visualization",
        type="pil"
    )

    button.click(
        fn=analyze_video,
        inputs=[video, explain],
        outputs=[output, explanation_output]
    )

demo.queue().launch()
