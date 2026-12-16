"""Private staging demo: constrained upload endpoints, no server-path inputs."""
from pathlib import Path
import json
import tempfile
import cv2
import gradio as gr
import numpy as np
from flower_demo import predict
from projects.m2_camera_pipeline.p11_isp_demo import run as run_isp
from cvkit import viz

ARTIFACTS = Path(__file__).resolve().parent / "model"
MAX_PIXELS = 12_000_000

def validate(image):
    if image is None:
        raise gr.Error("Upload an image first.")
    a = np.asarray(image)
    if a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8 or not a.size:
        raise gr.Error("Upload a valid RGB image.")
    if a.shape[0] * a.shape[1] > MAX_PIXELS:
        raise gr.Error("Image exceeds 12 megapixels.")
    return a

def process_isp(image, gamma):
    if not 1.0 <= float(gamma) <= 3.0:
        raise gr.Error("Gamma must be between 1 and 3.")
    if image is None:
        result = run_isp(gamma=float(gamma))
    else:
        rgb = validate(image)
        with tempfile.TemporaryDirectory(prefix="cvkit-isp-") as tmp:
            p = Path(tmp) / "upload.png"
            if not cv2.imwrite(str(p), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise gr.Error("Unable to process upload.")
            result = run_isp(image=str(p), gamma=float(gamma))
    frames = [cv2.cvtColor(viz.bgr(x), cv2.COLOR_BGR2RGB) for x in result.frames]
    return (frames, gr.Slider(0, max(1, len(frames) - 1), step=1, value=0,
                               interactive=len(frames) > 1, label="Pipeline stage"),
            frames[0] if frames else None, result.metrics)

def stage(frames, i):
    return frames[int(min(max(i, 0), len(frames) - 1))] if frames else None

def classify(image):
    if not (ARTIFACTS / "flower_head.npz").is_file():
        raise gr.Error("Flower model artifact not installed. Run the private deployment workflow.")
    return predict(validate(image), ARTIFACTS)

def build():
    manifest_path = ARTIFACTS / "flower_manifest.json"
    info = ({"status": "Model artifact not yet available."} if not manifest_path.is_file() else
            json.loads(manifest_path.read_text()))
    with gr.Blocks(title="Egypt Vision Lab", delete_cache=(600, 3600),
                   analytics_enabled=False) as app:
        gr.Markdown("# Egypt Vision Lab — portfolio demo\n"
                    "Educational demonstrations; do not upload personal or sensitive images. "
                    "The flower classifier supports only 20 classes and is not a general identifier.")
        with gr.Tab("Build-your-own ISP"):
            im = gr.Image(type="numpy", image_mode="RGB", sources=["upload"], label="Optional non-sensitive photo")
            gamma = gr.Slider(1, 3, value=2.2, label="Gamma")
            button = gr.Button("Run ISP", variant="primary")
            frames = gr.State([])
            slider = gr.Slider(0, 1, step=1, interactive=False, label="Pipeline stage")
            out = gr.Image(label="Stage")
            metrics = gr.JSON(label="Measured result")
            button.click(process_isp, [im, gamma], [frames, slider, out, metrics])
            slider.change(stage, [frames, slider], out)
        with gr.Tab("Flower classification"):
            flower = gr.Image(type="numpy", image_mode="RGB", sources=["upload"], label="Flower photograph")
            classify_button = gr.Button("Classify", variant="primary")
            labels = gr.Label(num_top_classes=5)
            gr.JSON(value=info, label="Model provenance and validation")
            classify_button.click(classify, flower, labels, concurrency_limit=1)
    return app

if __name__ == "__main__":
    build().queue(max_size=8, default_concurrency_limit=1).launch(max_file_size="8mb")
