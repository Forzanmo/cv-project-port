"""Upload only the prepared static assets to the explicitly approved private Space."""
import os
from pathlib import Path
from huggingface_hub import HfApi

SPACE_ID = "FORZAnmo/egypt-vision-lab-staging"
root = Path("outputs/static-publish")
api = HfApi(token=os.environ["HF_TOKEN"])
info = api.repo_info(repo_id=SPACE_ID, repo_type="space")
if not info.private:
    raise RuntimeError("Refusing to publish to a non-private Space")
required = ["README.md", "index.html", "style.css", "app.mjs", "isp.mjs", "predict.mjs", "gallery.mjs", "vision.mjs", "works.mjs", "icon.svg",
            "data/projects.json", "architecture.svg",
            "model/flower.onnx", "model/flower_manifest.json", "runtime/ort.wasm.min.js",
            "runtime/ort-wasm-simd-threaded.wasm", "runtime/ort-wasm-simd-threaded.mjs"]
for name in required:
    if not (root / name).is_file():
        raise RuntimeError(f"Missing static asset: {name}")
api.upload_folder(repo_id=SPACE_ID, repo_type="space", folder_path=root,
                  commit_message="Deploy browser-local portfolio inference demo")
print("Uploaded static assets to private Space; verify app in browser.")
