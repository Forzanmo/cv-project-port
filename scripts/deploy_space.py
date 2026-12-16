"""Deploy the focused staging demo to a PRIVATE Hugging Face Space.

Generate model artifacts first:
    python space/flower_demo.py --out outputs/flower-demo
Set HF_TOKEN in the environment (never commit/paste it into chat):
    python scripts/deploy_space.py <username>/egypt-vision-lab-staging

Refuses a public destination; never copies data, history or personal uploads.
"""
import argparse
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo_id")
    parser.add_argument("--model-dir", default="outputs/flower-demo")
    args = parser.parse_args()
    token = os.environ.get("HF_TOKEN")
    if not token:
        parser.error("Set HF_TOKEN through the environment or GitHub Actions secret.")
    if args.repo_id.count("/") != 1:
        parser.error("Expected <username>/<space-name>.")
    root = Path(__file__).resolve().parent.parent
    model_dir = Path(args.model_dir)
    for name in ("flower_head.npz", "flower_manifest.json"):
        if not (model_dir / name).is_file():
            parser.error(f"Missing trained artifact: {name}")
    api = HfApi(token=token)
    api.create_repo(args.repo_id, repo_type="space", space_sdk="gradio",
                    private=True, exist_ok=True)
    if not api.repo_info(args.repo_id, repo_type="space").private:
        raise RuntimeError("Refusing to upload to a public Space. Use a private staging Space.")
    with tempfile.TemporaryDirectory(prefix="cvkit-space-") as directory:
        stage = Path(directory)
        shutil.copytree(root / "cvkit", stage / "cvkit", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(root / "projects", stage / "projects",
                        ignore=shutil.ignore_patterns("__pycache__", "README.md"))
        for source, dest in (("hosted_app.py", "app.py"), ("flower_demo.py", "flower_demo.py"),
                             ("README.md", "README.md"), ("requirements.txt", "requirements.txt")):
            shutil.copy(root / "space" / source, stage / dest)
        artifacts = stage / "model"
        artifacts.mkdir()
        for name in ("flower_head.npz", "flower_manifest.json"):
            shutil.copy(model_dir / name, artifacts / name)
        api.upload_folder(folder_path=str(stage), repo_id=args.repo_id, repo_type="space")
    print(f"https://huggingface.co/spaces/{args.repo_id}")

if __name__ == "__main__":
    main()
