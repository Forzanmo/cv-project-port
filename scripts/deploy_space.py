"""Publish the Gradio app to a free Hugging Face Space.

    export HF_TOKEN=hf_...            # a write token from huggingface.co/settings/tokens
    python scripts/deploy_space.py <your-hf-username>/egypt-vision-lab

Uploads app.py, cvkit/, projects/ and the Space's README + requirements. It never
uploads data/, tests, or anything git-ignored. Needs `pip install huggingface_hub`.
"""
import os
import sys
import tempfile
import shutil
from pathlib import Path

from huggingface_hub import HfApi

repo_id = sys.argv[1] if len(sys.argv) > 1 else None
if not repo_id or "/" not in repo_id:
    sys.exit("usage: python scripts/deploy_space.py <username>/<space-name>")
token = os.environ.get("HF_TOKEN")
if not token:
    sys.exit("set HF_TOKEN to a write token first")

root = Path(__file__).resolve().parent.parent
stage = Path(tempfile.mkdtemp())
for name in ("app.py", "cvkit", "projects"):
    src = root / name
    shutil.copytree(src, stage / name, ignore=shutil.ignore_patterns("__pycache__", "README.md")) if src.is_dir() \
        else shutil.copy(src, stage / name)
shutil.copy(root / "space" / "README.md", stage / "README.md")
shutil.copy(root / "space" / "requirements.txt", stage / "requirements.txt")

api = HfApi(token=token)
api.create_repo(repo_id, repo_type="space", space_sdk="gradio", exist_ok=True)
api.upload_folder(folder_path=str(stage), repo_id=repo_id, repo_type="space")
print(f"https://huggingface.co/spaces/{repo_id}")
