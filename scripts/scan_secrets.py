"""Fail if a tracked file looks like it holds a credential.

A small pattern scan (no network, no extra dependency) for the mistakes the course
guide warns about: API keys, tokens, private keys and a committed kaggle.json.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATTERNS = {
    "Hugging Face token": r"\bhf_[A-Za-z0-9]{30,}\b",
    "GitHub token": r"\bgh[pousr]_[A-Za-z0-9]{30,}\b",
    "OpenAI-style key": r"\bsk-[A-Za-z0-9]{32,}\b",
    "AWS access key": r"\bAKIA[0-9A-Z]{16}\b",
    "Google API key": r"\bAIza[0-9A-Za-z_\-]{35}\b",
    "private key block": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "Kaggle key": r"\"key\"\s*:\s*\"[0-9a-f]{32}\"",
}
SKIP = {".png", ".jpg", ".jpeg", ".gif", ".npz", ".onnx", ".pdf", ".ico", ".woff", ".woff2"}


def main():
    # -z: NUL-separated, unquoted, so names with spaces or non-ASCII characters survive
    out = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT, text=True, encoding="utf-8")
    files = [f for f in out.split("\0") if f]
    hits = []
    for name in files:
        p = ROOT / name
        if p.suffix.lower() in SKIP or not p.is_file() or name == "scripts/scan_secrets.py":
            continue
        if p.name in {"kaggle.json", ".env"}:
            hits.append(f"{name}: credential file is tracked")
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for label, rx in PATTERNS.items():
            if re.search(rx, text):
                hits.append(f"{name}: {label}")
    for h in hits:
        print("POSSIBLE SECRET", h)
    print(f"{len(files)} tracked files scanned, {len(hits)} findings")
    sys.exit(1 if hits else 0)


if __name__ == "__main__":
    main()
