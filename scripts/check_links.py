"""Fail if a Markdown file links to a repository path that does not exist.

Checks relative links and images in every tracked ``*.md`` file (external
``http(s)`` links are not fetched: CI should not depend on other sites).
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


def main():
    # -z: NUL-separated, unquoted, so names with spaces or non-ASCII characters survive
    out = subprocess.check_output(["git", "ls-files", "-z", "*.md"], cwd=ROOT, text=True, encoding="utf-8")
    files = [f for f in out.split("\0") if f]
    bad = []
    for name in files:
        md = ROOT / name
        text = re.sub(r"```.*?```", "", md.read_text(encoding="utf-8"), flags=re.S)
        for target in LINK.findall(text):
            if re.match(r"^[a-z]+:", target) or target.startswith("#"):
                continue
            path = (md.parent / target.split("#")[0]).resolve()
            if not path.exists():
                bad.append(f"{name}: {target}")
    for b in bad:
        print("BROKEN", b)
    print(f"{len(files)} Markdown files checked, {len(bad)} broken relative links")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
