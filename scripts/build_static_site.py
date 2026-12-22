"""Assemble the browser-only demo site from space-static/ and the committed results.

    python scripts/build_static_site.py            # writes outputs/static-publish/

Nothing on the page is typed by hand that a results file holds: each project card's
headline is formatted from ``reports/real_data_results.json``,
``reports/public_footage_results.json`` or ``reports/SCOREBOARD.md`` (synthetic rows,
verbatim), and the limitations box is converted from the README's own box. Card
images are the committed ``assets/pNN_*.png`` figures, scaled down to WebP.

The ONNX model (``space/export_flower_onnx.py``) and the ONNX Runtime Web files
(``npm install onnxruntime-web``) are copied in when present; the page explains
itself without them, but the flower demo needs both.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SRC = ROOT / "space-static"
OUT = ROOT / "outputs" / "static-publish"
MODEL = ROOT / "outputs" / "static-publish" / "model"
RUNTIME = ROOT / "outputs" / "static-runtime" / "node_modules" / "onnxruntime-web" / "dist"
RUNTIME_FILES = ("ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm")
SITE_FILES = ("index.html", "README.md", "style.css", "app.mjs", "isp.mjs", "predict.mjs", "gallery.mjs",
              "vercel.json", "architecture.svg")
REPO = "https://github.com/Forzanmo/cv-project-port"
THUMB_WIDTH = 560

MILESTONES = {
    "m1_classical_toolkit": "Classical toolkit",
    "m2_camera_pipeline": "Camera and image pipeline",
    "m3_deep_vision": "Deep vision",
    "m4_motion_segmentation": "Motion and segmentation",
}


def _load(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _pct(x):
    return f"{100 * x:.1f}%"


def _real_headline(pid, m):
    """One line per real-data project, formatted from its metrics."""
    if pid == 7:
        s = m["stills_evaluation"]
        return f"Per-bay accuracy {_pct(s['per_bay']['accuracy'])} on {s['bays_scored']} annotated bays in real aerial stills"
    if pid == 13:
        return (f"{_pct(m['learned_accuracy'])} with frozen MobileNetV3 features vs {_pct(m['baseline_accuracy'])} "
                f"for the kNN baseline (PlantVillage)")
    if pid == 14:
        return (f"Character accuracy {_pct(m['character_accuracy'])}; word accuracy {_pct(m['word_accuracy'])} on words "
                f"composed from separate AHCD letters. This pipeline cannot read joined handwriting; "
                f"a separate word reader gets {_pct(_load('reports/P14_WORD_READER.json')['test']['word_accuracy'])} of unseen handwritten words right")
    if pid == 15:
        return (f"{_pct(m['learned_accuracy'])} vs {_pct(m['baseline_accuracy'])} for the kNN baseline: "
                f"close to chance on real/fake faces")
    if pid == 17:
        return f"Count MAE {m['learned_mae']} vs {m['baseline_mae']} for the baseline (ShanghaiTech Part B)"
    if pid == 18:
        t = m["tuned"]
        return (f"Sensitivity {_pct(t['sensitivity_recall'])}, balanced accuracy {_pct(t['balanced_accuracy'])} "
                f"vs 50% for always answering normal (RetinaMNIST). A teaching prototype, not for diagnosis")
    raise KeyError(pid)


def _scoreboard_rows():
    rows = {}
    for line in (ROOT / "reports" / "SCOREBOARD.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 6 and cells[0].isdigit():
            rows[int(cells[0])] = cells[4]
    return rows


def card_data():
    from cvkit import registry
    real = {r["id"]: r["metrics"] for r in _load("reports/real_data_results.json")["results"]}
    public = _load("reports/public_footage_results.json")["rows"]
    board = _scoreboard_rows()
    cards = []
    for p in registry.all_projects():
        if p.id in real:
            data, evidence, headline = "real", "reports/real_data_results.json", _real_headline(p.id, real[p.id])
        elif p.id == 2:
            r = next(r for r in public if r["file"] == "project_video.mp4")["metrics"]
            data, evidence = "public", "reports/public_footage_results.json"
            headline = (f"Both lane lines found in {r['lane_found_pct']}% of {r['frames']} frames of a public "
                        f"dashcam clip; no ground truth")
        elif p.id == 16:
            r = next(r for r in public if r["project"] == 16)
            data, evidence = "public", "reports/public_footage_results.json"
            headline = (f"{r['metrics']['counted_total']} counted vs {r['true_count']} true on a public car-park "
                        f"clip: each car is split into several blobs")
        else:
            data, evidence, headline = "synthetic", "reports/SCOREBOARD.md", board[p.id]
        cards.append({"id": p.id, "title": p.title, "problem": p.problem, "milestone": p.milestone,
                      "tier": p.tier, "data": data, "headline": headline, "evidence": evidence,
                      "source": f"projects/{p.milestone}"})
    return sorted(cards, key=lambda c: (list(MILESTONES).index(c["milestone"]), c["id"]))


def _md_inline(text):
    text = html.escape(text, quote=False)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"`(.+?)`", r"<code>\1</code>", text)

    def link(m):
        label, url = m.group(1), m.group(2)
        if url.startswith("#"):
            url = f"{REPO}#{url[1:]}"
        elif not url.startswith("http"):
            url = f"{REPO}/blob/main/{url}"
        return f'<a href="{html.escape(url)}">{label}</a>'
    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, text)


def limitations_html():
    """The README's "Data limitations" box as an HTML list."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    m = re.search(r"\n> \*\*Data limitations\.\*\*\n((?:>.*\n)+)", readme)
    items, cur = [], None
    for line in m.group(1).splitlines():
        body = line[1:].strip()
        if body.startswith("- "):
            cur = [body[2:]]
            items.append(cur)
        elif cur is not None and body:
            cur.append(body)
    return "<ul>\n" + "\n".join(f"<li>{_md_inline(' '.join(i))}</li>" for i in items) + "\n</ul>"


def _thumb(pid, out_dir):
    src = next((ROOT / "assets").glob(f"p{pid:02d}_*.png"))
    img = cv2.imread(str(src))
    h, w = img.shape[:2]
    if w > THUMB_WIDTH:
        img = cv2.resize(img, (THUMB_WIDTH, round(h * THUMB_WIDTH / w)), interpolation=cv2.INTER_AREA)
    rel = f"img/{src.stem}.webp"
    cv2.imwrite(str(out_dir / rel), img, [cv2.IMWRITE_WEBP_QUALITY, 78])
    return rel, img.shape[1], img.shape[0], src.name


LABEL_TEXT = {"real": "Real data", "public": "Public footage", "synthetic": "Synthetic scene"}


def gallery_html(cards):
    parts = []
    for key, name in MILESTONES.items():
        group = [c for c in cards if c["milestone"] == key]
        ids = ", ".join(str(c["id"]) for c in group)
        parts.append(f'<section class="milestone" aria-labelledby="ms-{key}">'
                     f'<h3 id="ms-{key}">{html.escape(name)} <span class="ms-ids">projects {ids}</span></h3>'
                     f'<ul class="cards" role="list">')
        for c in group:
            e = lambda s: html.escape(str(s))   # noqa: E731
            parts.append(
                f'<li class="card" id="p-{c["id"]}" data-kind="{c["data"]}">'
                f'<img src="{e(c["image"])}" width="{c["width"]}" height="{c["height"]}" loading="lazy" '
                f'decoding="async" alt="{e(c["alt"])}">'
                f'<div class="card-body"><p class="card-meta"><span class="pid">{c["id"]:02d}</span>'
                f'<span class="badge badge-{c["data"]}">{LABEL_TEXT[c["data"]]}</span></p>'
                f'<h4>{e(c["title"])}</h4><p class="problem">{e(c["problem"])}</p>'
                f'<p class="headline">{e(c["headline"])}</p>'
                f'<p class="card-links"><a href="{REPO}/tree/main/{e(c["source"])}">Code</a>'
                f'<a href="{REPO}/blob/main/{e(c["evidence"])}">Evidence</a></p></div></li>')
        parts.append("</ul></section>")
    return "\n".join(parts)


HERO_IDS = (1, 7, 13, 17)          # one figure per milestone


def hero_html(cards):
    by = {c["id"]: c for c in cards}
    return "\n".join(
        f'<li><a href="#p-{i}"><img src="{by[i]["image"]}" width="{by[i]["width"]}" height="{by[i]["height"]}" '
        f'alt="{html.escape(by[i]["alt"])}"><span>{i:02d} {html.escape(by[i]["title"])}</span></a></li>'
        for i in HERO_IDS)


def mcp_example_html():
    ex = _load("reports/mcp_example.json")
    res = ex["response"]["result"]
    keep = {k: res["metrics"][k] for k in ("coins_found", "total_egp", "true_total_egp", "value_error_egp")}
    shown = {"project": res["project"], "summary": res["summary"], "metrics": keep}
    return html.escape(f'tools/call {ex["request"]["name"]} {json.dumps(ex["request"]["arguments"])}\n'
                       + json.dumps(shown, indent=2)), ex["tools_listed"]


def build(out=OUT, runtime=RUNTIME, model=MODEL):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "img").mkdir(exist_ok=True)
    (out / "data").mkdir(exist_ok=True)
    for name in SITE_FILES:
        if name != "index.html":
            shutil.copy2(SRC / name, out / name)
    cards = card_data()
    for c in cards:
        c["image"], c["width"], c["height"], asset = _thumb(c["id"], out)
        c["alt"] = f"Output of project {c['id']}, {c['title']}: the figure committed as assets/{asset}"
    (out / "data" / "projects.json").write_text(json.dumps({"cards": cards}, indent=1), encoding="utf-8")
    example, n_tools = mcp_example_html()
    page = (SRC / "index.html").read_text(encoding="utf-8")
    page = (page.replace("{{GALLERY}}", gallery_html(cards))
                .replace("{{HERO}}", hero_html(cards))
                .replace("{{LIMITATIONS}}", limitations_html())
                .replace("{{MCP_EXAMPLE}}", example)
                .replace("{{MCP_TOOLS}}", str(n_tools)))
    (out / "index.html").write_text(page, encoding="utf-8")
    if model and Path(model).resolve() != (out / "model").resolve() and Path(model).is_dir():
        shutil.copytree(model, out / "model", dirs_exist_ok=True)
    if runtime and Path(runtime).is_dir():
        (out / "runtime").mkdir(exist_ok=True)
        for f in RUNTIME_FILES:
            shutil.copy2(Path(runtime) / f, out / "runtime" / f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = build(Path(a.out))
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"site written to {out} ({size / 1e6:.2f} MB)")
    for f in ("model/flower.onnx", "runtime/ort.wasm.min.js"):
        if not (out / f).is_file():
            print(f"warning: {f} missing; the flower demo will not run")


if __name__ == "__main__":
    main()
