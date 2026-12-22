"""Assemble the browser-only demo site from space-static/ and the committed results.

    python scripts/build_static_site.py            # writes outputs/static-publish/

Nothing on the page is typed by hand that a results file holds: each project card's
headline is formatted from ``reports/real_data_results.json``,
``reports/public_footage_results.json`` or ``reports/SCOREBOARD.md`` (synthetic rows,
verbatim), the requirement columns come from ``docs/SUBMISSION_TRACEABILITY.csv``, the
open items from ``docs/RELEASE_NOTES.md`` and the limitations from the README's own box.
Pictures are the committed ``assets/pNN_*.png`` figures, scaled down to WebP. Projects 13,
14, 15 and 18 get a chart of their real results instead, because their committed figures show
a synthetic smoke test whose near-perfect scores would contradict the label beside them.

The ONNX model (``space/export_flower_onnx.py``) and the ONNX Runtime Web files
(``npm install onnxruntime-web``) are copied in when present; the page explains
itself without them, but the flower demo needs both.
"""
from __future__ import annotations

import argparse
import csv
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
              "vision.mjs", "works.mjs", "vercel.json", "architecture.svg", "icon.svg")
REPO = "https://github.com/Forzanmo/cv-project-port"
THUMB_WIDTH = 900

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


def _panels(img, gap=16, white=24):
    """Close the empty black space of a three-panel figure: same panels, trimmed and set to one height."""
    w = (img.shape[1] - 2 * gap) // 3
    parts = []
    for i in range(3):
        p = img[:, i * (w + gap): i * (w + gap) + w]
        ys, xs = (abs(p.astype(int) - img[-1, -1].astype(int)).max(axis=2) > 12).nonzero()
        parts.append(p[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1])
    h = max(p.shape[0] for p in parts)
    parts = [cv2.resize(p, (round(p.shape[1] * h / p.shape[0]), h), interpolation=cv2.INTER_AREA) for p in parts]
    return cv2.hconcat([cv2.copyMakeBorder(p, 0, 0, 0, white if i < 2 else 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                        for i, p in enumerate(parts)])


def _thumb(pid, out_dir):
    src = next((ROOT / "assets").glob(f"p{pid:02d}_*.png"))
    img = cv2.imread(str(src))
    if pid in (6, 9):
        img = _panels(img)
    h, w = img.shape[:2]
    if w > THUMB_WIDTH:
        img = cv2.resize(img, (THUMB_WIDTH, round(h * THUMB_WIDTH / w)), interpolation=cv2.INTER_AREA)
    rel = f"img/{src.stem}.webp"
    cv2.imwrite(str(out_dir / rel), img, [cv2.IMWRITE_WEBP_QUALITY, 78])
    return rel, img.shape[1], img.shape[0], src.name


LABEL_TEXT = {"real": "Real data", "public": "Public footage", "synthetic": "Generated scenes"}
LIVE = {1: "Flatten a page", 4: "Count coins", 5: "Grade a sheet", 7: "Park some cars", 11: "Develop an image"}
_e = lambda s: html.escape(str(s))   # noqa: E731


def _finding(c):
    """The headline as a sentence for display; the card data keeps the results file's exact text."""
    return _e(c["headline"].replace(" -> ", " to ").rstrip(".")) + "."


def statuses():
    """Pipeline, data and stretch-goal status per project, from the traceability table."""
    out = {}
    with open(ROOT / "docs" / "SUBMISSION_TRACEABILITY.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            m = re.fullmatch(r"P(\d\d)-(pipe|data|stretch)", row["req_id"])
            if m:
                out.setdefault(int(m[1]), {})[m[2]] = row["status"]
    for s in out.values():
        s["data"] = "Met" if s["data"].startswith(("Met", "Real")) else "Still needed"
    return out


def chart_rows(pid):
    """(label, share from 0 to 1, text) bars for the projects whose committed figure is only a smoke test."""
    m = {r["id"]: r["metrics"] for r in _load("reports/real_data_results.json")["results"]}[pid]
    if pid == 13:
        pairs = [("Classical baseline", m["baseline_accuracy"]), ("This project", m["learned_accuracy"])]
        return "Leaf photos named correctly, 38 classes", pairs
    if pid == 14:
        hand = _load("reports/P14_HANDWRITING.json")["results"]["handwritten"]["word_accuracy"]
        reader = _load("reports/P14_WORD_READER.json")["test"]["word_accuracy"]
        return "Read correctly", [("Single letters", m["character_accuracy"]), ("Words built from letters", m["word_accuracy"]),
                                  ("Real handwritten words", hand), ("Separate word reader", reader)]
    if pid == 15:
        return "Faces judged correctly, two classes", [("Classical baseline", m["baseline_accuracy"]),
                                                       ("This project", m["learned_accuracy"])]
    if pid == 18:
        t = m["tuned"]
        return "Retina photos", [("Photos with disease, flagged", t["sensitivity_recall"]), ("Healthy photos, cleared", t["specificity"])]
    raise KeyError(pid)


CHARTS = (13, 14, 15, 18)


def chart_html(pid):
    title, rows = chart_rows(pid)
    mark = '<i class="chance"></i>' if pid == 15 else ""
    bars = "".join(f'<li><span class="bar-name">{_e(n)}</span><span class="bar-value">{_pct(v)}</span>'
                   f'<span class="bar-track" aria-hidden="true"><b style="width:{100 * v:.1f}%"></b>{mark}</span></li>'
                   for n, v in rows)
    note = '<p class="chart-note">The line marks 50%, a coin toss.</p>' if pid == 15 else ""
    return f'<div class="chart"><p class="chart-title">{_e(title)}</p><ul role="list">{bars}</ul>{note}</div>'


def _picture(c, lazy=True):
    if c["id"] in CHARTS:
        return chart_html(c["id"])
    extra = ' loading="lazy" decoding="async"' if lazy else ""
    return f'<img src="{_e(c["image"])}" width="{c["width"]}" height="{c["height"]}"{extra} alt="{_e(c["alt"])}">'


def _provenance(c):
    if c["id"] in CHARTS:
        return "The chart shows these results."
    if c["data"] == "synthetic":
        return "The picture is one of the generated scenes."
    return "The picture is a generated example, not the measured data."


def _label(c):
    """The wall label beside a work."""
    return (f'<div class="label"><h3><span class="num">{c["id"]}</span> {_e(c["title"])}</h3>'
            f'<p>{_e(c["problem"])}</p><p class="finding">{_finding(c)}</p>'
            f'<p class="source"><span class="kind kind-{c["data"]}">{LABEL_TEXT[c["data"]]}</span> {_provenance(c)}</p>'
            f'<p class="links"><a href="{REPO}/tree/main/{_e(c["source"])}">Code<span class="visually-hidden"> of project {c["id"]}</span></a>'
            f'<a href="{REPO}/blob/main/{_e(c["evidence"])}">Results file<span class="visually-hidden"> of project {c["id"]}</span></a></p></div>')


BROWSER_NOTE = ('<p class="browser-note">Browser version: a small rewrite of the idea in JavaScript. The result on the label '
                'was measured with the full Python project.</p>')

BENCHES = {
    1: """<div class="tool" data-tool="scanner"><div class="tool-pair">
  <div class="mount"><div class="stage" id="scan-stage"><canvas id="scan-in" role="img" aria-label="Photo of a page lying at an angle"></canvas></div></div>
  <div class="mount"><canvas id="scan-out" role="img" aria-label="The flattened page"></canvas></div></div>
  <div class="tool-bar"><button type="button" class="btn btn-go" id="scan-new">New page</button>
  <label class="btn btn-plain file">Use my photo<input type="file" id="scan-file" class="visually-hidden" accept="image/jpeg,image/png,image/webp"></label>
  <button type="button" class="btn btn-plain" id="scan-find">Find the corners</button>
  <label class="check"><input type="checkbox" id="scan-bw" checked> Black and white</label></div>
  <p class="tool-status" id="scan-status" role="status">Drag the four corners, or use the arrow keys on a corner.</p></div>""",
    4: """<div class="tool" data-tool="coins"><div class="mount"><canvas id="coins" role="img" aria-label="Coins and a blue bank card on a table"></canvas></div>
  <div class="tool-bar"><button type="button" class="btn btn-go" data-coin="100">Add 1.00</button>
  <button type="button" class="btn btn-go" data-coin="50">Add 0.50</button><button type="button" class="btn btn-go" data-coin="25">Add 0.25</button>
  <button type="button" class="btn btn-plain" id="coins-undo">Remove one</button><button type="button" class="btn btn-plain" id="coins-shuffle">Shuffle</button></div>
  <p class="tool-status" id="coins-status" role="status"></p>
  <p class="tool-hint">Drag any coin. The blue card is a bank card, 85.6 mm wide: it gives the scale. Pile coins on top of each other and the counter gets it wrong.</p></div>""",
    5: """<div class="tool" data-tool="sheet"><div class="mount"><div class="stage" id="sheet-stage"><canvas id="sheet" role="img" aria-label="Answer sheet with seven questions"></canvas></div></div>
  <div class="tool-bar"><label class="slider" for="tilt">Tilt the photo <output id="tilt-out" for="tilt">0°</output><input type="range" id="tilt" min="-12" max="12" step="1" value="0"></label>
  <button type="button" class="btn btn-plain" id="sheet-clear">Clear the sheet</button></div>
  <p class="tool-status" id="sheet-status" role="status"></p>
  <p class="tool-hint">Click the bubbles to answer. The four black squares let the grader undo the tilt.</p></div>""",
    7: """<div class="tool" data-tool="parking"><div class="mount"><div class="stage" id="park-stage"><canvas id="park" role="img" aria-label="Car park with eight bays seen from above"></canvas></div></div>
  <div class="tool-bar"><label class="slider" for="light">Light <output id="light-out" for="light">100%</output><input type="range" id="light" min="5" max="100" step="5" value="100"></label></div>
  <p class="tool-status" id="park-status" role="status"></p>
  <p class="tool-hint">Click a bay to park or remove a car. Then turn the light down until the detector goes blind.</p></div>""",
    11: """<div class="tool" data-tool="isp"><div class="mount"><canvas id="corrected" role="img" aria-label="The finished picture, after white balance and gamma"></canvas></div>
  <div class="tool-bar sliders"><label class="slider" for="red">Red <output id="red-out" for="red">1.00</output><input type="range" id="red" min="0.5" max="2" step="0.05" value="1"></label>
  <label class="slider" for="blue">Blue <output id="blue-out" for="blue">1.00</output><input type="range" id="blue" min="0.5" max="2" step="0.05" value="1"></label>
  <label class="slider" for="gamma">Gamma <output id="gamma-out" for="gamma">1.0</output><input type="range" id="gamma" min="0.5" max="3" step="0.1" value="1"></label></div>
  <ol class="stages" role="list"><li><div class="mount"><canvas id="original" role="img" aria-label="The original picture"></canvas></div>Original</li>
  <li><div class="mount"><canvas id="bayer" role="img" aria-label="Simulated sensor mosaic"></canvas></div>What a sensor records</li>
  <li><div class="mount"><canvas id="demosaic" role="img" aria-label="Colour rebuilt from the mosaic"></canvas></div>Colour rebuilt</li></ol>
  <div class="tool-bar"><label class="btn btn-go file">Use my photo<input id="upload" type="file" accept="image/jpeg,image/png,image/webp" class="visually-hidden"></label>
  <button id="sample" type="button" class="btn btn-plain">Back to the sample</button></div>
  <p class="tool-status" id="status" role="status">JPEG, PNG or WebP, up to 20 MB.</p>
  <p class="tool-hint">A simulation from an ordinary picture, not a RAW sensor capture. The sample is part of project 3's generated scene.</p></div>""",
}

FLOWERS = """<article class="bench" id="lab-11"><div class="tool" data-tool="flowers"><div class="mount flower-mount"><canvas id="flower" role="img" aria-label="Your flower photo" hidden></canvas>
  <p id="flower-empty">Your flower photo hangs here</p></div>
  <div class="tool-bar"><label class="btn btn-go file">Choose a flower photo<input id="flower-file" type="file" accept="image/jpeg,image/png,image/webp" class="visually-hidden"></label></div>
  <p id="prediction-status" role="status" class="tool-status">The model, about 9 MB, loads when you choose a photo. Nothing is uploaded.</p>
  <ol id="predictions" class="predictions"></ol></div>
  <div class="label"><h3>Lab 11: Flower classifier</h3><p>Names a flower from one photo. A frozen MobileNetV2 with a head trained for this task, running on your own device.</p>
  <p class="finding" id="metrics">{accuracy} of the {n} official validation photos named correctly.</p>
  <p class="source"><span class="kind kind-real">Real data</span> Oxford Flowers-102, first 20 classes.</p>
  <details class="names"><summary>The 20 flowers it knows</summary><p>{names}</p></details>
  <p class="browser-note">Any other photo still gets an answer from this list, and it will be wrong.</p></div></article>"""


def flowers_html(model):
    path = Path(model) / "flower_manifest.json" if model else None
    if not path or not path.is_file():
        return ""
    m = json.loads(path.read_text(encoding="utf-8"))
    return FLOWERS.format(accuracy=_pct(m["validation_accuracy"]), n=m["n_validation"], names=_e(", ".join(m["labels"])))


# How the still works hang: rows of project ids per room.
HANG = {1: [[2, 3], [6]], 2: [[8, 10, 12], [9]], 3: [[13, 15], [14, 18]], 4: [[16, 17]]}


def rooms_html(cards, model=None):
    by = {c["id"]: c for c in cards}
    parts = []
    for n, (key, name) in enumerate(MILESTONES.items(), 1):
        ids = [c["id"] for c in cards if c["milestone"] == key]
        assert sorted(ids) == sorted([i for i in ids if i in LIVE] + sum(HANG[n], [])), f"room {n} does not hang every work"
        live = "".join(f'<article class="bench" id="p-{i}">{BENCHES[i]}<div class="label-col">{_label(by[i])}{BROWSER_NOTE}</div></article>'
                       for i in ids if i in LIVE)
        if n == 3:
            live = flowers_html(model)
        still = ""
        for row in HANG[n]:
            still += f'<div class="hang hang-{len(row)}">' + "".join(
                f'<article class="work" id="p-{i}" style="--ar:{1.3 if i in CHARTS else round(by[i]["width"] / by[i]["height"], 3)}">'
                f'<div class="mount">{_picture(by[i])}</div>{_label(by[i])}</article>' for i in row) + "</div>"
        parts.append(f'  <section class="room room-{n}" id="room-{n}" aria-labelledby="room-{n}-title"><div class="wrap">'
                     f'<h2 id="room-{n}-title">Room {n}: {_e(name)}</h2>{live}{still}</div></section>')
    return "\n".join(parts)


def wall_html(cards):
    out = []
    for c in sorted(cards, key=lambda c: c["id"]):
        i, live = c["id"], c["id"] in LIVE
        ar = 1.5 if i == 4 else 1.3 if i in CHARTS else c["width"] / c["height"]
        pic = ('<canvas id="wall-coins" role="img" aria-label="Coins on a table. Drag one and the count changes."></canvas>' if i == 4
               else _picture(c, lazy=False).replace("<img ", '<img fetchpriority="low" '))
        extra = '<p class="wall-live" id="wall-coins-status" role="status"></p>' if i == 4 else ""
        out.append(f'<li class="hung" data-id="{i}" data-title="{_e(c["title"])}"{" data-live" if live else ""} style="--ar:{ar:.3f}">'
                   f'<div class="frame-space"><div class="mount">{pic}</div></div>'
                   f'<div class="caption"><a href="#p-{i}"><span class="num">{i}</span> {_e(c["title"])}</a>{extra}</div></li>')
    return "\n".join(out)


def plan_html(cards, lab=False):
    out = []
    for n, (key, name) in enumerate(MILESTONES.items(), 1):
        works = "".join(f'<li><a href="#p-{c["id"]}"{" class=is-live" if c["id"] in LIVE else ""}>{c["id"]}'
                        f'<span class="visually-hidden"> {_e(c["title"])}{", you can operate it here" if c["id"] in LIVE else ""}</span></a></li>'
                        for c in sorted(cards, key=lambda c: c["id"]) if c["milestone"] == key)
        if n == 3 and lab:
            works += '<li><a href="#lab-11" class="is-live wide">Lab 11<span class="visually-hidden"> Flower classifier, you can operate it here</span></a></li>'
        out.append(f'<div class="plan-room room-{n}"><h3><a href="#room-{n}">Room {n}: {_e(name)}</a></h3><ul role="list">{works}</ul></div>')
    return "\n".join(out)


def _status(text):
    kind = {"Met": "met", "Partly": "partly"}.get(text, "not")
    icon = {"met": '<path d="M4 12l5 5L20 6"/>', "partly": '<path d="M4 12h16"/>', "not": '<circle cx="12" cy="12" r="7"/>'}[kind]
    return f'<span class="status status-{kind}"><svg aria-hidden="true" viewBox="0 0 24 24">{icon}</svg>{_e(text)}</span>'


def table_html(cards):
    st = statuses()
    parts = []
    for n, (key, name) in enumerate(MILESTONES.items(), 1):
        rows = "".join(
            f'<tr class="row" data-kind="{c["data"]}"><th scope="row"><a href="#p-{c["id"]}"><span class="num">{c["id"]}</span> {_e(c["title"])}</a></th>'
            f'<td data-name="Result">{_finding(c)}</td><td data-name="Measured on"><span class="kind kind-{c["data"]}">{LABEL_TEXT[c["data"]]}</span></td>'
            f'<td data-name="Main steps">{_status(st[c["id"]]["pipe"])}</td><td data-name="Required data">{_status(st[c["id"]]["data"])}</td>'
            f'<td data-name="Stretch goal">{_status(st[c["id"]]["stretch"])}</td></tr>' for c in cards if c["milestone"] == key)
        parts.append(f'<tbody class="group"><tr class="group-row"><th colspan="6" scope="rowgroup">Room {n}: {_e(name)}</th></tr>{rows}</tbody>')
    return "\n".join(parts)


def open_html():
    """The release notes' "Requirements still open" section as HTML."""
    notes = (ROOT / "docs" / "RELEASE_NOTES.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    body = re.search(r"\n## Requirements still open\n(.*?)\n## ", notes, re.S).group(1)
    out, tail = [], []
    for block in re.split(r"\n(?=\*\*)", body.strip()):
        head, *rest = block.splitlines()
        items = [ln[2:] for ln in rest if ln.startswith("- ")]
        tail += [ln for ln in rest if ln and not ln.startswith("- ")]
        out.append(f'<section><h3>{_md_inline(head.strip("*"))}</h3><ul>' + "".join(f"<li>{_md_inline(i)}</li>" for i in items) + "</ul></section>")
    return "\n".join(out) + "".join(f'<p class="open-note">{_md_inline(t)}</p>' for t in tail)


def isp_sample(out_dir):
    """A label-free crop of project 3's generated panorama for the image-pipeline demo."""
    img = cv2.imread(str(next((ROOT / "assets").glob("p03_*.png"))))
    cv2.imwrite(str(out_dir / "img" / "sample_city.webp"), img[6:420, 330:950], [cv2.IMWRITE_WEBP_QUALITY, 88])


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
    shutil.copytree(SRC / "fonts", out / "fonts", dirs_exist_ok=True)
    isp_sample(out)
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
    page = (page.replace("{{WALL}}", wall_html(cards))
                .replace("{{PLAN}}", plan_html(cards, lab=bool(flowers_html(model))))
                .replace("{{ROOMS}}", rooms_html(cards, model))
                .replace("{{TABLE}}", table_html(cards))
                .replace("{{OPEN}}", open_html())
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
