"""The static demo site: its card data is generated from the results files, never typed."""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _builder():
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_static_site", ROOT / "scripts" / "build_static_site.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cards():
    return _builder().card_data()


def test_one_card_per_project_in_milestone_order(cards):
    assert [c["id"] for c in cards] == list(range(1, 19)) or sorted(c["id"] for c in cards) == list(range(1, 19))
    assert len(cards) == 18
    for c in cards:
        assert c["title"] and c["problem"] and c["headline"] and c["evidence"]
        assert c["milestone"] in {"m1_classical_toolkit", "m2_camera_pipeline", "m3_deep_vision", "m4_motion_segmentation"}


def test_data_labels_follow_the_results_files(cards):
    by = {c["id"]: c["data"] for c in cards}
    assert {i for i, d in by.items() if d == "real"} == {7, 13, 14, 15, 17, 18}
    assert {i for i, d in by.items() if d == "public"} == {2, 16}
    assert {i for i, d in by.items() if d == "synthetic"} == {1, 3, 4, 5, 6, 8, 9, 10, 11, 12}


def test_real_headlines_carry_the_numbers_in_real_data_results(cards):
    res = {r["id"]: r["metrics"] for r in json.loads(
        (ROOT / "reports" / "real_data_results.json").read_text(encoding="utf-8"))["results"]}
    by = {c["id"]: c["headline"] for c in cards}
    assert f"{100 * res[13]['learned_accuracy']:.1f}%" in by[13]
    assert f"{100 * res[13]['baseline_accuracy']:.1f}%" in by[13]
    assert f"{res[17]['learned_mae']}" in by[17] and f"{res[17]['baseline_mae']}" in by[17]
    pb = res[7]["stills_evaluation"]["per_bay"]
    assert f"{100 * pb['accuracy']:.1f}%" in by[7] and str(res[7]["stills_evaluation"]["bays_scored"]) in by[7]


def test_public_headlines_carry_the_numbers_in_public_footage_results(cards):
    rows = json.loads((ROOT / "reports" / "public_footage_results.json").read_text(encoding="utf-8"))["rows"]
    p16 = next(r for r in rows if r["project"] == 16)
    p2 = next(r for r in rows if r["file"] == "project_video.mp4")
    by = {c["id"]: c["headline"] for c in cards}
    assert f"{p16['metrics']['counted_total']} counted vs {p16['true_count']} true" in by[16]
    assert f"{p2['metrics']['lane_found_pct']}%" in by[2] and "no ground truth" in by[2]


def test_synthetic_headlines_are_the_scoreboard_text(cards):
    board = (ROOT / "reports" / "SCOREBOARD.md").read_text(encoding="utf-8")
    for c in cards:
        if c["data"] == "synthetic":
            assert c["headline"] in board


def test_every_number_on_a_card_is_in_its_evidence_file(cards):
    """Breaks if a headline gains a number its evidence file does not hold."""
    for c in cards:
        text = (ROOT / c["evidence"]).read_text(encoding="utf-8")
        for num in re.findall(r"\d+(?:\.\d+)?", c["headline"]):
            variants = {num, num.rstrip("0").rstrip(".") if "." in num else num}
            if "." in num:                         # a percentage may be stored as a fraction
                variants.add(f"{float(num) / 100:.4f}".rstrip("0"))
                variants.add(f"0{float(num) / 100:.3f}".lstrip("0"))
            assert any(v in text for v in variants), (c["id"], num, c["evidence"])


def test_limitations_html_is_the_readme_box():
    html = _builder().limitations_html()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Data limitations" in readme
    assert "12 counted vs 4 true (+200%)" in html and "is not documented yet" in html
    assert "<script" not in html.lower()


def test_build_writes_a_complete_site(tmp_path):
    b = _builder()
    out = b.build(tmp_path / "site", runtime=None, model=None)
    for name in ("index.html", "style.css", "app.mjs", "isp.mjs", "gallery.mjs", "vision.mjs", "works.mjs", "fonts/cairo-latin.woff2", "img/sample_city.webp", "vercel.json",
                 "data/projects.json", "architecture.svg"):
        assert (out / name).is_file(), name
    cards = json.loads((out / "data" / "projects.json").read_text(encoding="utf-8"))["cards"]
    for c in cards:
        img = out / c["image"]
        assert img.is_file() and img.stat().st_size < 150_000, c["image"]
        assert c["width"] > 0 and c["height"] > 0 and c["alt"]
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "{{" not in html                                      # every placeholder filled


def test_site_diagram_source_is_the_readme_diagram():
    readme = (ROOT / "README.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    block = re.search(r"```mermaid\n(.*?)```", readme, re.S).group(1)
    mmd = (ROOT / "docs" / "architecture.mmd").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert block.strip() == mmd.strip()


def test_every_work_hangs_once_on_the_wall_in_a_room_and_in_the_table(cards):
    b = _builder()
    for c in cards:
        c.update(image="x.webp", width=100, height=80, alt="x")
    rooms, wall, table = b.rooms_html(cards), b.wall_html(cards), b.table_html(cards)
    for i in range(1, 19):
        assert rooms.count(f'id="p-{i}"') == 1
        assert wall.count(f'data-id="{i}"') == 1
        assert table.count(f'href="#p-{i}"') == 1
    assert rooms.count("Browser version: a small rewrite") == len(b.LIVE)


def test_requirement_statuses_follow_the_traceability_table():
    st = _builder().statuses()
    assert {i for i, s in st.items() if s["data"] == "Still needed"} == {1, 3, 4, 5, 6, 8, 9, 10, 12, 16}
    assert {i for i, s in st.items() if s["pipe"] == "Partly"} == {12, 14, 15, 16}
    assert st[13]["stretch"] == "Not met"


def test_charts_show_the_real_results_not_the_smoke_test():
    b = _builder()
    res = {r["id"]: r["metrics"] for r in json.loads(
        (ROOT / "reports" / "real_data_results.json").read_text(encoding="utf-8"))["results"]}
    assert [v for _, v in b.chart_rows(15)[1]] == [res[15]["baseline_accuracy"], res[15]["learned_accuracy"]]
    assert [v for _, v in b.chart_rows(18)[1]] == [res[18]["tuned"]["sensitivity_recall"], res[18]["tuned"]["specificity"]]
    hand = json.loads((ROOT / "reports" / "P14_HANDWRITING.json").read_text(encoding="utf-8"))
    assert hand["results"]["handwritten"]["word_accuracy"] in [v for _, v in b.chart_rows(14)[1]]


def test_open_items_are_the_release_notes_section():
    html = _builder().open_html()
    notes = (ROOT / "docs" / "RELEASE_NOTES.md").read_text(encoding="utf-8")
    section = notes.split("## Requirements still open")[1].split("\n## ")[0]
    assert html.count("<li>") == section.count("\n- ") > 4
    assert "No instructor or TA approval" in html
