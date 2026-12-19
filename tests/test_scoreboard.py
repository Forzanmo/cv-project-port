"""The CI scoreboard must show the committed real-data results next to the
synthetic smoke runs, so there is one place to read every project's status."""
import json

from reports.benchmark import scoreboard_markdown

PAYLOAD = {"generated": "now", "robustness": {}, "failures": [],
           "results": [{"id": 7, "title": "Parking", "tier": 2, "ok": True,
                        "summary": "Synthetic clip: 99%.", "metrics": {}}]}


def _real(tmp_path):
    p = tmp_path / "real.json"
    p.write_text(json.dumps({
        "provenance": {"generated_utc": "2026-12-17 19:36 UTC", "commit": "ed0a8d8e9d82"},
        "results": [{"id": 7, "title": "Parking", "summary": "Real stills: 80.5%.", "metrics": {}}]}))
    return p


def test_scoreboard_includes_real_data_section(tmp_path):
    md = scoreboard_markdown(PAYLOAD, real_results=_real(tmp_path))
    assert "## Real-data results" in md
    assert "Real stills: 80.5%." in md
    assert "ed0a8d8" in md
    assert md.index("## Real-data results") < md.index("## All 18 projects")


def test_scoreboard_without_real_file_says_so(tmp_path):
    md = scoreboard_markdown(PAYLOAD, real_results=tmp_path / "missing.json")
    assert "No committed real-data results" in md


def test_carried_forward_row_shows_its_own_commit(tmp_path):
    p = tmp_path / "real.json"
    p.write_text(json.dumps({
        "provenance": {"generated_utc": "2026-12-17", "commit": "aaaaaaa1"},
        "results": [{"id": 16, "title": "Vehicles", "summary": "old.", "metrics": {},
                     "carried_forward": {"from_commit": "bbbbbbb2", "generated_utc": "2026-12-10"}}]}))
    md = scoreboard_markdown(PAYLOAD, real_results=p)
    row = next(line for line in md.splitlines() if line.startswith("| 16 "))
    assert "bbbbbbb" in row and "carried forward" in row
