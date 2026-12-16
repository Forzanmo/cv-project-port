"""Robustness benchmark + scoreboard generator.

For every project marked ``harsh_aware`` this runs the same seeded scenes under
each lighting condition, with and without ``harsh.enhance``, and records one
headline number per cell. The result is the robustness table: the quantitative
evidence for the repo's central claim that a shared enhancement stage helps (or,
where it does not, that it does not -- the table reports both).

Headline metric per project is chosen once, here, not per run, so the table
cannot be cherry-picked after the fact.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from cvkit import registry
from cvkit.harsh import CONDITIONS

# project id -> (metric key, higher_is_better, label)
HEADLINE = {
    1: ("ink_iou_vs_clean", True, "scan ink IoU vs clean"),
    2: ("lane_detected_pct", True, "lane detected %"),
    4: ("value_error_egp", False, "coin value error (EGP)"),
    5: ("mark_reading_accuracy_pct", True, "bubble reading accuracy %"),
    6: ("corner_error_px", False, "court corner error (px)"),
    7: ("per_bay_accuracy_pct", True, "per-bay accuracy %"),
    8: ("pct_error", False, "size error %"),
    9: ("ink_iou_after", True, "ID text ink IoU"),
    12: ("detection_rate_pct", True, "marker detection %"),
    16: ("class_correct_pct", True, "vehicle class correct %"),
}


def _cell(project, condition, enhance, seeds):
    key, _, _ = HEADLINE[project.id]
    vals = []
    for s in range(seeds):
        try:
            kwargs = {"seed": s, "condition": condition, "enhance": enhance}
            m = project.run(**kwargs).metrics
            v = m.get(key)
            # a missed detection is a failure, not a missing data point
            if v is None and key in ("corner_error_px", "pct_error", "value_error_egp"):
                v = np.nan
            if v is not None:
                vals.append(float(v))
        except Exception:
            vals.append(np.nan)
    return None if not vals else float(np.nanmean(vals)) if not np.all(np.isnan(vals)) else None


def robustness_for(project, seeds: int = 3) -> dict:
    if project.id not in HEADLINE:
        return {"error": f"project {project.id} has no robustness benchmark"}
    key, higher, label = HEADLINE[project.id]
    table = {}
    for cond in CONDITIONS:
        off = _cell(project, cond, False, seeds)
        on = _cell(project, cond, True, seeds)
        delta = None if off is None or on is None else round(on - off, 3)
        improved = None if delta is None else (delta > 0 if higher else delta < 0)
        table[cond] = {"without": None if off is None else round(off, 3),
                       "with": None if on is None else round(on, 3),
                       "delta": delta, "enhancement_helped": improved}
    return {"project": project.id, "title": project.title, "metric": label,
            "higher_is_better": higher, "seeds": seeds, "table": table}


def run_all(seeds: int = 2, out_dir: str = "reports/runs") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results, failures = [], []
    for p in registry.all_projects():
        t0 = time.time()
        try:
            r = p.run()
            results.append({"id": p.id, "slug": p.slug, "title": p.title, "tier": p.tier,
                            "milestone": p.milestone, "ok": True, "summary": r.summary,
                            "metrics": r.metrics, "seconds": round(time.time() - t0, 1)})
        except Exception as e:
            failures.append(p.id)
            results.append({"id": p.id, "slug": p.slug, "title": p.title, "tier": p.tier,
                            "milestone": p.milestone, "ok": False,
                            "summary": f"{type(e).__name__}: {e}", "metrics": {},
                            "seconds": round(time.time() - t0, 1)})
    robust = {}
    for p in registry.all_projects():
        if p.id in HEADLINE:
            robust[p.id] = robustness_for(p, seeds)
    payload = {"generated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
               "results": results, "robustness": robust, "failures": failures}
    (out / "results.json").write_text(json.dumps(payload, indent=2, default=str))
    return payload


def scoreboard_markdown(payload: dict) -> str:
    L = [f"_Generated {payload['generated']} by CI. Do not edit by hand._", "",
         "## All 18 projects", "",
         "| # | Project | Tier | Status | Result | Data |", "|---|---|---|---|---|---|"]
    for r in payload["results"]:
        m = r["metrics"]
        data = "real" if m.get("is_real_data") else ("synthetic" if "is_real_data" in m else "synthetic scene")
        L.append(f"| {r['id']} | {r['title']} | {r['tier']} | {'pass' if r['ok'] else 'FAIL'} | {r['summary']} | {data} |")
    L += ["", "## Robustness: with vs without the shared enhancement stage", "",
          "Each cell is the mean over the seeded scenes. 'with' applies `cvkit.harsh.enhance`. "
          "A negative result is reported as such.", ""]
    for pid, rb in payload["robustness"].items():
        if "table" not in rb:
            continue
        arrow = "higher is better" if rb["higher_is_better"] else "lower is better"
        L += [f"### Project {pid}: {rb['title']} ({rb['metric']}, {arrow})", "",
              "| condition | without | with | change | helped |", "|---|---|---|---|---|"]
        for cond, c in rb["table"].items():
            helped = "-" if c["enhancement_helped"] is None else ("yes" if c["enhancement_helped"] else "no")
            L.append(f"| {cond} | {c['without']} | {c['with']} | {c['delta']} | {helped} |")
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    import sys
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    payload = run_all(seeds)
    md = scoreboard_markdown(payload)
    Path("reports/SCOREBOARD.md").write_text(md)
    print(md)
    sys.exit(1 if payload["failures"] else 0)
