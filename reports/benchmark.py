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
    """Mean headline metric over seeds, plus how many seeds produced no measurement.

    A run that finds nothing (no page, no court, no reference card) is a *failure*,
    reported as such -- it is not silently dropped from the mean, which would make
    a method that fails often look better than one that always answers.
    """
    key, _, _ = HEADLINE[project.id]
    vals, failed = [], 0
    for s in range(seeds):
        try:
            m = project.run(seed=s, condition=condition, enhance=enhance).metrics
            v = m.get(key)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                failed += 1
            else:
                vals.append(float(v))
        except Exception:
            failed += 1
    return {"mean": round(float(np.mean(vals)), 3) if vals else None, "failed": failed, "n": seeds}


def robustness_for(project, seeds: int = 3) -> dict:
    if project.id not in HEADLINE:
        return {"error": f"project {project.id} has no robustness benchmark"}
    key, higher, label = HEADLINE[project.id]
    table = {}
    for cond in CONDITIONS:
        off = _cell(project, cond, False, seeds)
        on = _cell(project, cond, True, seeds)
        delta = None if off["mean"] is None or on["mean"] is None else round(on["mean"] - off["mean"], 3)
        # fewer failures counts as an improvement even when the means are not comparable
        if delta is None:
            improved = True if on["failed"] < off["failed"] else False if on["failed"] > off["failed"] else None
        else:
            improved = (delta > 0) if higher else (delta < 0)
            if on["failed"] != off["failed"]:
                improved = on["failed"] < off["failed"]
        table[cond] = {"without": off, "with": on, "delta": delta, "enhancement_helped": improved}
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


REAL_RESULTS = Path(__file__).resolve().parent / "real_data_results.json"


def real_data_section(path=REAL_RESULTS) -> list:
    """The committed real-data run, read from its own file, so the scoreboard
    shows real and synthetic results in one place without rerunning either."""
    path = Path(path)
    L = ["## Real-data results (latest committed run)", ""]
    if not path.exists():
        return L + ["No committed real-data results found.", ""]
    data = json.loads(path.read_text())
    prov = data.get("provenance", {})
    L += [f"From `reports/real_data_results.json`: commit `{str(prov.get('commit', '?'))[:7]}`, "
          f"generated {prov.get('generated_utc', '?')}. Full detail in "
          "[`REAL_DATA_RESULTS.md`](REAL_DATA_RESULTS.md). This CI run did not rerun these; each "
          "headline is as that run wrote it.", "",
          "| # | Project | Real-data result |", "|---|---|---|"]
    for r in data.get("results", []):
        cf = r.get("carried_forward")
        note = (f" _(carried forward from commit `{str(cf.get('from_commit', '?'))[:7]}`, "
                f"{cf.get('generated_utc', '?')})_" if cf else "")
        L.append(f"| {r['id']} | {r['title']} | {r['summary']}{note} |")
    return L + [""]


def scoreboard_markdown(payload: dict, real_results=REAL_RESULTS) -> str:
    L = [f"_Generated {payload['generated']} by CI. Do not edit by hand._", ""]
    L += real_data_section(real_results)
    L += ["## All 18 projects (this CI run; synthetic unless marked real)", "",
         "| # | Project | Tier | Status | Result | Data |", "|---|---|---|---|---|---|"]
    for r in payload["results"]:
        m = r["metrics"]
        data = "real" if m.get("is_real_data") else ("synthetic" if "is_real_data" in m else "synthetic scene")
        L.append(f"| {r['id']} | {r['title']} | {r['tier']} | {'pass' if r['ok'] else 'FAIL'} | {r['summary']} | {data} |")
    L += ["", "## Robustness: with vs without the shared enhancement stage", "",
          "Each cell is the mean over the seeded scenes. 'with' applies `cvkit.harsh.enhance`. "
          "A seed that finds nothing counts as a failure and is shown, never dropped. "
          "A negative result is reported as such.", ""]
    for pid, rb in payload["robustness"].items():
        if "table" not in rb:
            continue
        arrow = "higher is better" if rb["higher_is_better"] else "lower is better"
        L += [f"### Project {pid}: {rb['title']} ({rb['metric']}, {arrow})", "",
              "| condition | without | with | change | helped |", "|---|---|---|---|---|"]
        for cond, c in rb["table"].items():
            helped = "-" if c["enhancement_helped"] is None else ("yes" if c["enhancement_helped"] else "no")
            fmt = lambda x: ("no result" if x["mean"] is None else str(x["mean"])) + \
                (f" ({x['failed']}/{x['n']} failed)" if x["failed"] else "")
            delta = "-" if c["delta"] is None else c["delta"]
            L.append(f"| {cond} | {fmt(c['without'])} | {fmt(c['with'])} | {delta} | {helped} |")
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
