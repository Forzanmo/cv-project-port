"""Run every project that has real data under ``data/`` and write the results.

CI has no datasets, so its scoreboard is synthetic. Run this locally after adding
datasets; it writes ``reports/REAL_DATA_RESULTS.md`` with only the real-data runs.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cvkit import registry

rows = []
for p in registry.all_projects():
    if not p.needs_dataset:
        continue
    r = p.run()
    if r.metrics.get("is_real_data"):
        rows.append((p, r))

L = ["# Results on real datasets", "",
     "Generated locally by `scripts/real_data_results.py` (CI has no datasets). Projects not listed have no real data yet.", ""]
for p, r in rows:
    L += [f"## {p.id}. {p.title}", "", f"- Data: {r.metrics['data_source']}", f"- {r.summary}", "",
          "```json", __import__("json").dumps({k: v for k, v in r.metrics.items() if k not in ("confusion_matrix",)}, indent=1, default=str), "```", ""]
open("reports/REAL_DATA_RESULTS.md", "w").write("\n".join(L))
print("\n".join(L[:60]))
