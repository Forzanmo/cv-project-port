"""Check that every headline number in the READMEs still matches its source file.

Reads ``reports/RESULTS_MANIFEST.json``. For each claim, the README text must be present
in the README it names and the source text in the results file it names. A number that
was edited by hand, or a results file that was regenerated with a different value,
fails this check. Exit code 1 lists every mismatch.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def check(manifest=ROOT / "reports/RESULTS_MANIFEST.json"):
    data = json.loads(Path(manifest).read_text(encoding="utf-8"))
    problems = []
    for cl in data["claims"]:
        for field, path in (("readme_text", cl["readme"]), ("source_text", cl["source"])):
            f = ROOT / path
            if not f.exists():
                problems.append(f"{cl['id']}: {path} is missing")
            elif cl[field] not in f.read_text(encoding="utf-8"):
                problems.append(f"{cl['id']}: {field} {cl[field]!r} not found in {path}")
    return data["claims"], problems


if __name__ == "__main__":
    claims, problems = check()
    for p in problems:
        print("MISMATCH", p)
    # "verified_local" is reproduced and provenanced but on a machine rather than a
    # runner, because the data is account-gated or imported by hand. That is a
    # different thing from a number nobody has reproduced, so it is reported apart
    # from the stale ones rather than lumped in with them.
    local = [c["id"] for c in claims if c["status"] == "verified_local"]
    stale = [c["id"] for c in claims if c["status"] not in ("verified", "verified_local")]
    print(f"{len(claims)} claims checked, {len(problems)} mismatches; "
          f"not fully current: {', '.join(stale) or 'none'}; "
          f"reproduced locally, not repeatable in CI: {', '.join(local) or 'none'}")
    sys.exit(1 if problems else 0)
