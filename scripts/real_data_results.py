"""Run every project that has real data under ``data/`` and write the results.

CI has no datasets, so its scoreboard is synthetic. Run this locally after adding
datasets (see docs/DATASET_REGISTER.md); it writes

* ``reports/REAL_DATA_RESULTS.md``   the human-readable results, and
* ``reports/real_data_results.json`` the same metrics plus the provenance a reader
  needs to trust them: commit, Python, backbone, seed, and a SHA-256 of every
  dataset file that was read.

Use the frozen backbone the README numbers come from:

    CVKIT_BACKBONE=torch CVKIT_BACKBONE_STRICT=1 python scripts/real_data_results.py

A project whose dataset is missing keeps its last result
--------------------------------------------------------
Not every machine can fetch every dataset. Project 15's set is on Kaggle, which
needs an account, and project 7's car parks are imported by hand, so a GitHub
runner sees neither. Rewriting the results from such a run used to *delete*
those projects: run 50133138382 dropped 569 lines and took projects 7 and 15
with them, replacing a GPU run that had both with a CPU run that had neither.
That is a silent loss of evidence, and it looks like the projects were never
run at all.

A project whose dataset is not found now keeps the entry already committed,
carried forward with the provenance of the run that produced it -- its commit,
its runner, its device and its dataset hash -- so it is never mistaken for part
of this run. Only a project that actually ran this time is reported as current.

Rerunning only some projects
----------------------------
``--only 7,15`` runs just those projects and carries every other committed entry
forward untouched, even when this machine has its data. A local run can then
refresh the projects whose data only it has without replacing results that a
GitHub runner reproduced from public sources.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cvkit import registry  # noqa: E402


def _git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def dataset_fingerprints(data_dir=ROOT / "data", max_files=200000):
    """SHA-256 per top-level dataset entry (a file, or a folder hashed file by file)."""
    out = {}
    if not data_dir.exists():
        return out
    # Paths are hashed and sorted as POSIX strings, so the same data gives the
    # same hash on Windows (backslashes, case-insensitive path ordering) and Linux.
    def rel(p):
        return p.relative_to(data_dir).as_posix()

    for entry in sorted(data_dir.iterdir(), key=rel):
        files = [entry] if entry.is_file() else sorted((p for p in entry.rglob("*") if p.is_file()),
                                                       key=rel)[:max_files]
        h = hashlib.sha256()
        for f in files:
            h.update(rel(f).encode())
            with open(f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
        out[entry.name] = {"sha256": h.hexdigest(), "files": len(files)}
    return out


def compute_environment():
    """What the numbers were computed on.

    A frozen backbone gives the same features on CPU and GPU only if TF32 is
    off (it is, by default -- see cvkit.learn), so the device and that setting
    both belong in the provenance: without them a reader cannot tell whether a
    small disagreement with CI is a bug or arithmetic.
    """
    info = {"torch": None, "device": "cpu", "gpu": None, "tf32": None}
    try:
        import torch

        from cvkit import learn

        info["torch"] = torch.__version__
        info["device"] = str(learn.torch_device())
        # Read after the projects have run, so this is the flag the features
        # were actually extracted under, not torch's default.
        info["tf32"] = bool(getattr(torch.backends.cudnn, "allow_tf32", False))
        info["CVKIT_TF32"] = os.environ.get("CVKIT_TF32", "(unset: off)")
        info["CVKIT_DEVICE"] = os.environ.get("CVKIT_DEVICE", "(unset: auto)")
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda"] = torch.version.cuda
    except Exception as exc:                           # noqa: BLE001 - torch is optional
        info["torch"] = f"unavailable: {exc!r}"
    return info


CARRIED_HEADING = " [CARRIED FORWARD: not from this run]"
CARRIED_NOTE = ("_Carried forward: the run that wrote this file did not measure this project (its dataset was not "
                "available, or the run was limited with `--only`; the lists at the top say which), so its last "
                "committed result is kept, with the provenance of the run that produced it._")


def previous_results(path=ROOT / "reports/real_data_results.json"):
    """``{project id: entry}`` from the committed file, for carry-forward.

    An entry that was itself carried forward keeps its original provenance
    rather than gaining a second layer, so carrying one forward repeatedly is
    idempotent instead of nesting markers on every run.
    """
    if not Path(path).exists():
        return {}
    # A file that exists but does not parse (merge conflict, truncated write) is
    # an error, not "no results": reading it as empty would make this run drop
    # every project it did not measure.
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as e:
        raise ValueError(f"{path} exists but is not valid JSON; fix or remove it before rerunning: {e}") from e
    prov = doc.get("provenance", {})
    out = {}
    for entry in doc.get("results", []):
        entry = dict(entry)
        if "carried_forward" not in entry:
            entry["carried_forward"] = {
                "from_commit": prov.get("commit"),
                "generated_utc": prov.get("generated_utc"),
                "runner": prov.get("runner"),
                "compute": prov.get("compute"),
                "dataset_sha256": (prov.get("datasets") or {}),
            }
        out[entry["id"]] = entry
    return out


def carry_forward(missing_ids, previous):
    """The committed entries for projects this run could not measure, in id order.

    Separated from :func:`main` so it can be tested without a dataset or a
    model: given which projects went missing and what was committed last time,
    it decides exactly what survives into the new file.
    """
    return [previous[pid] for pid in sorted(missing_ids) if pid in previous]


def parse_only(text):
    """``"7,15"`` -> ``{7, 15}``. Anything that is not a comma-separated id list raises ValueError."""
    parts = [s.strip() for s in str(text).split(",")]
    if not all(s.isdigit() for s in parts):
        raise ValueError(f"--only takes project ids separated by commas, e.g. 7,15; got {text!r}")
    return {int(s) for s in parts}


REAL_WORD_KEYS = ("word_accuracy", "word_accuracy_lexicon", "lexicon", "lexicon_size", "n_words",
                  "in_word_char_accuracy", "character_error_rate", "word_error_rate", "segmentation_exact_pct",
                  "word_list")


def add_real_words(p, r):
    """Project 14: score real Arabic words too, beside the random-string headline.

    The headline stays the random-string score (no language model can help it).
    A second run reads real words from a frequency list, with and without a
    closed-vocabulary lexicon, and its numbers go under ``real_words``. Without
    the word list, or with one that has no usable word, the headline is kept and
    ``real_words`` says why it is missing.
    """
    try:
        m = p.run(word_source="real", lexicon=True).metrics
    except (FileNotFoundError, ValueError) as exc:
        r.metrics["real_words"] = f"not measured: {exc}"
        return
    r.metrics["real_words"] = {k: m[k] for k in REAL_WORD_KEYS if k in m}
    r.summary += (f" Real words: {m['word_accuracy']:.1%} without lexicon, {m['word_accuracy_lexicon']:.1%} "
                  f"with a {m['lexicon_size']}-word closed-vocabulary lexicon ({m['n_words']} words).")


def measure(projects, only=None):
    """Run the dataset projects; return ``(rows, missing, skipped)``.

    ``rows`` are ``(project, result)`` measured on real data, ``missing`` the
    projects that ran but found no dataset, and ``skipped`` the ones left out by
    ``only``, which are not run at all.
    """
    rows, missing, skipped = [], [], []
    for p in projects:
        if not p.needs_dataset:
            continue
        if only is not None and p.id not in only:
            skipped.append(p)
            continue
        r = p.run()
        if r.metrics.get("is_real_data"):
            if p.id == 14:
                add_real_words(p, r)
            rows.append((p, r))
        else:
            missing.append(p)
    return rows, missing, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", type=parse_only, default=None,
                    help="rerun just these project ids (e.g. 7,15) and carry every other entry forward")
    args = ap.parse_args(argv)
    # Read before anything is written: the file on disk is the only record of a
    # project whose dataset this machine cannot see.
    previous = previous_results()
    rows, missing, skipped = measure(registry.all_projects(), args.only)

    provenance = {
        "generated_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "commit": _git("rev-parse", "HEAD"),
        "working_tree_clean": _git("status", "--porcelain") == "",
        "python": platform.python_version(), "platform": platform.platform(),
        "CVKIT_BACKBONE": os.environ.get("CVKIT_BACKBONE", "(unset: classical)"),
        "CVKIT_BACKBONE_STRICT": os.environ.get("CVKIT_BACKBONE_STRICT", "0"),
        "seed": 0, "compute": compute_environment(), "datasets": dataset_fingerprints(),
        "runner": (f"GitHub Actions run {os.environ.get('GITHUB_RUN_ID')}"
                   if os.environ.get("GITHUB_ACTIONS") == "true" else "local"),
        "not_found": [f"{p.id} {p.title}" for p in missing],
        "only": sorted(args.only) if args.only is not None else None,
        "not_rerun_by_choice": [f"{p.id} {p.title}" for p in skipped],
    }
    # Keep what this run could not measure, rather than deleting it.
    carried = carry_forward([p.id for p in missing + skipped], previous)
    provenance["carried_forward"] = [f"{e['id']} {e['title']} (from {e['carried_forward']['runner']}, "
                                     f"commit {str(e['carried_forward']['from_commit'])[:7]})" for e in carried]
    provenance["current_this_run"] = [f"{p.id} {p.title}" for p, _ in rows]
    L = ["# Results on real datasets", "",
         "Generated by `scripts/real_data_results.py`. Provenance (commit, backbone, dataset hashes) "
         "is in `reports/real_data_results.json`.", "",
         f"- Ran on: {provenance['runner']}",
         f"- Commit: `{provenance['commit']}` (clean tree: {provenance['working_tree_clean']})",
         f"- Python {provenance['python']}, backbone setting `{provenance['CVKIT_BACKBONE']}`",
         f"- Generated {provenance['generated_utc']}",
         "- Dataset not found, so not rerun: " + (", ".join(provenance["not_found"]) or "none"),
         "- Not rerun by choice (`--only`): " + (", ".join(provenance["not_rerun_by_choice"]) or "none"),
         "- Measured by this run: " + (", ".join(provenance["current_this_run"]) or "none"),
         "- Carried forward from an earlier run: " + (", ".join(provenance["carried_forward"]) or "none"), ""]
    # Current results first, then the carried ones, each section saying which it is.
    sections = [(p.id, p.title, r.metrics, r.summary, None) for p, r in rows]
    sections += [(e["id"], e["title"], e["metrics"], e["summary"], e["carried_forward"]) for e in carried]
    for pid, title, metrics, summary, origin in sorted(sections, key=lambda s: (s[4] is not None, s[0])):
        L += [f"## {pid}. {title}" + (CARRIED_HEADING if origin else ""), ""]
        if origin:
            L += [CARRIED_NOTE, "",
                  f"- Measured on: {origin['runner']}, commit `{origin['from_commit']}`, "
                  f"{origin['generated_utc']}",
                  f"- Device: {(origin.get('compute') or {}).get('device')} "
                  f"({(origin.get('compute') or {}).get('gpu') or 'no GPU'}), "
                  f"torch {(origin.get('compute') or {}).get('torch')}"]
        L += [f"- Data: {metrics['data_source']}", f"- {summary}", "",
              "```json", json.dumps({k: v for k, v in metrics.items() if k not in ("confusion_matrix",)},
                                    indent=1, default=str), "```", ""]
    (ROOT / "reports/REAL_DATA_RESULTS.md").write_text("\n".join(L))
    (ROOT / "reports/real_data_results.json").write_text(json.dumps(
        {"provenance": provenance,
         "results": sorted(
             [{"id": p.id, "title": p.title, "summary": r.summary, "metrics": r.metrics} for p, r in rows]
             + carried, key=lambda e: e["id"])}, indent=1, default=str))
    print("\n".join(L[:60]))


if __name__ == "__main__":
    main()
