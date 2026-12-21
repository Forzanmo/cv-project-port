"""The repository checks must see every tracked file, whatever its name.

``git ls-files`` without ``-z`` quotes names with non-ASCII characters and the
old code split its output on whitespace, so a file named ``my notes.md`` or
``ملاحظات.md`` was never scanned or link-checked (R5, R6).
"""
from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NAMES = ["plain.md", "with space.md", "ملاحظات.md"]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    for n in NAMES:
        (tmp_path / n).write_text("nothing here\n", encoding="utf-8")

    def ls_files(cmd, cwd=None, text=None, encoding=None):
        assert "-z" in cmd, "git ls-files must be called with -z"
        return "\0".join(NAMES) + "\0"

    monkeypatch.setattr(subprocess, "check_output", ls_files)
    return tmp_path


@pytest.mark.parametrize("script, label", [("scan_secrets", "tracked files scanned"),
                                           ("check_links", "Markdown files checked")])
def test_every_tracked_name_is_checked(fake_repo, monkeypatch, capsys, script, label):
    mod = _load(script)
    monkeypatch.setattr(mod, "ROOT", fake_repo)
    with pytest.raises(SystemExit) as done:
        mod.main()
    assert done.value.code == 0
    assert f"{len(NAMES)} {label}" in capsys.readouterr().out


def test_scan_secrets_finds_a_token_in_a_file_with_a_space(fake_repo, monkeypatch, capsys):
    mod = _load("scan_secrets")
    monkeypatch.setattr(mod, "ROOT", fake_repo)
    (fake_repo / "with space.md").write_text("hf_" + "a" * 34 + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as done:
        mod.main()
    assert done.value.code == 1
    assert "with space.md: Hugging Face token" in capsys.readouterr().out
