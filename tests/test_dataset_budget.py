"""The dataset budget check counts what it says it counts."""
from scripts import check_dataset_budget as B


def test_data_and_caches_count_and_outside_archives_are_separate(tmp_path):
    data, out, ws = tmp_path / "data", tmp_path / "outputs", tmp_path / "ws"
    (data / "ahcd" / "deep").mkdir(parents=True)
    out.mkdir()
    ws.mkdir()
    (data / "ahcd" / "deep" / "a.csv").write_bytes(b"x" * 600)
    (data / "README.md").write_bytes(b"x" * 999)              # documentation is not a dataset
    (out / "features.npz").write_bytes(b"x" * 300)
    (ws / "archive (1).zip").write_bytes(b"x" * 5000)
    (ws / "notes.md").write_bytes(b"x" * 70)
    inv = B.inventory(data, out, ws, budget=1000)
    assert inv["repository_managed_bytes"] == 900 and inv["remaining_bytes"] == 100 and inv["within_budget"]
    assert inv["outside_repository_bytes"] == 5000 and not inv["all_storage_within_budget"]


def test_the_budget_itself_is_already_too_much(tmp_path):
    (tmp_path / "a.npz").write_bytes(b"x" * 1000)
    assert not B.inventory(tmp_path, budget=1000)["within_budget"]        # strictly less than
    assert B.inventory(tmp_path, budget=1001)["within_budget"]
