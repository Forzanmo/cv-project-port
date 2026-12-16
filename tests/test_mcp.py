from mcp_server import server


def test_one_tool_per_project_plus_two_helpers():
    names = [s["name"] for s in server.tool_specs()]
    assert len(names) == 20
    assert len({n for n in names if n.startswith("cv_")}) == 20
    assert "cv_list_projects" in names and "cv_robustness" in names


def test_tool_call_returns_metrics_and_files():
    r = server.dispatch("cv_coin_counter", {"seed": 1})
    assert r["metrics"] and r["files"]


def test_unknown_tool_raises():
    import pytest
    with pytest.raises(ValueError):
        server.dispatch("cv_nope", {})
