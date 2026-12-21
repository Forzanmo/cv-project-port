"""The MCP example in the README is a real call over stdio, recorded in reports/mcp_example.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "reports" / "mcp_example.json"


def test_recorded_example_is_a_real_stdio_call_with_a_tool_per_project():
    ex = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    assert ex["transport"] == "stdio"
    assert ex["tools_listed"] == 20 and "cv_coin_counter" in ex["tool_names"]
    assert ex["request"] == {"name": "cv_coin_counter", "arguments": {}}
    assert ex["response"]["is_error"] is False
    assert ex["response"]["result"]["project"] == 4


def test_recorded_example_matches_a_fresh_direct_call():
    """Breaks if the server's answer drifts from the committed example (the coin
    counter is deterministic at its default seed)."""
    from mcp_server import server as S
    ex = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    fresh = S.dispatch("cv_coin_counter", {})
    assert fresh["summary"] == ex["response"]["result"]["summary"]
    assert fresh["metrics"] == ex["response"]["result"]["metrics"]


def test_example_input_schema_is_the_registry_schema():
    from cvkit import registry
    ex = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    assert ex["input_schema"] == registry.get(4).json_schema()
