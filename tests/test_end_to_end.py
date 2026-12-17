"""End-to-end checks of the two entry points a visitor actually uses.

The unit tests call project functions directly; these start the real interfaces:
the MCP server as a subprocess over stdio (tool discovery and one tool call), and
the Gradio app's own runner for one tab (what pressing "Run" executes).
"""
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_mcp_server_starts_lists_tools_and_answers_a_call():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def go():
        params = StdioServerParameters(command=sys.executable, args=["-m", "mcp_server.server"], cwd=str(ROOT))
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = (await session.list_tools()).tools
                result = await session.call_tool("cv_coin_counter", {"seed": 1})
                return [t.name for t in tools], result

    names, result = asyncio.run(asyncio.wait_for(go(), timeout=180))
    assert len(names) == 20 and "cv_document_scanner" in names
    assert not getattr(result, "is_error", getattr(result, "isError", False))
    payload = json.loads(result.content[0].text)
    assert "total_egp" in payload["metrics"]


def test_app_builds_and_a_tab_runs_inference(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)          # the runner writes outputs/app/...
    import app
    from cvkit import registry

    demo = app.build()
    assert demo is not None
    project = registry.get(4)
    summary, stages, _slider, first, gallery, _gif, metrics = app.make_runner(project)(
        *[p.default for p in project.params])
    assert summary and stages and Path(first).exists() and gallery
    assert "total_egp" in metrics
