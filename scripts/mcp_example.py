"""Record one real MCP call for the README: start the server over stdio as an agent
would, list its tools, call the coin counter, and write ``reports/mcp_example.json``.

    python scripts/mcp_example.py

File paths in the answer are cut to their names (they are machine-specific), the
time stamp in each name is replaced by ``<time>``, and the wall-clock time is dropped, so the record is the same on every machine.
"""
import asyncio
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "mcp_example.json"
REQUEST = {"name": "cv_coin_counter", "arguments": {}}


async def record():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=sys.executable, args=["-m", "mcp_server.server"], cwd=str(ROOT))
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            spec = next(t for t in tools if t.name == REQUEST["name"])
            res = await session.call_tool(REQUEST["name"], REQUEST["arguments"])
    result = json.loads(res.content[0].text)
    result.pop("seconds", None)
    result["files"] = {k: re.sub(r"_\d+", "_<time>", Path(v).name, count=1)
                      for k, v in result.get("files", {}).items()}
    return {"transport": "stdio", "server": "python -m mcp_server.server",
            "tools_listed": len(tools), "tool_names": [t.name for t in tools],
            "request": REQUEST, "input_schema": spec.input_schema,
            "response": {"is_error": bool(res.is_error), "result": result},
            "data": "synthetic scene (default seed 0)"}


def main():
    doc = asyncio.run(record())
    OUT.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(json.dumps(doc["response"], indent=1))


if __name__ == "__main__":
    main()
