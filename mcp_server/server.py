"""MCP server: all 18 projects as agent-callable tools.

Run:  python -m mcp_server.server          (stdio, for Claude Desktop / Claude Code)

Tool schemas are *generated from the project registry*, so adding or changing a
project can never leave the agent interface stale. Each call runs the project,
saves its figures under ``outputs/mcp/`` and returns the metrics plus file paths.

Two extra tools make the toolkit composable by an agent:
  cv_list_projects    discover what exists, by tier / milestone
  cv_robustness       run one project across lighting conditions, with and
                      without the harsh-conditions stage
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import numpy as np

from cvkit import registry, viz
from cvkit.registry import Project

OUT = Path(__file__).resolve().parent.parent / "outputs" / "mcp"


def _call_project(p: Project, args: dict) -> dict:
    kwargs = {k: v for k, v in args.items() if v is not None}
    t0 = time.time()
    res = p.run(**kwargs)
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = f"{p.slug}_{int(t0)}"
    files = {}
    for name, img in res.images.items():
        files[name] = viz.save_image(img, str(OUT / f"{stamp}_{name}.png"))
    if res.frames:
        files["demo_gif"] = viz.save_gif(res.frames, str(OUT / f"{stamp}.gif"))
    return {"project": p.id, "title": p.title, "summary": res.summary,
            "metrics": res.metrics, "files": files, "seconds": round(time.time() - t0, 2)}


def _robustness(project_id: int, seeds: int = 3) -> dict:
    from reports.benchmark import robustness_for
    return robustness_for(registry.get(project_id), seeds=seeds)


def tool_specs() -> list[dict]:
    specs = [{
        "name": "cv_list_projects",
        "description": "List the 18 computer-vision capstone projects with tier, milestone, "
                       "pipeline and which tool name runs each.",
        "inputSchema": {"type": "object", "properties": {
            "tier": {"type": "integer", "description": "Filter to tier 1, 2 or 3"}}},
    }, {
        "name": "cv_robustness",
        "description": "Run one project under clean/harsh_sun/night/shadow/low_contrast lighting, "
                       "each with and without the harsh-conditions enhancement, and return the "
                       "headline metric for every cell. Only projects marked harsh_aware.",
        "inputSchema": {"type": "object", "properties": {
            "project_id": {"type": "integer", "description": "1-18"},
            "seeds": {"type": "integer", "description": "Scenes averaged per cell", "default": 3}},
            "required": ["project_id"]},
    }]
    for p in registry.all_projects():
        specs.append({
            "name": p.tool_name,
            "description": f"[Tier {p.tier}, project {p.id}] {p.title}. {p.problem} "
                           f"Pipeline: {p.pipeline}. Stretch: {p.stretch}.",
            "inputSchema": p.json_schema(),
        })
    return specs


def dispatch(name: str, args: dict) -> dict:
    if name == "cv_list_projects":
        ps = registry.all_projects()
        if args.get("tier"):
            ps = [p for p in ps if p.tier == args["tier"]]
        return {"projects": [{"id": p.id, "tool": p.tool_name, "tier": p.tier, "title": p.title,
                              "milestone": p.milestone, "pipeline": p.pipeline,
                              "harsh_aware": p.harsh_aware} for p in ps]}
    if name == "cv_robustness":
        return _robustness(int(args["project_id"]), int(args.get("seeds", 3)))
    for p in registry.all_projects():
        if p.tool_name == name:
            return _call_project(p, args)
    raise ValueError(f"unknown tool {name!r}")


async def main() -> None:
    from mcp import types
    from mcp.server import Server
    from mcp.server.stdio import stdio_server

    async def on_list_tools(ctx, params):
        return types.ListToolsResult(tools=[types.Tool(**t) for t in tool_specs()])

    async def on_call_tool(ctx, params):
        try:
            result = await asyncio.to_thread(dispatch, params.name, params.arguments or {})
            is_error = False
        except Exception as e:  # surface failures to the agent instead of crashing the server
            result, is_error = {"error": f"{type(e).__name__}: {e}"}, True
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(result, indent=2, default=str))],
            isError=is_error)

    server = Server("egypt-vision-lab", on_list_tools=on_list_tools, on_call_tool=on_call_tool)
    async with stdio_server() as (r, w):
        await server.run(r, w, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
