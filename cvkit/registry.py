"""Project registry: the single source of truth for all 18 capstone projects.

Every project module registers itself here with @register. One registry then
drives four consumers, so a project is described exactly once:

  1. ``mcp_server/`` turns each entry into an agent-callable tool schema.
  2. ``.github/workflows/run-all.yml`` runs every entry on every push.
  3. ``reports/scoreboard`` is generated from the metrics each entry returns.
  4. The Gradio demo builds one tab per entry.

A project's ``run`` returns a :class:`Result`: metrics (numbers that land in the
scoreboard) plus images (which become the README figures and demo GIFs).
"""

from __future__ import annotations

import dataclasses
import importlib
import pkgutil
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

MILESTONES = {
    "m1_classical_toolkit": "Classical Vision Toolkit",
    "m2_camera_pipeline": "Camera & Image Pipeline Suite",
    "m3_deep_vision": "Deep Vision: CNN + Transfer Learning",
    "m4_motion_segmentation": "Motion & Segmentation Toolkit",
}


def to_builtin(obj: Any) -> Any:
    """Recursively turn numpy scalars/arrays into JSON-safe Python values."""
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


@dataclass
class Param:
    """One input to a project. Mirrors a JSON-Schema property for the MCP server."""

    name: str
    type: str  # "string" | "number" | "integer" | "boolean" | "image"
    description: str
    required: bool = False
    default: Any = None

    def json_schema(self) -> dict:
        kind = "string" if self.type == "image" else self.type
        prop: dict[str, Any] = {"type": kind, "description": self.description}
        if self.type == "image":
            prop["description"] += " (path to an image file)"
        if self.default is not None:
            prop["default"] = self.default
        return prop


@dataclass
class Result:
    """What every project returns."""

    metrics: dict[str, Any] = field(default_factory=dict)
    images: dict[str, np.ndarray] = field(default_factory=dict)
    summary: str = ""
    frames: list[np.ndarray] = field(default_factory=list)  # for demo GIFs

    def __post_init__(self) -> None:
        self.metrics = to_builtin(self.metrics)

    def scalar_metrics(self) -> dict[str, Any]:
        return {
            k: v for k, v in self.metrics.items()
            if isinstance(v, (int, float, str, bool))
        }


@dataclass
class Project:
    id: int
    slug: str
    title: str
    tier: int
    milestone: str
    problem: str
    pipeline: str
    stretch: str
    params: list[Param]
    run: Callable[..., Result]
    harsh_aware: bool = False  # runs in the with/without robustness benchmark
    needs_dataset: str | None = None

    @property
    def tool_name(self) -> str:
        return f"cv_{self.slug}"

    def json_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {p.name: p.json_schema() for p in self.params},
            "required": [p.name for p in self.params if p.required],
        }

    def as_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d.pop("run")
        return d


_REGISTRY: dict[int, Project] = {}


def register(**kwargs) -> Callable:
    """Decorate a project's ``run`` function to put it in the registry."""

    def wrap(fn: Callable[..., Result]) -> Callable[..., Result]:
        project = Project(run=fn, **kwargs)
        if project.id in _REGISTRY:
            raise ValueError(f"project {project.id} registered twice")
        if project.milestone not in MILESTONES:
            raise ValueError(f"unknown milestone {project.milestone!r}")
        _REGISTRY[project.id] = project
        fn.project = project  # type: ignore[attr-defined]
        return fn

    return wrap


def load_all() -> dict[int, Project]:
    """Import every project module so the decorators fire."""
    import projects

    for milestone in MILESTONES:
        pkg = importlib.import_module(f"projects.{milestone}")
        for mod in pkgutil.iter_modules(pkg.__path__):
            importlib.import_module(f"projects.{milestone}.{mod.name}")
    return dict(sorted(_REGISTRY.items()))


def get(project_id: int) -> Project:
    load_all()          # idempotent; a partly-populated registry must not hide the rest
    return _REGISTRY[project_id]


def all_projects() -> list[Project]:
    return list(load_all().values())
