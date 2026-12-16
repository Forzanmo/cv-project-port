"""cvkit -- the shared library behind all 18 CSE381 capstone projects.

Import surface is deliberately flat: projects do ``from cvkit import ...``.
"""

from . import classical, geometry, harsh, imaging, learn, metrics, registry, synth, viz
from .registry import Param, Project, Result, register

__all__ = ["classical", "geometry", "harsh", "imaging", "learn", "metrics",
           "registry", "synth", "viz", "Param", "Project", "Result", "register"]
