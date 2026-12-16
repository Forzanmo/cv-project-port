"""The course's thirteen labs, grouped into the portfolio guide's four milestones.

The ``projects/`` tree holds the 18 *capstone* briefs. This tree holds the *lab*
work the Student Portfolio & GitHub Guide builds its four milestones from -- the
from-scratch Harris detector, the SIFT/ORB ratio-test ablation, the calibration
lab, the CIFAR-10 CNN, the MobileNet transfer-learning run, Lucas-Kanade
tracking, background subtraction and the segmentation IoU/Dice table.

They are kept apart from ``projects/`` on purpose. A lab's job is to show that one
technique was implemented and measured, usually against a reference
implementation or a known ground truth; a project's job is to solve a brief end to
end. Mixing them would put teaching exercises on the capstone scoreboard.

Run them all and write ``reports/LABS.md``::

    python -m labs.run_all              # classical labs only, no torch needed
    python -m labs.run_all --heavy      # adds the two training labs (10 and 11)

Every lab module exposes ``LAB`` (metadata) and ``run()`` returning a
``cvkit.registry.Result``, so the same metrics/images contract as a project.
"""
from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass, field
from typing import Callable

MILESTONES = {
    "m1_classical_toolkit": "Classical Vision Toolkit (Labs 1-4)",
    "m2_camera_pipeline": "Camera & Image Pipeline Suite (Labs 5-9)",
    "m3_deep_vision": "Deep Vision: CNN + Transfer Learning (Labs 10-11)",
    "m4_motion_segmentation": "Motion & Segmentation Toolkit (Labs 12-13)",
}


@dataclass
class Lab:
    """What a lab declares about itself, for the generated report."""

    number: int
    slug: str
    title: str
    milestone: str
    question: str          # what the lab is meant to settle
    method: str            # how it settles it
    heavy: bool = False    # needs torch and a dataset download
    headline: str = ""     # the metric key quoted as the result
    run: Callable | None = field(default=None, repr=False)


def discover() -> list[Lab]:
    """Import every lab module and collect its ``LAB``, ordered by lab number."""
    labs = []
    for milestone in MILESTONES:
        pkg = importlib.import_module(f"labs.{milestone}")
        for mod in sorted(m.name for m in pkgutil.iter_modules(pkg.__path__)):
            module = importlib.import_module(f"labs.{milestone}.{mod}")
            lab = getattr(module, "LAB", None)
            if lab is not None:
                lab.run = module.run
                labs.append(lab)
    return sorted(labs, key=lambda l: (l.number, l.slug))
