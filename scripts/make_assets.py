"""Regenerate the README figures and demo GIFs for all 18 projects."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cvkit import registry, viz

OUT = "assets"
os.makedirs(OUT, exist_ok=True)
for p in registry.all_projects():
    r = p.run()
    key = next((k for k in ("panel", "result", "hdr", "panorama", "heatmap", "comparison", "confusion") if k in r.images),
               next(iter(r.images), None))
    if key:
        viz.save_image(r.images[key], f"{OUT}/p{p.id:02d}_{p.slug}.png")
    if r.frames:
        viz.save_gif(r.frames[:: 2 if len(r.frames) > 12 else 1], f"{OUT}/p{p.id:02d}_{p.slug}.gif", fps=3, max_width=320)
    print(p.id, p.slug, key, len(r.frames))
