"""One Gradio app, 18 tabs -- built from the same registry that drives the MCP
server and CI, so the demo can never drift from the code.

    python app.py                      # local
    (deploys unchanged to a free Hugging Face Space: app_file = app.py)
"""
from __future__ import annotations

import cv2
import gradio as gr

from cvkit import registry, viz

TIERS = {1: "Tier 1 - Foundational", 2: "Tier 2 - Intermediate", 3: "Tier 3 - Advanced"}


def make_runner(project):
    names = [p.name for p in project.params]

    def runner(*values):
        kwargs = {}
        for p, v in zip(project.params, values):
            if v in (None, ""):
                continue
            kwargs[p.name] = int(v) if p.type == "integer" else float(v) if p.type == "number" else v
        res = project.run(**kwargs)
        gallery = [(cv2.cvtColor(viz.bgr(img), cv2.COLOR_BGR2RGB), name) for name, img in res.images.items()]
        gif = None
        if res.frames:
            gif = viz.save_gif(res.frames, f"outputs/app/{project.slug}.gif")
        return res.summary, gallery, gif, res.metrics

    return runner


def component(p):
    if p.type == "image":
        return gr.Image(label=p.description, type="filepath")
    if p.type == "boolean":
        return gr.Checkbox(label=p.description, value=bool(p.default))
    if p.type in ("integer", "number"):
        return gr.Number(label=p.description, value=p.default)
    return gr.Textbox(label=p.description, value=p.default or "")


def build() -> gr.Blocks:
    projects = registry.all_projects()
    with gr.Blocks(title="Egypt Vision Lab") as demo:
        gr.Markdown("# Egypt Vision Lab\nAll 18 CSE381 capstone projects, one app. "
                    "Leave inputs empty to run on the built-in synthetic scene. "
                    "Learned-classifier tabs say plainly when they ran on synthetic stand-in data.")
        for tier in (1, 2, 3):
            with gr.Tab(TIERS[tier]):
                with gr.Tabs():
                    for p in [q for q in projects if q.tier == tier]:
                        with gr.Tab(f"{p.id}. {p.title}"):
                            gr.Markdown(f"**Problem.** {p.problem}\n\n**Pipeline.** {p.pipeline}\n\n"
                                        f"**Stretch goal.** {p.stretch}")
                            inputs = [component(q) for q in p.params]
                            btn = gr.Button("Run", variant="primary")
                            summary = gr.Markdown()
                            gallery = gr.Gallery(label="Stages", columns=3, height="auto")
                            gif = gr.Image(label="Demo", type="filepath")
                            metrics = gr.JSON(label="Metrics")
                            btn.click(make_runner(p), inputs, [summary, gallery, gif, metrics])
    return demo


if __name__ == "__main__":
    build().launch()
