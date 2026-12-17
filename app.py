"""One Gradio app, 18 tabs -- built from the same registry that drives the MCP
server and CI, so the demo can never drift from the code.

    python app.py                      # local
    (a Hugging Face Gradio Space now needs a paid plan; see README, Online demo)

Every tab has a **stage slider** over ``Result.frames``: drag it and the pipeline
advances one stage at a time. Project 11 (the ISP demo) is the reason it exists --
its brief asks for exactly that -- but the lane detector, the panorama and the
vehicle counter all read better one frame at a time than as a wall of thumbnails,
so the slider is the primary view everywhere and the all-at-once gallery sits in a
collapsed panel underneath.
"""
from __future__ import annotations

import os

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

        # Stages written to disk once, so dragging the slider is a file lookup
        # rather than a re-run of the pipeline.
        stage_dir = f"outputs/app/{project.slug}_stages"
        os.makedirs(stage_dir, exist_ok=True)
        stages = [viz.save_image(viz.bgr(f), f"{stage_dir}/{i:02d}.png")
                  for i, f in enumerate(res.frames)]
        if not stages:
            stages = [viz.save_image(viz.bgr(img), f"{stage_dir}/{i:02d}.png")
                      for i, img in enumerate(res.images.values())]
        # Gradio requires maximum > minimum, so a single-stage result still gets a
        # one-step range; the slider is just disabled there.
        last = max(len(stages) - 1, 1)
        return (res.summary, stages,
                gr.Slider(minimum=0, maximum=last, step=1, value=0,
                          label=f"Stage (0-{max(len(stages) - 1, 0)})",
                          interactive=len(stages) > 1),
                stages[0] if stages else None, gallery, gif, res.metrics)

    return runner


def show_stage(stages, index):
    """Slider callback: pick one already-rendered stage image."""
    if not stages:
        return None
    return stages[int(min(max(index, 0), len(stages) - 1))]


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
                            stages = gr.State([])
                            slider = gr.Slider(minimum=0, maximum=1, step=1, value=0,
                                               label="Stage", interactive=False)
                            stage_img = gr.Image(label="Pipeline stage", type="filepath")
                            with gr.Accordion("All stages at once", open=False):
                                gallery = gr.Gallery(label="Stages", columns=3, height="auto")
                            gif = gr.Image(label="Demo", type="filepath")
                            metrics = gr.JSON(label="Metrics")
                            btn.click(make_runner(p), inputs,
                                      [summary, stages, slider, stage_img, gallery, gif, metrics])
                            slider.change(show_stage, [stages, slider], stage_img)
    return demo


if __name__ == "__main__":
    build().launch()
