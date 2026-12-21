---
title: Egypt Vision Lab — Portfolio Demo
emoji: 🔬
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: "6.33.1"
python_version: "3.13"
app_file: app.py
pinned: false
license: mit
---

Two focused, interactive demonstrations for the CSE381/CSE5635 portfolio:

- **Camera/ISP:** inspect the stages of a simulated Bayer image, or upload a non-sensitive photo to generate a simulated Bayer input.
- **Deep vision:** upload a flower photo to classify among the first 20 Oxford Flowers-102 classes using a frozen MobileNetV2 and a separately trained linear head. The included model manifest records measured validation performance, not the previous lab score.

This demo is an educational prototype, not a general flower identifier. Do not upload
people, personal documents, medical images or other sensitive content. Uploaded
images are processed in memory or in an isolated temporary directory; Gradio's
upload cache is periodically cleared. No datasets or original repository history
are bundled. Private staging must be verified before public release.

Original code: https://github.com/Forzanmo/cv-project-port
