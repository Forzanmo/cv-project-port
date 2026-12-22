---
title: Egypt Vision Lab
emoji: 🌼
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
---
# Egypt Vision Lab

A walk-through gallery of 18 computer-vision projects. Projects 1, 4, 5, 7 and 11 have small browser versions (`vision.mjs`, `isp.mjs`), separate from the tested Python code, and Lab 11's 20-class flower classifier runs in the browser. An image you choose stays in the browser. The classifier uses a frozen MobileNetV2 backbone and an exported logistic-regression head trained on Oxford Flowers-102 (first 20 labels). Model evaluation and provenance are in model/flower_manifest.json. This is an educational restricted-label classifier, not a general-purpose flower identification service.
