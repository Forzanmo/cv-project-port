---
title: Egypt Vision Lab
emoji: 🌼
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
---
# Egypt Vision Lab

Browser-local image processing and 20-class flower inference. The uploaded image stays in the browser. The classifier uses a frozen MobileNetV2 backbone and an exported logistic-regression head trained on Oxford Flowers-102 (first 20 labels). Model evaluation and provenance are in model/flower_manifest.json. This is an educational restricted-label classifier, not a general-purpose flower identification service.
