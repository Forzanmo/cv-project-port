# Milestone 3: Deep Vision — CNN + Transfer Learning

![Synthetic milestone demo](../../assets/p13_leaf_disease.gif)

*Illustration from a synthetic smoke-test scene, not the accompanying real-data result.*

[All milestones](../../README.md) · [Portfolio readiness](../../docs/PORTFOLIO_READINESS.md)

Projects 13–15 and 18. Each module's docstring states the pipeline from the course brief and which stretch goal it
implements. Run any of them with `python -c "from cvkit import registry; print(registry.get(<id>).run().summary)"`,
through `python app.py`, or through the MCP server. Synthetic results are in
[`reports/SCOREBOARD.md`](../../reports/SCOREBOARD.md); the real-data results below are in
[`reports/REAL_DATA_RESULTS.md`](../../reports/REAL_DATA_RESULTS.md).

The guide's lab work for this milestone — a CNN trained from scratch on CIFAR-10 and MobileNetV2 transfer learning on
flowers — is in [`labs/m3_deep_vision/`](../../labs/m3_deep_vision), with full results in
[`reports/LABS.md`](../../reports/LABS.md):

| Lab | Comparison | Result |
|---|---|---|
| 10 | CNN from scratch vs an MLP with **more** parameters (1,089,290 to 141,354), same data and epochs | **69.5%** vs **39.8%** on CIFAR-10 *(carried forward from the run at commit `b44365b`; CI skips this lab)* |
| 11 | Frozen MobileNetV2 + linear head vs the same small CNN from scratch, same images | **88.5%** vs **44.5%** on Flowers-102, 20 classes *(carried forward from the run at commit `b44365b`; CI skips this lab)* |

Lab 10 deliberately gives the MLP the larger parameter budget, so its 30-point loss is attributable to weight sharing
and locality rather than to size — the usual version of this comparison hands the CNN more capacity as well as a better
inductive bias and then credits the whole gap to convolution. Lab 11 deliberately gives the from-scratch arm *more*
compute: the transfer arm finishes in 15 seconds against 168, and still wins by 44 points. That is transfer learning's
actual claim, which is not about a higher ceiling given unlimited compute but about getting somewhere useful on a small
dataset and a laptop.

## Results on real data

All four projects now run on real datasets, with a **frozen ImageNet MobileNetV3** backbone and a linear head
(`pip install -r requirements-torch.txt`, then `CVKIT_BACKBONE=torch`). Every metric names the backbone that produced
it; nothing here is fine-tuned, which is what the briefs ask for.

| # | Project | Dataset | Classical kNN baseline | Frozen MobileNetV3 + head |
|---|---|---|---|---|
| 13 | Leaf disease | PlantVillage 32×32, 38 classes | 41.1% | **85.3%** |
| 14 | Arabic OCR | AHCD, 28 letters | — | **87.1%** per character, **25.0%** per word |
| 15 | Deepfake detector | Yonsei real-and-fake faces | 54.4% | 53.6% |
| 18 | Medical screening | RetinaMNIST, 5 severity grades | 70.7% | 72.0% |

Three things in that table are worth reading carefully rather than skipping.

**Project 13 is where transfer learning paid.** The classical baseline (colour, texture and edge features with a nearest-neighbour head) reached 41.1%; the same
features with the frozen backbone and a linear head reached 85.3%. That is the accuracy delta the brief asks for, and it is large.

**Project 15 is where it did not, and that is the finding.** A pretrained ImageNet backbone made the deepfake detector
*slightly worse* than the classical baseline (53.6% against 54.4%, both barely above chance). ImageNet features describe
what an image is *of*; the evidence of a face swap lives in compression and blending artefacts, which those features are
trained to be invariant to. A Haar frontal-face crop stage reports 86.1% detection on an already-cropped dataset; this does not establish detection in the wild. The honest conclusion is that this brief needs a fine-tuned or
artefact-specific model, not a frozen general-purpose one.

**Project 18's stretch goal is the interesting result, but the sample is small.** Stratified by RetinaMNIST's five
diabetic-retinopathy grades (grade 0 is judged by being called normal, every other grade by being caught):

| Grade | 0 (none) | 1 | 2 | 3 | 4 (proliferative) |
|---|---|---|---|---|---|
| Test images | 56 | 4 | 4 | 9 | 2 |
| Correct | 71.4% | 50.0% | 100% | 66.7% | 100% |

Overall accuracy is 72.0%, below the 74.7% always-normal baseline on the held-out test set (56/75). The 70.2% in the historical report was computed over the full sampled pool, not the test set. Sensitivity is 73.7%. With two to nine test cases
per grade, none of these severity figures is reliable yet.

Every project here also reports a classical-vs-learned comparison, a confusion matrix, per-class precision/recall, and
an occlusion map showing where the model is looking.

## What I learned

> **Pending owner review.** The guide asks for a short personal reflection, and only the repository's owner can
> write it. Until then, this section lists what the measured results show, not a personal account.

**Learning outcomes supported by the measured results**

The real-data results show that a frozen ImageNet backbone is not universally better: the plant classifier rose from 41.1% to 85.3%, while the deepfake result remained near chance. Character accuracy also does not establish word accuracy, and the OCR word experiment uses constructed words. For medical screening, the held-out always-normal baseline is 56/75 (74.7%), exceeding the model's 72.0% accuracy; sensitivity and precision provide important complementary information. A separate hosted Flowers-102 demo will report its own validation result rather than reusing the lab's earlier score.

## Built with

Python · OpenCV · NumPy · scikit-learn · PyTorch (frozen MobileNetV3) · Gradio. CSE381 Computer Vision, MSA University. MIT licence.
