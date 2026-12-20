# Milestone 3: Deep Vision — CNN + Transfer Learning

![Synthetic milestone demo](../../assets/p13_leaf_disease.gif)

*Illustration from a synthetic smoke-test scene, not the accompanying real-data result.*

[All milestones](../../README.md) · [Portfolio readiness](../../docs/internal/PORTFOLIO_READINESS.md)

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
| 10 | CNN from scratch vs an MLP with **more** parameters (1,089,290 to 141,354), same data and epochs | **69.5%** vs **39.5%** on CIFAR-10 *(rerun 17 Dec 2026 on a GitHub runner; CI skips this lab)* |
| 11 | Frozen MobileNetV2 + linear head vs the same small CNN from scratch, same images | **88.5%** vs **43.5%** on Flowers-102, 20 classes *(rerun 17 Dec 2026 on a GitHub runner; CI skips this lab)* |

Lab 10 deliberately gives the MLP the larger parameter budget, so its 30-point loss is attributable to weight sharing
and locality rather than to size — the usual version of this comparison hands the CNN more capacity as well as a better
inductive bias and then credits the whole gap to convolution. Lab 11 deliberately gives the from-scratch arm *more*
compute: on the GitHub runner the transfer arm finished in 4.3 seconds against 239, and still won by 45 points. That is transfer learning's
actual claim, which is not about a higher ceiling given unlimited compute but about getting somewhere useful on a small
dataset and a laptop.

## Results on real data

All four projects have run on real datasets, with a **frozen ImageNet MobileNetV3** backbone and a linear head
(`pip install -r requirements-torch.txt`, then `CVKIT_BACKBONE=torch`). Every metric names the backbone that produced
it; nothing here is fine-tuned, which is what the briefs ask for.

| # | Project | Dataset | Classical kNN baseline | Frozen MobileNetV3 + head |
|---|---|---|---|---|
| 13 | Leaf disease | PlantVillage 32×32, 38 classes | 41.1% | **85.3%** |
| 14 | Arabic OCR | AHCD, 28 letters | — | **87.1%** per character, **20.0%** per word (200 words from test-split letters; was 25.0% on 40 words that could reuse training letters; letters read inside words 61.8%, was 70.6%). Real words: 21.5% without lexicon, 75.0% with a 2000-word closed-vocabulary lexicon (200 frequent Arabic words spelled in isolated letters; every test word is in the lexicon) |
| 15 | Deepfake detector | Yonsei real-and-fake faces | 56.1% | 55.1% (rerun locally, not on the runner: [why](../../reports/REAL_DATA_RESULTS.md)) |
| 18 | Medical screening | RetinaMNIST, 5 severity grades | 72.2% | 70.9% |

Three things in that table are worth reading carefully rather than skipping.

**Project 13 is where transfer learning paid.** The classical baseline (colour, texture and edge features with a nearest-neighbour head) reached 41.1%; the same
features with the frozen backbone and a linear head reached 85.3%. That is the accuracy delta the brief asks for, and it is large.

**Project 15 is where it did not, and that is the finding.** A pretrained ImageNet backbone made the deepfake detector
*slightly worse* than the classical baseline (55.1% against 56.1%, both barely above chance). ImageNet features describe
what an image is *of*; the evidence of a face swap lives in compression and blending artefacts, which those features are
trained to be invariant to. A Haar frontal-face crop stage reports 86.1% detection on an already-cropped dataset; this does not establish detection in the wild. The honest conclusion is that this brief needs a fine-tuned or
artefact-specific model, not a frozen general-purpose one.

**Project 18's stretch goal: severity, with the baseline that matters.** Stratified by RetinaMNIST's five
diabetic-retinopathy grades (grade 0 is judged by being called normal, every other grade by being caught), on the
17 December rerun with 1,020 images and 306 held out:

| Grade | 0 (none) | 1 | 2 | 3 | 4 (proliferative) |
|---|---|---|---|---|---|
| Test images | 209 | 15 | 30 | 38 | 14 |
| Correct | 78.9% | 33.3% | 43.3% | 63.2% | 71.4% |

Overall accuracy is 70.9%, just above the 68.3% always-normal baseline on the same test set (209/306) and below the
classical baseline's 72.2%. Sensitivity is 53.6%. The mild grades are the ones it misses, which is the clinically
worse direction; grade 1 and grade 4 still have fewer than 20 test cases each. Research and educational use only.

Every project here also reports a classical-vs-learned comparison, a confusion matrix, per-class precision/recall, and
an occlusion map showing where the model is looking.

## What I learned

> **Pending owner review.** The guide asks for a short personal reflection, and only the repository's owner can
> write it. Until then, this section lists what the measured results show, not a personal account.

**Learning outcomes supported by the measured results**

The real-data results show that a frozen ImageNet backbone is not universally better: the plant classifier rose from 41.1% to 85.3%, while the deepfake result remained near chance. Character accuracy also does not establish word accuracy, and the OCR word experiment uses constructed words: random letter strings for the headline, and real Arabic words drawn as isolated letters for the lexicon comparison, never connected handwriting. For medical screening, the model's 70.9% is only just above the held-out always-normal baseline of 209/306 (68.3%) and below its classical baseline (72.2%); sensitivity and precision provide important complementary information. A separate hosted Flowers-102 demo will report its own validation result rather than reusing the lab's earlier score.

## Built with

Python · OpenCV · NumPy · scikit-learn · PyTorch (frozen MobileNetV3) · Gradio. CSE381 Computer Vision, MSA University. MIT licence.
