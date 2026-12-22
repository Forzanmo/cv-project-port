# Release notes: v1.1.0-submission

CSE381 Computer Vision portfolio, MSA University: 18 project pipelines and 10 lab modules in four milestones. This is the current submission
snapshot. **Some course requirements are still open; they are listed below.**

- Start here: [instructor guide](https://github.com/Forzanmo/cv-project-port/blob/v1.1.0-submission/docs/INSTRUCTOR_GUIDE.md)
- Live demo: https://static-publish.vercel.app (small browser versions of projects 1, 4, 5, 7 and 11 and the
  Lab 11 flower classifier; the other projects are shown as recorded results)
- Requirement-by-requirement audit: [final submission audit](https://github.com/Forzanmo/cv-project-port/blob/v1.1.0-submission/docs/FINAL_SUBMISSION_AUDIT.md). Estimated score 84.5/100, a self-assessment and not a
  university grade

## Requirements still open

**Named in the portfolio guide**
- Phone camera calibration: the tool works, but only generated checkerboard photos have been used.
- Mini-ISP from RAW: only simulated sensor data has been run.
- One repository per milestone: this is one repository with four milestone folders. The TA has not confirmed that this is accepted.
- Labs 5 to 9: two topics are not named in the guide and have no module.

**Data the project briefs ask for**
- Projects 1, 3, 4, 5, 6, 8, 9, 10 and 12 have no self-captured data. Their numbers come from generated scenes.
- Project 16 has no junction footage and no labelled real vehicle crops.

No instructor or TA approval of any of these is recorded.

## Changes since v1.0.0-submission

**Results**
- Project 14: a trimming mismatch was fixed, so words composed from separate letters went from 20.0% to 47.5%. Real joined handwriting was
  measured for the first time: 0.1%. A separate word reader trained on real handwriting
  reads 57.0% of unseen words (`scripts/p14_word_reader.py`).
- Project 15: artefact features reach 60.0% balanced accuracy with JPEG settings controlled. Still weak.
- Project 16: a comparison tracker and a choice by scene cut the count error on 40 unused synthetic scenes from 62 to 43. The project's
  own counter is unchanged and still counts 12 vehicles for 4 on a public clip.
- Project 18: a penalty and threshold chosen on training images raise sensitivity from 53.6% to 90.7%, at 65.1% specificity.

**Fixes**
- Project 7 reads long clips without running out of memory.
- `scripts/captures.py` scores whole road clips, refuses to score a vehicle clip it read only in part, uses the owner's calibration, and
  survives an unreadable calibration file.

**Delivery**
- Live browser demo, one owner checklist, a printable capture kit and an instructor guide.
- Dataset downloads in the evidence workflows are pinned and checked by SHA-256.

## Known limits of the results

- Project 14's own pipeline reads 0.1% of real joined handwriting. The word reader is one training run, and some test writers may also be in training.
- Project 15 is a weak detector, and project 16 over-counts.
- Project 18 is a teaching prototype and must not be used for diagnosis.
- No person has reviewed the code. An AI assistant (Claude) helped write code and documents.
