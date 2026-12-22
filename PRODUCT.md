# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users
Primary (confirmed by the owner, 22 December 2026): the CSE381 course instructor, who must judge 18 projects against the course briefs quickly,
see the evidence and see what is still open. Secondary: recruiters and classmates who follow the link.

## Product Purpose
Egypt Vision Lab is one student's Computer Vision portfolio for MSA University: 18 project pipelines and 10 lab modules in four milestones, on one
shared toolkit. The website lets a visitor see what each project does, operate some of them in the browser, and judge the measured results.

## Positioning
Every number on the site is copied from a results file when the site is built, and every result says whether it came from real data, public footage
or a generated scene.

## Operating Context
Opened from a submission message, on a laptop or phone. The code repository is private, so its links work only for people with access.

## Capabilities and Constraints
- Static files on Vercel: no server, no build framework, no visitor image leaves the device.
- Runs in the browser: the image pipeline of project 11, the flower classifier of lab 11, and a few small browser versions of classical projects
  (confirmed scope). Browser versions are separate from the tested Python code and must be labelled so.
- All 18 projects run locally with `python app.py`.
- New versions go to a preview address first; the owner decides when the public page changes.

## Evidence on Hand
Results in `reports/`, figures in `assets/` (all generated scenes), the README's data-limitations box, `docs/SUBMISSION_TRACEABILITY.csv`.
Absent and never to be implied: self-captured data, junction footage, instructor approval, clinical validity.

## Product Principles
- Show weak results as plainly as strong ones.
- A picture beside a result must come from the same kind of data as the result, or say that it does not.
- The visitor can operate something within seconds.
- Plain words before method names.

## Accessibility & Inclusion
WCAG 2.2 AA, keyboard operation, reduced motion, 375 px phones.
