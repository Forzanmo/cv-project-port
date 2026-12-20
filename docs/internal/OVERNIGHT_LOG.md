# Overnight log, 20-21 Dec 2026

Unattended run on branch `readme-submission-fixes` (draft PR #3). Each entry: local time, decision, why.

| Time | Decision | Why |
|---|---|---|
| 21:33 | Start. CI on `3e78c53` is green (5/5 runs). | Baseline before any change. |
| 21:33 | `prompts/final_code_batch.md` does not exist anywhere in the clone. Task 0 is done from the list in the instructions: P16 counts crossings in both directions, a fragment-merge step chosen on synthetic seeds only, HD downscale, one run on the real clip. The TA wording is already in `3e78c53`, so it is skipped. | The instructions name the items; the file holding them is missing, so the inline list is the most likely intent. |
| 21:50 | P16 counts crossings in both directions (`crossing_direction`); tallies `counted_down` / `counted_up`. | Instruction; the public clip has 2 cars moving up that were never counted. |
| 21:50 | HD downscale: frames wider than 820 px (the synthetic junction's width, where the area threshold and morphology were built) are scaled down, never up. The public clip is 768 px wide, so it is not affected. | Review finding (memory on 1080p) and instruction. |
| 22:05 | Fragment merge chosen on synthetic tuning seeds 20-27 only (not scored seeds 0-3, not training seeds 11-14), candidates 0-32 px: total abs count error 4 at 0 px, 7 at 4 px, rising to 28 at 32 px. Chosen gap 0 px, so merging is off. Recorded in `reports/P16_MERGE_SELECTION.json`. | On the synthetic junction a fixed gap merges vehicles in neighbouring lanes; the rule was to choose on synthetic seeds only, and it says no merge. Not retuned on the real clip. |
| 22:20 | One run on the real clip after the change: 12 counted vs 4 true (+200%), 7 down and 5 up. Reported as is; no retuning. README box, milestone 4 README, manifest and report updated; the earlier 8 vs 4 is described as the downward-only figure. | Rule: report the real-clip number once, without retuning. Both-direction counting is correct, and it exposes the fragment over-count that merging (off on synthetic evidence) would have had to fix. |
| 22:20 | Added `.vercel/` to `.gitignore`. | Hard rule. |
| 22:40 | /code-review (medium) on 3e78c53..HEAD found 1 issue: with a calibration on a clip wider than 820 px, K was not scaled with the frames, so the undistortion was wrong and the speed was under-reported. Fixed test-first: `scale_intrinsics` and `source_width`. | Real finding; the fix is local. |
