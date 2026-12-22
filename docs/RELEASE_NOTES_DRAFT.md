# Release notes (draft, not published)

Proposed tag: `v1.1.0-submission`. **Do not publish** until items 1 to 4 in [`REMAINING_ACTIONS.md`](REMAINING_ACTIONS.md) are settled and
GitHub Actions passes on the commit being tagged. `v1.0.0-submission` stays as it is.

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

## Known limits

No self-captured data yet, no phone calibration, no junction clip. Projects 1, 3 to 6 and 8 to 12 are measured on generated scenes.

## Publish it (owner, last step)

```bash
git checkout main && git pull
git tag -a v1.1.0-submission -m "CSE381 portfolio submission"
git push origin v1.1.0-submission
gh release create v1.1.0-submission --title "CSE381 portfolio submission" --notes-file docs/RELEASE_NOTES_DRAFT.md
```

Remove the "draft" wording and this section from the notes first.
