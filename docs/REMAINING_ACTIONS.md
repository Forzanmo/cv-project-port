# Submission checklist: only what needs you

The current snapshot is published as `v1.1.0-submission` with these items open. Do not move that tag; publish later work as a new version.

This is the one list of what is left. Everything on it needs your phone, your accounts, your judgement or the TA. Everything
else is done; the evidence is in [`FINAL_SUBMISSION_AUDIT.md`](FINAL_SUBMISSION_AUDIT.md).

## Required by the guide and still open

- [ ] **1. Send the TA message** and record the dated answers in [`COMPLIANCE.md`](COMPLIANCE.md). Four questions: one repository or four, the
      topics of Labs 5 to 9, whether synthetic calibration is enough, and which GitHub accounts to invite. The text is in
      [`OWNER_CAPTURE_CHECKLIST.md`](OWNER_CAPTURE_CHECKLIST.md#message-for-the-ta).
- [ ] **2. Give the instructor access.** Nobody but you can open the repository today.
      [Steps](OWNER_SETUP_GUIDE.md#give-the-instructor-access).
- [ ] **3. Calibrate your own phone** (15 photos of the printed checkerboard, about 20 minutes). The guide names phone calibration in
      Milestone 2. [Section A](OWNER_CAPTURE_CHECKLIST.md#a-one-session-at-a-desk-about-2-hours).
- [ ] **4. Take one RAW photo with its JPEG.** The guide says "mini-ISP from RAW"; the current input is simulated.
      [Section B](OWNER_CAPTURE_CHECKLIST.md#b-one-walk-around-campus-on-a-sunny-day-about-2-hours).
- [ ] **5. Confirm the four milestone READMEs' "What I learned" openings** are still what you want to say. They are your words, so nobody else should
      edit them.

## Needed for each project you present as complete

The catalog is a menu of 18 briefs. It does not say that all 18 are required, so ask the TA or start with the project you will present.

- [ ] **6. Own photos or clips** for projects 1, 3, 4, 5, 6, 8, 9, 10 and 12, whose briefs say "self-captured".
- [ ] **7. A junction clip and 200 labelled vehicle crops** for project 16 (public traffic footage is also allowed; none with a clear
      licence was found).

Both are in [`OWNER_CAPTURE_CHECKLIST.md`](OWNER_CAPTURE_CHECKLIST.md) with counts, file names and commands. After each session run
`python scripts/captures.py check`, then `python scripts/captures.py run`, and commit the two reports.

## Optional

- [ ] **8. Kaggle secrets**, so GitHub can repeat project 15's baseline. [Steps](OWNER_SETUP_GUIDE.md#kaggle-secrets-for-project-15).
- [ ] **9. Move `plantvillage_deeplearning_paper_dataset.7z`** (824,169,630 bytes) to another disk. That brings the whole folder to
      1,447,857,017 bytes. The project's own data is already within budget.
- [ ] **10. A night road clip** for project 2's stretch goal, and the extras in
      [section D](OWNER_CAPTURE_CHECKLIST.md#d-optional-extras).
- [ ] **11. LinkedIn post.** The guide encourages it. A draft is in `docs/internal/LINKEDIN_DRAFT.md`.
- [ ] **12. Authorship.** Some commits are authored "Claude" and the later ones carry a co-author line. Follow the course's rules on
      declaring AI assistance; ask the TA if you are unsure.

## After any of these

- [ ] **13. Publish a new version**, for example `v1.2.0-submission`, once GitHub Actions passes on `main`.
