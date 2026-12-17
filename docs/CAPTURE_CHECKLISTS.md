# Capture checklists (owner's task)

These are the photos and clips only you can take. Each list says what to shoot, how many, and the file layout that
`scripts/captures.py` expects. Put everything under `data/captures/` (git-ignored). When a folder is ready:

```bash
python scripts/captures.py check   # counts, unreadable files, duplicates, GPS in EXIF
python scripts/captures.py run     # writes reports/CAPTURED_RESULTS.md and reports/captured_results.json
```

Add a `truth.csv` (`file,<column>`) wherever you can measure the right answer by hand. Without it a result is
recorded as "no ground truth" and is not scored. Commit the generated reports, not the raw photos, unless you have
stripped GPS and checked that nobody is identifiable.

General rules for every capture: phone at its normal camera app settings, no filters, note the phone model once
in `data/captures/PHONE.txt`, and vary the conditions the brief names (angle, lighting) on purpose rather than by
accident.

## Project 1: document scanner (30–50 photos)
- [ ] 30+ photos of A4 pages or notebooks on a contrasting surface, at 0°, 15°, 30° and 45° tilt.
- [ ] At least 10 under poor light (evening room light, a shadow across the page).
- [ ] Layout: `data/captures/p01_document_scanner/*.jpg`.

## Project 2: lane detector (2+ clips)
- [ ] One day clip and one night clip, 20–60 s each, phone fixed to the dashboard, passenger seat only. Never film while driving.
- [ ] Layout: `data/captures/p02_lane_detector/*.mp4`.

## Project 3: panorama (1+ series)
- [ ] 3–6 photos of a campus view, turning on the spot, about 40% overlap between neighbours.
- [ ] Layout: `data/captures/p03_panorama/<series_name>/*.jpg`.

## Project 4: coin counter (10+ photos)
- [ ] Mixed Egyptian coins on a plain sheet, overhead, with an ID-1 card (bank or student card, details covered) in frame.
- [ ] `truth.csv` with `file,true_value_egp` (count the coins by hand).
- [ ] Layout: `data/captures/p04_coin_counter/*.jpg`.

## Project 5: bubble grader (one batch of 10–20 sheets)
- [ ] Print the template from `python scripts/make_bubble_sheet.py`, have volunteers fill 10–20 sheets, photograph each.
- [ ] Include 2–3 sheets with deliberate double marks to test the ambiguous-mark flag.
- [ ] `answer_key.txt` in the batch folder: the correct choices as 0-based indices, e.g. `0,2,1,3,0,1,2,3,0,1`. Layout: `data/captures/p05_bubble_grader/<batch>/*.jpg`.

## Project 6: court lines (5+ photos)
- [ ] A campus futsal or basketball court from the stands, several positions.
- [ ] Layout: `data/captures/p06_court_lines/*.jpg`.

## Project 7: parking (1 clip)
- [ ] A fixed-camera clip (window or tripod) of a car park, 5+ minutes, cars arriving or leaving.
- [ ] `bays.txt` with the bay rectangles in pixels as `x,y,w,h;x,y,w,h;...` (read them off the first frame).
- [ ] Layout: `data/captures/p07_parking/*.mp4`.

## Project 8: produce sizer (10+ photos)
- [ ] Fruit next to an ID-1 card on a flat table, camera roughly above; whole card visible.
- [ ] Measure each fruit's diameter with a ruler: `truth.csv` with `file,true_diameter_mm`.
- [ ] Layout: `data/captures/p08_produce_sizer/*.jpg`.

## Project 9: ID and luggage-tag rectifier (10+ photos)
- [ ] Make ID-style or luggage-tag cards with invented text. **Do not photograph a real ID.**
- [ ] Shoot under harsh sun, shade and mixed light, at an angle.
- [ ] `truth.csv` with `file,expected_text` (the text printed on the card) to score OCR.
- [ ] Layout: `data/captures/p09_id_rectifier/*.jpg`.

## Project 10: HDR (1+ scene)
- [ ] 3–5 bracketed exposures of a bright-sky scene from a tripod or a steady surface (phone AE lock or bracketing mode).
- [ ] Layout: `data/captures/p10_hdr/<scene>/*.jpg`, file names in exposure order.

## Project 11: ISP stretch (1 pair)
- [ ] Enable RAW/DNG in the phone camera, take one shot, and keep both the `.dng` and the phone's `.jpg` (same file stem).
- [ ] `pip install rawpy` to read the DNG. Layout: `data/captures/p11_isp/shot1.dng` + `shot1.jpg`.

## Project 12: AR guide (1 clip)
- [ ] Print 2+ ArUco markers (DICT_4X4_50, 60 mm) and film them on walls around campus.
- [ ] Optional: calibrate your phone first with `scripts/calibrate_camera.py` and a printed checkerboard.
- [ ] Layout: `data/captures/p12_ar_guide/*.mp4`.

## Project 16: vehicle counter (1 clip)
- [ ] A fixed clip of a junction from a footbridge or window, 1–3 minutes.
- [ ] Count the vehicles crossing by hand: `truth.csv` with `file,true_count`.
- [ ] Optional: a few hundred crops in `crops/<car|bus|truck|motorcycle>/` to train the classifier on real vehicles.
- [ ] Layout: `data/captures/p16_vehicle_counter/*.mp4`.

## Project 17: crowd (1 clip)
- [ ] Any elevated-view crowd clip you are allowed to use, saved as `data/crowd.mp4`.

## Owner-only items that are not captures
- [ ] Write the five "What I learned" reflections in your own words (README and four milestone READMEs).
- [ ] Decide the online demo host and give the Hugging Face token and publish approval (see `docs/REMAINING_ACTIONS.md`).
- [ ] Rerun `scripts/real_data_results.py` with the datasets and torch to refresh the stale entries.
