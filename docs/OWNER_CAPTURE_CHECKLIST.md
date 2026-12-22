# Owner capture checklist

Everything here needs your phone, a printer or a person. It is the single list for physical evidence; nothing on it has
been faked or replaced with public images. "Minimum" is the course catalog's own number where it gives one, and is marked
*(suggested)* where it does not. The first photos worth taking are at the top.

## Before you start (20 minutes)

1. Print at 100% ("actual size"): `python scripts/make_print_pack.py` writes `outputs/print_pack.pdf` (one checkerboard, three
   AR markers) and `python scripts/make_bubble_sheet.py` writes `assets/bubble_sheet_blank.png` (print 10 copies).
2. Measure one checkerboard square and one marker with a ruler. They should be 25 mm and 60 mm.
3. Turn off location in the camera app. Write the phone model in `data/captures/PHONE.txt`.
4. Copy files unedited from the phone. Messaging apps shrink photos, so use a cable or a cloud drive.
5. `truth.csv` files start with the header line shown, then one line per photo, for example `IMG_01.jpg,2.75`.

All folders below are inside `data/captures/`, which Git ignores.

## A. One session at a desk (about 2 hours)

| ☐ | What | Minimum | Conditions | Ground truth you write down | Save as | Requirement |
|---|---|---|---|---|---|---|
| ☐ | **Camera calibration**, photo mode | 15 photos *(suggested)* | Whole checkerboard visible and flat; tilt it left, right, up and down; fill different corners of the frame; same zoom and orientation throughout | Measured square size in mm | `checkerboard_photo/*.jpg` | Guide, Milestone 2; projects 7, 8, 12 |
| ☐ | **Camera calibration**, video size | 15 frames *(suggested)* | The same, but as screenshots from a video at the size you film with, because calibration only holds at one pixel size | Same | `checkerboard_video/*.png` | Projects 7, 12 |
| ☐ | **Documents** (project 1) | 30 photos | A4 page on a darker surface; 0, 15, 30 and 45 degrees; 10 or more in poor light or with a shadow | None needed; look at each output and note failures | `p01_document_scanner/*.jpg` | Project 1 data |
| ☐ | **Egyptian coins** (project 4) | 10 photos *(suggested)* | 25 and 50 piastre and 1 pound coins, not touching, on plain paper, phone directly above, a bank-size card in frame with its details covered | `truth.csv`: `file,true_value_egp` | `p04_coin_counter/*.jpg` | Project 4 data |
| ☐ | **Bubble sheets** (project 5) | 10 sheets | Filled by volunteers, no real names; all four corner squares in frame; 2 or 3 sheets with double marks | `answer_key.txt` with 0-based choices, such as `0,2,1,3,0,1,2,3,0,1`; keep each volunteer's marks on paper to check against | `p05_bubble_grader/batch1/*.jpg` | Project 5 data |
| ☐ | **Produce and reference** (project 8) | 10 photos *(suggested)* | One fruit beside a bank-size card on a plain flat surface, whole card visible, phone above | `truth.csv`: `file,true_diameter_mm` (ruler or caliper) | `p08_produce_sizer/*.jpg` | Project 8 data |

## B. One walk around campus on a sunny day (about 2 hours)

| ☐ | What | Minimum | Conditions | Ground truth you write down | Save as | Requirement |
|---|---|---|---|---|---|---|
| ☐ | **Campus panorama** (project 3) | 1 series of 4 photos | Stand still and turn; neighbours overlap by about 40%; lock exposure | None; look for visible seams | `p03_panorama/library/*.jpg` in left-to-right name order | Project 3 data |
| ☐ | **ID- or tag-style cards** (project 9) | 10 photos *(suggested)* | Cards with **invented** text, never a real ID; harsh sun, half shadow and shade; at an angle | `truth.csv`: `file,expected_text` | `p09_id_rectifier/*.jpg` | Project 9 data |
| ☐ | **HDR bracket** (project 10) | 1 scene, 3 exposures | Bright sky with deep shadow; phone fixed; exposure -2, 0, +2 | None | `p10_hdr/gate/1.jpg`, `2.jpg`, `3.jpg`, dark to bright | Project 10 data |
| ☐ | **RAW and JPEG pair** (project 11) | 1 pair | Pro or RAW mode, one press, both files kept | None; the phone's JPEG is the comparison | `p11_isp/shot1.dng` and `p11_isp/shot1.jpg` | Project 11 stretch; Milestone 2 |
| ☐ | **AR markers** (project 12) | 1 clip with 2 or more markers | Tape markers 0, 1 and 2 to walls. Only the first 120 frames are read, so have a marker in view from the start | Write down which marker numbers appear | `p12_ar_guide/walk.mp4` | Project 12 data |
| ☐ | **Court lines** (project 6) | 5 photos *(suggested)* | Futsal or basketball court from the stands, four court corners visible | None; note failures | `p06_court_lines/*.jpg` | Project 6 data |

## C. Fixed-camera clips (about 1 hour)

| ☐ | What | Minimum | Conditions | Ground truth you write down | Save as | Requirement |
|---|---|---|---|---|---|---|
| ☐ | **Vehicles at a junction** (project 16) | 3 clips of up to 20 seconds *(suggested)* | Phone fixed on a footbridge or at a window; vehicles cross the frame from top to bottom or bottom to top | Only the first 600 frames are read (20 s at 30 frames per second); a longer clip is counted but not scored. Count twice by hand every vehicle crossing a line 62% of the way down the frame: `truth.csv`: `file,true_count` | `p16_vehicle_counter/junction1.mp4`, `junction2.mp4`, `junction3.mp4` | Project 16 data |
| ☐ | **Vehicle crops** (project 16) | 200 in total | Cut from your own clip | The folder name is the label | `p16_vehicle_counter/crops/car/`, `bus/`, `truck/`, `motorcycle/` | Project 16 classifier ("a few hundred labeled vehicle crops") |
| ☐ | **Car park** (project 7), optional: a public dataset is allowed and already used | 1 clip of 5 minutes *(suggested)* | From a window, camera fixed, cars arriving or leaving | `bays.txt`: one `x,y,w,h` per bay in pixels, separated by `;` | `p07_parking/carpark.mp4` | Project 7 data |
| ☐ | **Road, day and night** (project 2), optional: public clips are allowed and already used by day | 2 clips of 20 to 60 s *(suggested)* | Phone mounted; a passenger handles it, never the driver | None; note where the lane is lost | `p02_lane_detector/day.mp4`, `night.mp4` | Project 2 data and stretch |

## D. Optional extras

| ☐ | What | Minimum | Save as | Evaluate |
|---|---|---|---|---|
| ☐ | Leaves of a crop in PlantVillage, such as tomato (project 13, "ideally") | 5 photos *(suggested)* | `p13_leaves/*.jpg` | `python -c "from cvkit import registry as r; r.get(13).run(save_model='outputs/leaf.npz'); print(r.get(13).run(model='outputs/leaf.npz', image='data/captures/p13_leaves/leaf1.jpg').summary)"` |
| ☐ | Arabic words written with **separate** letters in dark ink (project 14, "for a realistic demo") | 10 photos *(suggested)* | `p14_handwriting/*.jpg` | No scoring command. The reader fails on joined writing (0.1% of 1,000 real words), so this only shows the demo |
| ☐ | Crowd from a high viewpoint (project 17), a clip you may use, no recognisable faces | 1 clip *(suggested)* | `data/crowd.mp4`, outside the captures folder | `python -c "from cvkit import registry as r; print(r.get(17).run().summary)"` |

## Commands

Calibrate first, so the later projects use it. Use your measured square size.

```bash
python scripts/calibrate_camera.py data/captures/checkerboard_photo --square-mm 25 --out data/captures/calibration_photo.npz
python scripts/calibrate_camera.py data/captures/checkerboard_video --square-mm 25 --out data/captures/calibration_video.npz
pip install rawpy                  # only for the RAW photo
python scripts/captures.py check   # counts against the minimums, unreadable files, duplicates, GPS
python scripts/captures.py run     # scores everything: reports/CAPTURED_RESULTS.md
```

`captures.py run` evaluates every folder in sections A to C, so you can run it after each session. A project whose folder is empty is listed as
missing. Commit the two reports, not the photos.

**Privacy:** no real ID cards, no readable number plates or faces in anything you publish, and ask volunteers first.

## Message for the TA

> Dear Eng. Youmna, I have four short questions about my CSE381 portfolio before I submit.
> 1. Is one GitHub repository with four separately documented milestones acceptable, or do you need four repositories?
> 2. Which topics do Labs 5 to 9 cover? The guide names the panorama, phone calibration and the mini-ISP; which are the other two?
> 3. My camera calibration is currently shown on synthetic checkerboard images. Is that accepted, or must I calibrate my own phone?
> 4. The repository is private. Which GitHub usernames should I invite so that you and Prof. Ghada can open it?
>
> The live demo is at https://static-publish.vercel.app and needs no login.
>
> Thank you.

How to send the invitations is in [`OWNER_SETUP_GUIDE.md`](OWNER_SETUP_GUIDE.md#give-the-instructor-access). Record the answers, with the date, in [`COMPLIANCE.md`](COMPLIANCE.md). Until then the repository claims no approval.
