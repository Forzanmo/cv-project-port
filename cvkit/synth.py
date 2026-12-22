"""Synthetic scene generators with known ground truth.

Two reasons this module exists, and both matter for the mark:

1. **CI can run all 18 projects with no data checked in.** Every project falls
   back to a generator here, so ``run-all`` is green on a clean clone and the
   scoreboard numbers are reproducible by anyone.
2. **Ground truth is exact.** A synthetic coin scene knows it holds 7 coins worth
   EGP 8.50; a synthetic bubble sheet knows the filled answers. That turns "it
   looks right" into a measured accuracy, which is what the portfolio guide asks
   for and what self-captured photos cannot give without manual labelling.

Real data always wins when it is present: each project prefers a user-supplied
path and only falls back to these. Every generator takes a ``seed``.
"""

from __future__ import annotations

import cv2
import numpy as np

from .viz import bgr

# Egyptian coin denominations, in piastres, with real relative diameters (mm).
EGP_COINS = {25: 21.0, 50: 23.0, 100: 25.0}


def _paper_texture(h: int, w: int, rng, tint=(242, 244, 246)) -> np.ndarray:
    base = np.full((h, w, 3), tint, np.float32)
    grain = rng.normal(0, 3.0, (h, w, 1))
    return np.clip(base + grain, 0, 255).astype(np.uint8)


def _perspective_place(page: np.ndarray, canvas_shape, corners, rng,
                       bg=(70, 72, 78)) -> tuple[np.ndarray, np.ndarray]:
    """Paste ``page`` into a larger scene under the given quad. Returns scene+quad."""
    H, W = canvas_shape
    scene = np.full((H, W, 3), bg, np.uint8)
    scene = np.clip(scene.astype(np.float32) + rng.normal(0, 4, scene.shape), 0, 255).astype(np.uint8)
    h, w = page.shape[:2]
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    M = cv2.getPerspectiveTransform(src, corners.astype(np.float32))
    warped = cv2.warpPerspective(page, M, (W, H))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H))
    scene[mask > 0] = warped[mask > 0]
    return scene, corners.astype(np.float32)


def document_photo(seed: int = 0, size=(720, 960), text_lines: int = 14):
    """A printed page photographed at an angle. Returns ``(scene, true_corners)``."""
    rng = np.random.default_rng(seed)
    page = _paper_texture(560, 400, rng)
    for i in range(text_lines):
        y = 48 + i * 34
        width = int(rng.integers(180, 330))
        cv2.rectangle(page, (40, y), (40 + width, y + 11), (38, 40, 44), -1)
    cv2.rectangle(page, (40, 12), (250, 32), (20, 20, 24), -1)  # title bar
    H, W = size
    jitter = lambda: rng.integers(-45, 45)
    corners = np.array([[120 + jitter(), 90 + jitter()],
                        [W - 130 + jitter(), 140 + jitter()],
                        [W - 160 + jitter(), H - 110 + jitter()],
                        [150 + jitter(), H - 150 + jitter()]], np.float32)
    return _perspective_place(page, size, corners, rng)


# Everything printed on the synthetic card, in reading order. OCR is scored
# against *all* of it: scoring the full OCR output against the title alone made
# a working reader look like an 8%-accurate one.
ID_CARD_TITLE = "PILGRIM ID"
ID_CARD_LINES = ["NAME  A. MOHAMED", "ID    4820 1193", "GROUP C-17", "TENT  MINA 42"]
ID_CARD_MRZ = "<<<4820119382<<EGY<<<<"
ID_CARD_TEXT = " ".join([ID_CARD_TITLE, *ID_CARD_LINES, ID_CARD_MRZ])


def id_card_photo(seed: int = 0, size=(600, 900)):
    """An ID/luggage tag with machine-readable-style text, photographed askew.

    Returns ``(scene, quad, printed_text)`` where ``printed_text`` is every
    character on the card, so an OCR score against it is meaningful.
    """
    rng = np.random.default_rng(seed)
    card = _paper_texture(300, 480, rng, tint=(238, 236, 228))
    cv2.rectangle(card, (0, 0), (479, 44), (120, 95, 60), -1)
    cv2.putText(card, ID_CARD_TITLE, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                (250, 250, 250), 2, cv2.LINE_AA)
    cv2.rectangle(card, (16, 62), (120, 190), (180, 180, 185), -1)  # photo box
    for i, txt in enumerate(ID_CARD_LINES):
        cv2.putText(card, txt, (136, 92 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (30, 30, 35), 2, cv2.LINE_AA)
    cv2.putText(card, ID_CARD_MRZ, (16, 265), cv2.FONT_HERSHEY_SIMPLEX,
                0.62, (25, 25, 30), 2, cv2.LINE_AA)
    H, W = size
    j = lambda: rng.integers(-35, 35)
    corners = np.array([[110 + j(), 120 + j()], [W - 120 + j(), 95 + j()],
                        [W - 140 + j(), H - 150 + j()], [130 + j(), H - 120 + j()]], np.float32)
    scene, quad = _perspective_place(card, size, corners, rng, bg=(96, 104, 112))
    return scene, quad, ID_CARD_TEXT


def bubble_sheet(seed: int = 0, questions: int = 10, choices: int = 4,
                 answer_key=None, photograph: bool = True, blank: bool = False):
    """A filled answer sheet. Returns ``(scene, true_marks, answer_key, corners)``."""
    rng = np.random.default_rng(seed)
    pad, step, r = 70, 56, 17
    h = pad * 2 + questions * step
    w = 420
    sheet = np.full((h, w, 3), 252, np.uint8)
    # four fiducial squares for rectification
    for (cx, cy) in [(26, 26), (w - 26, 26), (w - 26, h - 26), (26, h - 26)]:
        cv2.rectangle(sheet, (cx - 16, cy - 16), (cx + 16, cy + 16), (20, 20, 20), -1)
    key = list(answer_key) if answer_key is not None else list(rng.integers(0, choices, questions))
    marks = list(rng.integers(0, choices, questions))
    marks[0] = key[0]  # guarantee at least one correct answer
    for q in range(questions):
        y = pad + q * step
        cv2.putText(sheet, f"{q + 1:2d}", (34, y + 7), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (40, 40, 40), 2, cv2.LINE_AA)
        for c in range(choices):
            x = 110 + c * 70
            cv2.circle(sheet, (x, y), r, (70, 70, 70), 2)
            if c == marks[q] and not blank:
                cv2.circle(sheet, (x, y), r - 3, (35, 35, 35), -1)
    if not photograph:
        corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
        return sheet, marks, key, corners
    H, W = int(h * 1.35), int(w * 1.6)
    j = lambda: rng.integers(-28, 28)
    corners = np.array([[90 + j(), 70 + j()], [W - 100 + j(), 95 + j()],
                        [W - 120 + j(), H - 80 + j()], [80 + j(), H - 100 + j()]], np.float32)
    scene, quad = _perspective_place(sheet, (H, W), corners, rng, bg=(88, 92, 96))
    return scene, marks, key, quad


def coin_scene(seed: int = 0, size=(640, 840), n_coins: int = 7):
    """Scattered Egyptian coins on a plain background, plus a reference card.

    Returns ``(scene, truth)`` where truth has the per-denomination counts, the
    total value in EGP, and the reference object's pixel width.
    """
    rng = np.random.default_rng(seed)
    H, W = size
    scene = np.full((H, W, 3), 225, np.uint8)
    scene = np.clip(scene.astype(np.float32) + rng.normal(0, 3, scene.shape), 0, 255).astype(np.uint8)

    # reference: an 85.6 mm bank card along the bottom
    ref_px = 300
    cv2.rectangle(scene, (40, H - 110), (40 + ref_px, H - 50), (150, 120, 90), -1)
    px_per_mm = ref_px / 85.6

    placed, counts = [], {25: 0, 50: 0, 100: 0}
    denoms = list(EGP_COINS)
    tries = 0
    while len(placed) < n_coins and tries < 500:
        tries += 1
        d = int(rng.choice(denoms))
        rad = int(EGP_COINS[d] / 2 * px_per_mm)
        x = int(rng.integers(rad + 20, W - rad - 20))
        y = int(rng.integers(rad + 20, H - rad - 160))
        if any((x - px) ** 2 + (y - py) ** 2 < (rad + pr + 14) ** 2 for px, py, pr in placed):
            continue
        tone = {25: (120, 150, 190), 50: (95, 165, 205), 100: (150, 150, 155)}[d]
        cv2.circle(scene, (x, y), rad, tone, -1)
        cv2.circle(scene, (x, y), rad, tuple(int(c * 0.6) for c in tone), 3)
        cv2.circle(scene, (x, y), int(rad * 0.62), tuple(int(c * 0.85) for c in tone), 2)
        placed.append((x, y, rad))
        counts[d] += 1
    truth = {"counts": counts, "n_coins": len(placed), "reference_px": ref_px,
             "reference_mm": 85.6,
             "total_egp": round(sum(k * v for k, v in counts.items()) / 100.0, 2)}
    return scene, truth


def road_frames(n: int = 24, size=(540, 960), seed: int = 0, night: bool = False):
    """A dashcam-style clip with straight lane markings and a known lane centre."""
    rng = np.random.default_rng(seed)
    H, W = size
    horizon = int(H * 0.42)
    frames, centres = [], []
    for t in range(n):
        sky = (60, 50, 45) if night else (200, 175, 140)
        img = np.full((H, W, 3), sky, np.uint8)
        cv2.rectangle(img, (0, horizon), (W, H), (66, 66, 70), -1)
        drift = 46 * np.sin(2 * np.pi * t / max(n, 1))
        cx = W / 2 + drift
        left_b, right_b = cx - W * 0.42, cx + W * 0.42
        apex = (int(cx), horizon)
        cv2.line(img, (int(left_b), H), apex, (236, 236, 236), 7, cv2.LINE_AA)
        for seg in range(7):  # dashed centre line
            y0 = H - seg * (H - horizon) / 7
            y1 = y0 - (H - horizon) / 14
            f0, f1 = (H - y0) / (H - horizon), (H - y1) / (H - horizon)
            x0 = right_b + (apex[0] - right_b) * f0
            x1 = right_b + (apex[0] - right_b) * f1
            cv2.line(img, (int(x0), int(y0)), (int(x1), int(y1)), (210, 210, 215), 7, cv2.LINE_AA)
        cv2.rectangle(img, (int(cx) - 55, horizon + 30), (int(cx) + 55, horizon + 95),
                      (40, 40, 48), -1)  # a car ahead
        img = np.clip(img.astype(np.float32) + rng.normal(0, 3.5, img.shape), 0, 255).astype(np.uint8)
        if night:
            img = (img.astype(np.float32) * 0.45).astype(np.uint8)
        frames.append(img)
        centres.append(float(cx))
    return frames, centres


def panorama_set(n: int = 3, seed: int = 0, overlap: float = 0.4, size=(420, 520)):
    """N overlapping views of one synthetic 'landmark' wall. Known crop offsets."""
    rng = np.random.default_rng(seed)
    h, w = size
    full_w = int(w * (1 + (n - 1) * (1 - overlap)))
    wide = np.zeros((h, full_w, 3), np.uint8)
    wide[:] = (150, 165, 185)
    cv2.rectangle(wide, (0, int(h * 0.55)), (full_w, h), (120, 130, 140), -1)
    for i in range(26):  # buildings and windows give plenty of corners
        x = int(rng.integers(0, full_w - 70))
        bh = int(rng.integers(70, int(h * 0.5)))
        bw = int(rng.integers(45, 95))
        tone = tuple(int(c) for c in rng.integers(70, 190, 3))
        cv2.rectangle(wide, (x, int(h * 0.55) - bh), (x + bw, int(h * 0.55)), tone, -1)
        for wy in range(int(h * 0.55) - bh + 12, int(h * 0.55) - 10, 22):
            for wx in range(x + 8, x + bw - 10, 20):
                cv2.rectangle(wide, (wx, wy), (wx + 9, wy + 11), (245, 230, 180), -1)
    step = int((full_w - w) / max(n - 1, 1))
    views, offsets = [], []
    for i in range(n):
        x0 = i * step
        view = wide[:, x0:x0 + w].copy()
        view = np.clip(view.astype(np.float32) + rng.normal(0, 2.5, view.shape), 0, 255).astype(np.uint8)
        views.append(view)
        offsets.append(x0)
    return views, offsets, wide


def court_photo(seed: int = 0, size=(560, 880)):
    """A futsal court seen from the stands, with the true corner quad."""
    rng = np.random.default_rng(seed)
    H, W = size
    img = np.full((H, W, 3), (62, 92, 58), np.uint8)
    corners = np.array([[W * 0.16, H * 0.38], [W * 0.84, H * 0.38],
                        [W * 0.97, H * 0.93], [W * 0.03, H * 0.93]], np.float32)
    cv2.fillPoly(img, [corners.astype(np.int32)], (48, 78, 150))
    cv2.polylines(img, [corners.astype(np.int32)], True, (245, 245, 245), 4, cv2.LINE_AA)
    mid_top = (corners[0] + corners[1]) / 2
    mid_bot = (corners[2] + corners[3]) / 2
    cv2.line(img, tuple(mid_top.astype(int)), tuple(mid_bot.astype(int)),
             (245, 245, 245), 4, cv2.LINE_AA)
    cv2.circle(img, tuple(((mid_top + mid_bot) / 2).astype(int)), 58, (245, 245, 245), 4, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (W, int(H * 0.36)), (54, 54, 60), -1)  # stands
    img = np.clip(img.astype(np.float32) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    player = (int(W * 0.42), int(H * 0.72))
    cv2.circle(img, player, 9, (40, 220, 240), -1)
    return img, corners, player


def parking_clip(n: int = 30, bays: int = 8, seed: int = 0, size=(420, 860)):
    """Fixed-camera car park. Returns ``(frames, bay_boxes, occupancy_truth)``."""
    rng = np.random.default_rng(seed)
    H, W = size
    bay_w = W // bays
    boxes = [(i * bay_w + 6, int(H * 0.35), bay_w - 12, int(H * 0.5)) for i in range(bays)]
    occupied = rng.random(bays) < 0.55
    schedule = {}
    for i in range(bays):  # a couple of bays change state mid-clip
        if rng.random() < 0.25:
            schedule[i] = int(rng.integers(n // 3, 2 * n // 3))
    frames, truth = [], []
    for t in range(n):
        img = np.full((H, W, 3), (92, 92, 96), np.uint8)
        cv2.rectangle(img, (0, 0), (W, int(H * 0.33)), (120, 118, 112), -1)
        state = occupied.copy()
        for i, t0 in schedule.items():
            if t >= t0:
                state[i] = ~occupied[i]
        for i, (x, y, w, h) in enumerate(boxes):
            cv2.rectangle(img, (x - 6, y), (x + w + 6, y + h), (225, 225, 225), 2)
            if state[i]:
                tone = tuple(int(c) for c in rng.integers(40, 200, 3))
                cv2.rectangle(img, (x + 4, y + 14), (x + w - 4, y + h - 14), tone, -1)
                cv2.rectangle(img, (x + 12, y + 26), (x + w - 12, y + 60), (30, 30, 35), -1)
        img = np.clip(img.astype(np.float32) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
        frames.append(img)
        truth.append(state.copy())
    return frames, boxes, truth


def produce_photo(seed: int = 0, size=(560, 720), diameter_mm: float = 62.0):
    """Fruit on a plane next to an 85.6 mm reference card. Truth = diameter_mm."""
    rng = np.random.default_rng(seed)
    H, W = size
    img = np.full((H, W, 3), (236, 236, 232), np.uint8)
    ref_px = 300
    # An ID-1 card (85.6 x 53.98 mm, the size of a bank or student card), drawn at
    # its true aspect ratio so the sizer's shape check sees a real card outline.
    card_h = int(round(ref_px * 53.98 / 85.6))
    cv2.rectangle(img, (W - ref_px - 20, H - card_h - 30), (W - 20, H - 30), (140, 110, 80), -1)
    px_per_mm = ref_px / 85.6
    radius = int(diameter_mm / 2 * px_per_mm)
    centre = (int(W * 0.38), int(H * 0.45))
    cv2.circle(img, centre, radius, (48, 60, 195), -1)
    cv2.circle(img, centre, radius, (30, 40, 150), 3)
    cv2.ellipse(img, (centre[0] - radius // 3, centre[1] - radius // 3),
                (radius // 4, radius // 6), 25, 0, 360, (150, 160, 240), -1)  # highlight
    cv2.line(img, (centre[0], centre[1] - radius), (centre[0] + 6, centre[1] - radius - 22),
             (40, 110, 60), 5)
    img = np.clip(img.astype(np.float32) + rng.normal(0, 2.5, img.shape), 0, 255).astype(np.uint8)
    return img, {"diameter_mm": diameter_mm, "reference_px": ref_px, "reference_mm": 85.6}


def aruco_scene(n_markers: int = 2, seed: int = 0, size=(620, 900), marker_mm: float = 60.0):
    """Printed ArUco markers on a wall. Returns ``(frames, ids, marker_mm)``."""
    rng = np.random.default_rng(seed)
    H, W = size
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    ids = list(range(n_markers))
    frames = []
    for t in range(12):
        img = np.full((H, W, 3), (118, 122, 126), np.uint8)
        cv2.rectangle(img, (0, int(H * 0.8)), (W, H), (90, 94, 98), -1)
        for k, mid in enumerate(ids):
            side = 150
            tag = cv2.aruco.generateImageMarker(dic, mid, side)
            tag = cv2.cvtColor(tag, cv2.COLOR_GRAY2BGR)
            tag = cv2.copyMakeBorder(tag, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            s = tag.shape[0]
            # slow orbit so pose changes across the clip
            ang = 0.25 * np.sin(2 * np.pi * t / 12)
            src = np.array([[0, 0], [s, 0], [s, s], [0, s]], np.float32)
            cx = W * (0.3 + 0.4 * k) + 30 * np.sin(2 * np.pi * t / 12)
            cy = H * 0.45
            dst = np.array([[cx - s / 2, cy - s / 2 + 26 * ang],
                            [cx + s / 2, cy - s / 2 - 26 * ang],
                            [cx + s / 2, cy + s / 2 + 18 * ang],
                            [cx - s / 2, cy + s / 2 - 18 * ang]], np.float32)
            M = cv2.getPerspectiveTransform(src, dst)
            warped = cv2.warpPerspective(tag, M, (W, H))
            mask = cv2.warpPerspective(np.full((s, s), 255, np.uint8), M, (W, H))
            img[mask > 0] = warped[mask > 0]
        img = np.clip(img.astype(np.float32) + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
        frames.append(img)
    return frames, ids, marker_mm


def traffic_clip(n: int = 40, seed: int = 0, size=(440, 820)):
    """A junction seen from a fixed camera. Returns ``(frames, truth)``.

    Vehicles cross a counting line at known frames with known classes, so the
    counter and the classifier both have ground truth.
    """
    rng = np.random.default_rng(seed)
    H, W = size
    line_y = int(H * 0.62)
    classes = ["car", "bus", "truck", "motorcycle"]
    sizes = {"car": (74, 40), "bus": (120, 54), "truck": (104, 50), "motorcycle": (34, 22)}
    vehicles = []
    for _ in range(7):
        cls = classes[int(rng.integers(0, 4))]
        vehicles.append({"cls": cls, "lane": float(rng.integers(60, W - 140)),
                         "start": float(rng.integers(-120, 40)),
                         "speed": float(rng.uniform(7.5, 13.0))})
    frames, crossings, boxes = [], [], []
    for t in range(n):
        img = np.full((H, W, 3), (104, 104, 108), np.uint8)
        cv2.rectangle(img, (0, 0), (W, int(H * 0.22)), (86, 110, 84), -1)
        cv2.line(img, (0, line_y), (W, line_y), (70, 220, 230), 2)
        for v in vehicles:
            y = v["start"] + v["speed"] * t
            prev = v["start"] + v["speed"] * (t - 1)
            vw, vh = sizes[v["cls"]]
            if prev < line_y <= y:
                crossings.append({"frame": t, "class": v["cls"]})
            if -vh < y < H:
                tone = {"car": (180, 90, 70), "bus": (60, 170, 220), "truck": (90, 90, 95),
                        "motorcycle": (70, 200, 110)}[v["cls"]]
                x = int(v["lane"])
                boxes.append({"frame": t, "box": (x, int(y), vw, vh), "class": v["cls"]})
                cv2.rectangle(img, (x, int(y)), (x + vw, int(y) + vh), tone, -1)
                cv2.rectangle(img, (x + 8, int(y) + 6), (x + vw - 8, int(y) + vh // 2),
                              (30, 32, 38), -1)
        img = np.clip(img.astype(np.float32) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
        frames.append(img)
    counts: dict[str, int] = {}
    for c in crossings:
        counts[c["class"]] = counts.get(c["class"], 0) + 1
    return frames, {"crossings": crossings, "counts": counts, "total": len(crossings),
                    "line_y": line_y, "boxes": boxes}


def overhead_traffic_clip(n: int = 200, seed: int = 0, size=(432, 768)):
    """Elongated vehicles seen from above, moving both ways. Returns ``(frames, truth)``.

    ``traffic_clip`` draws each vehicle as one solid block, so background subtraction
    never cuts it up. Here a vehicle is a coloured body with road-dark glass across
    it, longer than the subtractor's memory takes to forget, and the camera's
    exposure drops when a bright vehicle fills the view. Those are the conditions
    that make one vehicle look like several. ``truth`` holds the crossings of the
    mid-line of each vehicle over ``line_y`` in either direction.
    """
    rng = np.random.default_rng(seed)
    H, W = size
    line_y = int(H * 0.62)
    base = np.full((H, W, 3), (72, 70, 70), np.float32)
    base += cv2.GaussianBlur(rng.normal(0, 14, (H, W, 1)).astype(np.float32), (0, 0), 2)[..., None]
    vehicles = []
    for lane in range(3):
        direction = 1 if rng.random() < 0.5 else -1
        t = float(rng.integers(20, 70))
        speed = float(rng.uniform(8, 15))           # one speed per lane: no overtaking
        while t < n - 20:
            width = float(rng.uniform(88, 118))
            length = width * float(rng.uniform(2.0, 2.6))
            tone = rng.uniform(45, 235, 3) if rng.random() < 0.4 else np.repeat(rng.uniform(60, 235), 3)
            vehicles.append({"x": 40 + lane * 245 + float(rng.uniform(0, 60)), "t0": t, "dir": direction,
                             "speed": speed, "w": width, "l": length, "tone": tone,
                             # panel shading along the body: bonnet, roof and boot reflect differently
                             "shade": cv2.GaussianBlur(rng.normal(0, 1, (int(length) + 1, 1)), (0, 0), length / 14)})
            # headway of at least one more vehicle length
            t += length * float(rng.uniform(2.0, 6.0)) / speed
    frames, crossings = [], []
    for t in range(n):
        img = base.copy()
        bright = 0.0
        for v in vehicles:
            travelled = v["speed"] * (t - v["t0"])
            if travelled < 0 or travelled > H + v["l"]:
                continue
            mid = travelled - v["l"] / 2
            prev = mid - v["speed"]
            if v["dir"] < 0:
                mid, prev = H - mid, H - prev
            if (prev < line_y <= mid) or (prev >= line_y > mid):
                crossings.append({"frame": t, "direction": "down" if v["dir"] > 0 else "up"})
            y0 = int(mid - v["l"] / 2)
            x0, x1 = int(v["x"]), int(v["x"] + v["w"])

            def band(a, b, inset, colour):
                p, q = y0 + int(a * v["l"]), y0 + int(b * v["l"])
                if q > 0 and p < H:
                    img[max(p, 0):max(q, 0), x0 + inset:x1 - inset] = colour

            glass = (62, 58, 56)
            front, rear = ((0.62, 0.76), (0.10, 0.22)) if v["dir"] > 0 else ((0.24, 0.38), (0.78, 0.90))
            shade = v["shade"] / max(float(np.abs(v["shade"]).max()), 1e-6) * 45
            top, bottom = max(y0, 0), min(y0 + len(shade), H)
            if bottom > top:
                img[top:bottom, x0:x1] = np.asarray(v["tone"]) + shade[top - y0:bottom - y0, :, None]
            band(*front, 1, glass)
            band(*rear, 1, glass)
            shown = max(0, min(H, y0 + int(v["l"])) - max(0, y0))
            bright += shown * v["w"] / (H * W) * max(float(np.mean(v["tone"])) - 100, 0) / 135
        img *= 1 - 0.9 * min(bright, 0.4)
        img += 2.5 * rng.standard_normal(img.shape, dtype=np.float32)
        frames.append(np.clip(img, 0, 255).astype(np.uint8))
    return frames, {"crossings": crossings, "total": len(crossings), "line_y": line_y}


def crowd_scene(n_people: int = 140, seed: int = 0, size=(520, 760)):
    """Elevated view of a crowd with a known head count and head positions."""
    rng = np.random.default_rng(seed)
    H, W = size
    img = np.full((H, W, 3), (128, 126, 120), np.uint8)
    cv2.rectangle(img, (0, 0), (W, int(H * 0.14)), (96, 94, 90), -1)
    # cluster the crowd so density actually varies across the frame
    k = 3
    centres = rng.uniform([0.15 * W, 0.25 * H], [0.85 * W, 0.9 * H], size=(k, 2))
    heads = []
    for i in range(n_people):
        c = centres[i % k]
        x = int(np.clip(rng.normal(c[0], W * 0.11), 8, W - 8))
        y = int(np.clip(rng.normal(c[1], H * 0.11), int(H * 0.16), H - 8))
        r = max(3, int(5 - 2 * (1 - y / H)))
        cv2.circle(img, (x, y), r + 3, (54, 52, 58), -1)          # shoulders
        cv2.circle(img, (x, y - r), r, tuple(int(v) for v in rng.integers(40, 90, 3)), -1)
        heads.append((x, y))
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = np.clip(img.astype(np.float32) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    return img, {"count": n_people, "heads": heads}


def leaf_photo(healthy: bool = True, seed: int = 0, size=(320, 320)):
    """A leaf with or without disease lesions -- the classical-baseline fallback."""
    rng = np.random.default_rng(seed)
    H, W = size
    img = np.full((H, W, 3), (210, 210, 205), np.uint8)
    axes = (int(W * 0.34), int(H * 0.42))
    tone = (60, 150, 70) if healthy else (55, 130, 80)
    cv2.ellipse(img, (W // 2, H // 2), axes, int(rng.integers(-18, 18)), 0, 360, tone, -1)
    cv2.line(img, (W // 2, H // 2 - axes[1]), (W // 2, H // 2 + axes[1]), (70, 165, 85), 3)
    if not healthy:
        for _ in range(int(rng.integers(6, 14))):
            x = int(rng.normal(W / 2, W * 0.14))
            y = int(rng.normal(H / 2, H * 0.18))
            r = int(rng.integers(5, 16))
            cv2.circle(img, (x, y), r, (38, 78, 128), -1)        # brown lesion
            cv2.circle(img, (x, y), max(r - 4, 2), (30, 60, 100), -1)
    return np.clip(img.astype(np.float32) + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)


def glyph_image(label: int, seed: int = 0, size=(48, 48), n_classes: int = 10):
    """A synthetic 'character' glyph: distinct per class, noisy per sample.

    Stands in for AHCD when the dataset is absent. Not Arabic script -- it is a
    deliberately simple stand-in so the pipeline is testable; the README says so.
    """
    rng = np.random.default_rng(seed * 1000 + label)
    H, W = size
    img = np.full((H, W), 245, np.uint8)
    cx, cy = W // 2 + int(rng.integers(-3, 3)), H // 2 + int(rng.integers(-3, 3))
    strokes = 2 + label % 4
    ang0 = (label * 37) % 180
    for s in range(strokes):
        ang = np.deg2rad(ang0 + s * (180 / strokes) + rng.integers(-8, 8))
        L = int(W * 0.34)
        p1 = (int(cx - L * np.cos(ang)), int(cy - L * np.sin(ang)))
        p2 = (int(cx + L * np.cos(ang)), int(cy + L * np.sin(ang)))
        cv2.line(img, p1, p2, 30, 3, cv2.LINE_AA)
    if label % 3 == 0:
        cv2.circle(img, (cx, cy + H // 4), 4, 30, -1)            # a 'dot' diacritic
    if label % 5 == 0:
        cv2.ellipse(img, (cx, cy), (W // 5, H // 6), ang0, 0, 300, 30, 2)
    return np.clip(img.astype(np.float32) + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)


def face_patch(fake: bool = False, seed: int = 0, size=(96, 96)):
    """A face-like patch; 'fake' ones carry blend-boundary and frequency artefacts.

    Stand-in for the deepfake dataset, so CI is green without it. The artefacts
    are the same family a real detector keys on (seam + high-frequency residue),
    which is why a classifier trained on these transfers in kind, not in degree.
    """
    rng = np.random.default_rng(seed * 7919 + int(fake))
    H, W = size
    skin = np.array([150, 175, 205], np.float32) + rng.normal(0, 9, 3)
    img = np.full((H, W, 3), skin, np.float32)
    cv2.ellipse(img, (W // 2, H // 2), (int(W * 0.33), int(H * 0.42)), 0, 0, 360,
                tuple(float(c) for c in skin * 0.93), -1)
    for ex in (-1, 1):
        cv2.circle(img, (W // 2 + ex * W // 7, H // 2 - H // 9), max(2, W // 18),
                   (60, 60, 70), -1)
    cv2.ellipse(img, (W // 2, H // 2 + H // 5), (W // 9, H // 22), 0, 0, 180, (90, 90, 140), 2)
    img += rng.normal(0, 3.0, img.shape)
    if fake:
        # 1) a visible blend seam where the swapped region was composited
        y0 = int(H * 0.30)
        img[y0:y0 + 2, int(W * 0.22):int(W * 0.78)] *= 0.90
        # 2) the inner region is smoothed then sharpened: a frequency fingerprint
        box = (slice(y0, int(H * 0.82)), slice(int(W * 0.22), int(W * 0.78)))
        patch = cv2.GaussianBlur(img[box], (0, 0), 1.6)
        img[box] = patch * 1.08
        # 3) faint checkerboard from transposed-convolution upsampling
        yy, xx = np.mgrid[0:H, 0:W]
        img += (((xx + yy) % 2) * 2.2 - 1.1)[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def xray_patch(abnormal: bool = False, seed: int = 0, size=(96, 96), severity: float = 1.0):
    """A chest-X-ray-like patch; 'abnormal' ones carry a hazy opacity."""
    rng = np.random.default_rng(seed * 104729 + int(abnormal))
    H, W = size
    img = np.full((H, W), 40.0, np.float32)
    cv2.ellipse(img, (W // 2, int(H * 0.55)), (int(W * 0.40), int(H * 0.42)), 0, 0, 360, 95, -1)
    for side in (-1, 1):  # lung fields are darker than the mediastinum
        cv2.ellipse(img, (W // 2 + side * int(W * 0.17), int(H * 0.55)),
                    (int(W * 0.13), int(H * 0.30)), 0, 0, 360, 55, -1)
    for i in range(6):    # ribs
        cv2.ellipse(img, (W // 2, int(H * (0.3 + i * 0.09))), (int(W * 0.33), int(H * 0.07)),
                    0, 180, 360, 115, 1)
    if abnormal:
        x = W // 2 + int(rng.choice([-1, 1]) * W * 0.17)
        y = int(H * rng.uniform(0.45, 0.7))
        blob = np.zeros((H, W), np.float32)
        cv2.circle(blob, (x, y), int(W * 0.13), 60 * severity, -1)
        img += cv2.GaussianBlur(blob, (0, 0), W * 0.06)
    img += rng.normal(0, 4.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)
