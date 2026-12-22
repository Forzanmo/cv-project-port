// Tests for the browser versions of projects 1, 4, 5 and 7, on small drawn scenes with known answers.
import assert from "node:assert/strict";
import * as V from "./vision.mjs";

const image = (w, h, rgb) => { const a = new Uint8ClampedArray(w * h * 4); for (let i = 0; i < a.length; i += 4) { a.set(rgb, i); a[i + 3] = 255; } return a; };
const paint = (a, w, h, inside, rgb) => { for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (inside(x, y)) a.set(rgb, 4 * (y * w + x)); };
const disc = (cx, cy, r) => (x, y) => (x - cx) ** 2 + (y - cy) ** 2 <= r * r;
const rect = (x0, y0, x1, y1) => (x, y) => x >= x0 && x < x1 && y >= y0 && y < y1;

// Coins: three sizes, two of them touching; the scale comes from the card.
{
  const w = 840, h = 420, k = 300 / 85.6, a = image(w, h, [225, 225, 225]);
  paint(a, w, h, rect(40, 340, 340, 400), [90, 120, 150]);
  const r = mm => mm / 2 * k;
  paint(a, w, h, disc(120, 120, r(25)), [155, 150, 150]);
  paint(a, w, h, disc(120 + r(25) + r(23), 120, r(23)), [205, 165, 95]);       // touching the first
  paint(a, w, h, disc(500, 200, r(21)), [190, 150, 120]);
  const got = V.countCoins(a, w, h);
  assert.ok(Math.abs(got.pxPerMm - k) < 0.02);
  assert.deepEqual(got.coins.map(c => c.value).sort((x, y) => x - y), [25, 50, 100]);
  assert.equal(got.total, 1.75);
  assert.equal(V.countCoins(image(200, 200, [225, 225, 225]), 200, 200).pxPerMm, null);   // no card, no scale
}

// Homography: maps the corners exactly, inverts, and refuses corners on one line.
{
  const from = [[0, 0], [100, 0], [100, 60], [0, 60]], to = [[12, 9], [90, 20], [84, 70], [5, 55]];
  const H = V.homography(from, to), B = V.homography(to, from);
  from.forEach((p, i) => { const q = V.project(H, ...p); assert.ok(Math.hypot(q[0] - to[i][0], q[1] - to[i][1]) < 1e-6); });
  const [x, y] = V.project(B, ...V.project(H, 33, 21));
  assert.ok(Math.hypot(x - 33, y - 21) < 1e-6);
  assert.equal(V.homography(from, [[0, 0], [1, 1], [2, 2], [3, 3]]), null);
}

// Page finder: corners of a bright tilted page; nothing on a flat image.
{
  const w = 200, h = 160, a = image(w, h, [60, 64, 70]);
  const H = V.homography([[40, 20], [160, 34], [150, 140], [28, 120]], [[0, 0], [1, 0], [1, 1], [0, 1]]);
  paint(a, w, h, (x, y) => { const [u, v] = V.project(H, x, y); return u >= 0 && u <= 1 && v >= 0 && v <= 1; }, [245, 245, 240]);
  const c = V.findPage(V.toGray(a), w, h);
  [[40, 20], [160, 34], [150, 140], [28, 120]].forEach((p, i) => assert.ok(Math.hypot(c[i][0] - p[0], c[i][1] - p[1]) < 4, `corner ${i}: ${c[i]}`));
  assert.equal(V.findPage(new Uint8ClampedArray(w * h).fill(120), w, h), null);
}

// Bubble sheet: right, wrong, blank and double marks, flat and tilted.
for (const angle of [0, 0.15, -0.15]) {
  const { w: sw, h: sh } = V.SHEET, w = 560, h = 660, a = image(w, h, [205, 214, 219]);
  const rot = (x, y) => { const dx = x - sw / 2, dy = y - sh / 2; return [w / 2 + dx * Math.cos(angle) - dy * Math.sin(angle), h / 2 + dx * Math.sin(angle) + dy * Math.cos(angle)]; };
  const back = V.homography([[0, 0], [sw, 0], [sw, sh], [0, sh]].map(p => rot(...p)), [[0, 0], [sw, 0], [sw, sh], [0, sh]]);
  const on = f => (x, y) => { const [u, v] = V.project(back, x, y); return f(u, v); };
  paint(a, w, h, on(rect(0, 0, sw, sh)), [252, 252, 252]);
  for (const [mx, my] of V.markers()) paint(a, w, h, on(rect(mx - 16, my - 16, mx + 16, my + 16)), [20, 20, 20]);
  const fill = (q, c) => paint(a, w, h, on(disc(...V.bubbleAt(q, c), 14)), [35, 35, 35]);
  fill(0, 1); fill(1, 3); fill(3, 0); fill(3, 2);
  const g = V.gradeSheet(V.toGray(a), w, h, [1, 0, 2, 0, 1, 1, 1]);
  assert.deepEqual(g.rows.slice(0, 4).map(r => r.state), ["right", "wrong", "blank", "double"]);
  assert.equal(g.score, 1);
}
assert.equal(V.gradeSheet(new Uint8ClampedArray(100).fill(255), 10, 10, [0]), null);          // no corner squares

// Parking: a drawn car has edges, an empty bay does not; in near darkness the cue is lost.
{
  const w = 200, h = 120, a = image(w, h, [94, 92, 92]);
  paint(a, w, h, rect(20, 30, 70, 100), [190, 80, 70]); paint(a, w, h, rect(28, 40, 62, 60), [30, 30, 35]);
  const bays = [[10, 20, 70, 90], [110, 20, 70, 90]];
  assert.deepEqual(V.readBays(V.toGray(a), w, bays).map(b => b.taken), [true, false]);
  const dark = a.map((v, i) => (i % 4 === 3 ? 255 : v * 0.1));
  assert.deepEqual(V.readBays(V.toGray(dark), w, bays).map(b => b.taken), [false, false]);
}
console.log("Browser vision tests passed");
