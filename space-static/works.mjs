// The gallery wall and the works a visitor can operate: coins (4), page scanner (1), answer sheet (5), car park (7).
import * as V from "./vision.mjs";

const $ = id => document.getElementById(id);
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const INK = "#10284a", GOOD = "#1f9d5b", BAD = "#d3344a", YELLOW = "#f3c43c";
const context = c => c.getContext("2d", { willReadFrequently: true });
const pointer = (canvas, e) => {
  const b = canvas.getBoundingClientRect();
  return [(e.clientX - b.left) * canvas.width / b.width, (e.clientY - b.top) * canvas.height / b.height];
};
/** Run `fn` at most once per frame, however often it is asked for. */
const perFrame = fn => { let id = 0; return () => { id ||= requestAnimationFrame(() => { id = 0; fn(); }); }; };
/** Say a result in a status line only when it settles, so screen readers are not flooded while dragging. */
const settle = (el, ms = 250) => { let t; return text => { clearTimeout(t); t = setTimeout(() => { if (el.textContent !== text) el.textContent = text; }, ms); }; };

/* ---- 4: coins ---- */
const TONE = { 25: ["#be9678", "#8f6f58"], 50: ["#cda55f", "#9b7a41"], 100: ["#9b9696", "#6d6969"] };
const START = [[230, 130, 100], [420, 210, 50], [585, 120, 25], [150, 300, 25], [660, 330, 100]];

function coinTable(canvas, status) {
  const W = canvas.width = 840, H = canvas.height = 560, k = 300 / V.CARD_MM, g = context(canvas), say = settle(status);
  let coins = START.map(([x, y, v]) => ({ x, y, v })), held = null, grip = [0, 0];
  const radius = v => V.COIN_MM[v] / 2 * k;
  const keep = c => { const r = radius(c.v) + 4; c.x = Math.min(W - r, Math.max(r, c.x)); c.y = Math.min(H - 118 - r, Math.max(r, c.y)); };

  function draw() {
    g.fillStyle = "#e4e4e4"; g.fillRect(0, 0, W, H);
    g.fillStyle = "#5a7896"; g.fillRect(40, H - 96, 300, 60);
    for (const c of coins) {
      const r = radius(c.v), [face, edge] = TONE[c.v];
      g.beginPath(); g.arc(c.x, c.y, r, 0, 7); g.fillStyle = edge; g.fill();
      g.beginPath(); g.arc(c.x, c.y, r - 4, 0, 7); g.fillStyle = face; g.fill();
      g.beginPath(); g.arc(c.x, c.y, r * 0.62, 0, 7); g.strokeStyle = edge; g.lineWidth = 2; g.stroke();
    }
    // Read the pixels back before drawing any marks: the counter sees only the picture.
    const seen = V.countCoins(g.getImageData(0, 0, W, H).data, W, H);
    g.font = "700 22px Cairo, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
    for (const c of seen.coins) {
      g.beginPath(); g.arc(c.x, c.y, c.r + 5, 0, 7); g.strokeStyle = c.value ? GOOD : BAD; g.lineWidth = 6; g.stroke();
      g.fillStyle = "#111"; g.fillText(c.value ? (c.value / 100).toFixed(2) : "?", c.x, c.y + 1);
    }
    const truth = coins.reduce((s, c) => s + c.v, 0) / 100, right = seen.coins.length === coins.length && seen.total === truth;
    say(`${seen.coins.length} ${seen.coins.length === 1 ? "coin" : "coins"}, EGP ${seen.total.toFixed(2)}${right ? "" : `. Wrong: there are ${coins.length}, worth EGP ${truth.toFixed(2)}`}`);
  }
  const redraw = perFrame(draw);
  const under = ([x, y]) => coins.findLast(c => Math.hypot(c.x - x, c.y - y) <= radius(c.v) + 8);
  canvas.addEventListener("pointerdown", e => {
    const p = pointer(canvas, e), c = under(p);
    if (!c) return;
    held = c; grip = [p[0] - c.x, p[1] - c.y]; canvas.setPointerCapture(e.pointerId); e.preventDefault();
    coins = [...coins.filter(o => o !== c), c]; canvas.classList.add("holding");
  });
  canvas.addEventListener("pointermove", e => {
    const p = pointer(canvas, e);
    if (!held) { canvas.style.cursor = under(p) ? "grab" : ""; return; }
    held.x = p[0] - grip[0]; held.y = p[1] - grip[1]; keep(held); redraw();
  });
  for (const type of ["pointerup", "pointercancel"]) canvas.addEventListener(type, () => { held = null; canvas.classList.remove("holding"); });
  // Touching a coin moves it; touching the table still scrolls the page.
  canvas.addEventListener("touchstart", e => { if (under(pointer(canvas, e.touches[0]))) e.preventDefault(); }, { passive: false });

  function place(v) {
    for (let tries = 0; tries < 400; tries++) {
      const c = { v, x: 40 + Math.random() * (W - 80), y: 40 + Math.random() * (H - 210) };
      keep(c);
      if (coins.every(o => Math.hypot(o.x - c.x, o.y - c.y) > radius(o.v) + radius(v) + 12)) { coins.push(c); redraw(); return true; }
    }
    return false;
  }
  const api = {
    add(v) { if (coins.length >= 14 || !place(v)) say("The table is full. Remove a coin first."); },
    undo() { coins.pop(); redraw(); },
    shuffle() { const all = coins.map(c => c.v); coins = []; all.forEach(place); redraw(); },
  };
  draw();
  return api;
}

function setUpCoins() {
  coinTable($("wall-coins"), $("wall-coins-status"));
  const table = coinTable($("coins"), $("coins-status"));
  document.querySelectorAll("[data-coin]").forEach(b => b.addEventListener("click", () => table.add(+b.dataset.coin)));
  $("coins-undo").addEventListener("click", table.undo);
  $("coins-shuffle").addEventListener("click", table.shuffle);
}

/* ---- 1: page scanner ---- */
const NOTES = ["Lab notes: seeing a page", "A camera held at an angle turns", "a rectangle into a slanted shape.", "Four corners are enough to undo it:",
  "they give eight equations, and a", "homography has eight unknowns.", "", "1. Find the bright page.", "2. Take its four corners.", "3. Map them to a rectangle.", "4. Compare each pixel with its", "    neighbours to get clean ink."];

function flatPage() {
  const c = document.createElement("canvas"); c.width = 420; c.height = 560;
  const g = context(c); g.fillStyle = "#f7f6f2"; g.fillRect(0, 0, 420, 560); g.fillStyle = "#22262e";
  NOTES.forEach((line, i) => { g.font = i ? "500 21px Cairo, sans-serif" : "700 27px Cairo, sans-serif"; g.fillText(line, 38, 66 + i * 39); });
  return g.getImageData(0, 0, 420, 560);
}

function setUpScanner() {
  const input = $("scan-in"), output = $("scan-out"), gi = context(input), go = context(output), stage = $("scan-stage"), say = settle($("scan-status"));
  let photo = null, corners = [];
  const names = ["Top left", "Top right", "Bottom right", "Bottom left"];
  const handles = names.map((name, i) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "handle"; b.setAttribute("aria-label", `${name} corner. Move with the arrow keys.`);
    b.addEventListener("pointerdown", e => { b.setPointerCapture(e.pointerId); b.dataset.held = ""; });
    b.addEventListener("pointermove", e => { if ("held" in b.dataset) move(i, pointer(input, e)); });
    for (const t of ["pointerup", "pointercancel"]) b.addEventListener(t, () => delete b.dataset.held);
    b.addEventListener("keydown", e => {
      const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
      if (!d) return;
      e.preventDefault(); const s = e.shiftKey ? 20 : 4; move(i, [corners[i][0] + d[0] * s, corners[i][1] + d[1] * s]);
    });
    stage.append(b);
    return b;
  });
  function move(i, [x, y]) {
    corners[i] = [Math.min(input.width - 2, Math.max(0, x)), Math.min(input.height - 2, Math.max(0, y))];
    say("Corner moved. The page beside it is redrawn from your four corners."); redraw();
  }
  function draw() {
    if (!photo) return;
    gi.putImageData(photo, 0, 0);
    gi.beginPath(); corners.forEach(([x, y], i) => (i ? gi.lineTo(x, y) : gi.moveTo(x, y))); gi.closePath();
    gi.lineWidth = Math.max(3, input.width / 160); gi.strokeStyle = YELLOW; gi.stroke();
    handles.forEach((b, i) => { b.style.left = `${100 * corners[i][0] / input.width}%`; b.style.top = `${100 * corners[i][1] / input.height}%`; });
    const [w, h] = V.pageSize(corners), H = V.homography([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], corners);
    if (!H) { say("Those corners lie on one line. Move one of them."); return; }
    let px = V.warp(photo.data, photo.width, photo.height, H, new Uint8ClampedArray(w * h * 4).fill(255), w, h);
    if ($("scan-bw").checked) {
      px = V.scanLook(px, w, h);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {       // the page's own edge is not ink
        if (x < 7 || y < 7 || x >= w - 7 || y >= h - 7) px.fill(255, 4 * (y * w + x), 4 * (y * w + x) + 4);
      }
    }
    output.width = w; output.height = h; go.putImageData(new ImageData(px, w, h), 0, 0);
  }
  const redraw = perFrame(draw);
  function find(quiet) {
    const got = photo && V.findPage(V.toGray(photo.data), photo.width, photo.height);
    corners = got ?? [[0.15, 0.12], [0.85, 0.12], [0.85, 0.88], [0.15, 0.88]].map(([x, y]) => [x * input.width, y * input.height]);
    say(got ? (quiet ? "Corners found. Drag one to see why they matter." : "Corners found.") : "No clear page found. Drag the four corners onto it yourself.");
    draw();
  }
  function newPage() {
    const page = flatPage(), w = input.width = 480, h = input.height = 600, j = n => (Math.random() - 0.5) * n;
    const quad = [[95 + j(80), 70 + j(60)], [385 + j(80), 80 + j(80)], [400 + j(70), 520 + j(70)], [75 + j(70), 530 + j(60)]];
    const px = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < px.length; i += 4) { const n = 6 * Math.random(); px[i] = 78 + n; px[i + 1] = 64 + n; px[i + 2] = 56 + n; px[i + 3] = 255; }
    V.warp(page.data, 420, 560, V.homography(quad, [[0, 0], [419, 0], [419, 559], [0, 559]]), px, w, h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {                      // a soft shadow across one side
      const s = 1 - 0.3 * Math.max(0, Math.min(1, (x + y * 0.4 - 330) / 200)), i = 4 * (y * w + x);
      px[i] *= s; px[i + 1] *= s; px[i + 2] *= s;
    }
    photo = new ImageData(px, w, h); find(true);
  }
  $("scan-new").addEventListener("click", newPage);
  $("scan-find").addEventListener("click", () => find(false));
  $("scan-bw").addEventListener("change", draw);
  $("scan-file").addEventListener("change", async e => {
    const file = e.target.files[0]; e.target.value = "";
    if (!file) return;
    try {
      const bmp = await createImageBitmap(file), s = Math.min(1, 900 / Math.max(bmp.width, bmp.height));
      input.width = Math.max(8, Math.round(bmp.width * s)); input.height = Math.max(8, Math.round(bmp.height * s));
      gi.drawImage(bmp, 0, 0, input.width, input.height); bmp.close();
      photo = gi.getImageData(0, 0, input.width, input.height); find(false);
    } catch { say("That file could not be opened as a picture. Choose a JPEG, PNG or WebP."); }
  });
  newPage();
}

/* ---- 5: answer sheet ---- */
const KEY = [1, 0, 3, 2, 1, 3, 0], LETTERS = "ABCD";

function setUpSheet() {
  const S = V.SHEET, canvas = $("sheet"), W = canvas.width = 540, H = canvas.height = 640, g = context(canvas), say = settle($("sheet-status"));
  let filled = new Set(["0-1", "1-2", "2-3", "4-1", "4-3"]);
  const place = () => {
    const a = $("tilt").value * Math.PI / 180;
    return (x, y) => { const dx = x - S.w / 2, dy = y - S.h / 2; return [W / 2 + dx * Math.cos(a) - dy * Math.sin(a), H / 2 + dx * Math.sin(a) + dy * Math.cos(a)]; };
  };
  const buttons = KEY.map((_, q) => Array.from({ length: S.choices }, (_, c) => {
    const b = document.createElement("button"), id = `${q}-${c}`;
    b.type = "button"; b.className = "hit hit-round"; b.setAttribute("aria-label", `Question ${q + 1}, answer ${LETTERS[c]}`);
    b.addEventListener("click", () => { filled.has(id) ? filled.delete(id) : filled.add(id); draw(); });
    $("sheet-stage").append(b);
    return b;
  }));
  function draw() {
    const a = $("tilt").value * Math.PI / 180, at = place();
    g.setTransform(1, 0, 0, 1, 0, 0); g.fillStyle = "#cdd6db"; g.fillRect(0, 0, W, H);
    g.translate(W / 2, H / 2); g.rotate(a); g.translate(-S.w / 2, -S.h / 2);
    g.fillStyle = "#fcfcfc"; g.fillRect(0, 0, S.w, S.h); g.fillStyle = "#141414";
    for (const [x, y] of V.markers()) g.fillRect(x - 16, y - 16, 32, 32);
    g.font = "700 20px Cairo, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
    for (let q = 0; q < S.questions; q++) for (let c = 0; c < S.choices; c++) {
      const [x, y] = V.bubbleAt(q, c); if (!c) { g.fillStyle = "#333"; g.fillText(q + 1, 62, y + 1); }
      g.beginPath(); g.arc(x, y, S.r, 0, 7); g.strokeStyle = "#555"; g.lineWidth = 2; g.stroke();
      if (filled.has(`${q}-${c}`)) { g.beginPath(); g.arc(x, y, S.r - 2, 0, 7); g.fillStyle = "#232323"; g.fill(); }
      else { g.fillStyle = "#8a8f96"; g.font = "600 15px Cairo, sans-serif"; g.fillText(LETTERS[c], x, y + 1); g.font = "700 20px Cairo, sans-serif"; }
    }
    // The grader gets only the pixels, before any marks are drawn on them.
    g.setTransform(1, 0, 0, 1, 0, 0);
    const got = V.gradeSheet(V.toGray(g.getImageData(0, 0, W, H).data), W, H, KEY);
    buttons.forEach((row, q) => row.forEach((b, c) => {
      const [x, y] = at(...V.bubbleAt(q, c)); b.style.left = `${100 * x / W}%`; b.style.top = `${100 * y / H}%`;
      b.setAttribute("aria-pressed", filled.has(`${q}-${c}`));
    }));
    if (!got) { say("The corner squares were not found, so the sheet cannot be graded."); return; }
    got.rows.forEach((r, q) => {
      if (r.state === "blank") return;
      for (const c of r.marked) {
        const [x, y] = at(...V.bubbleAt(q, c)); g.beginPath(); g.arc(x, y, S.r + 5, 0, 7); g.lineWidth = 5; g.strokeStyle = r.state === "right" ? GOOD : BAD; g.stroke();
      }
    });
    const list = s => got.rows.flatMap((r, q) => (r.state === s ? [q + 1] : [])), blank = list("blank"), two = list("double");
    say([`Score ${got.score} of ${KEY.length}.`, blank.length ? `No answer: ${blank.join(", ")}.` : "", two.length ? `Two marks, not counted: ${two.join(", ")}.` : ""].filter(Boolean).join(" "));
  }
  $("tilt").addEventListener("input", perFrame(() => { $("tilt-out").value = `${$("tilt").value}°`; draw(); }));
  $("sheet-clear").addEventListener("click", () => { filled = new Set(); draw(); });
  draw();
}

/* ---- 7: car park ---- */
function setUpParking() {
  const canvas = $("park"), W = canvas.width = 880, H = canvas.height = 420, g = context(canvas), say = settle($("park-status"));
  const paint = ["#b9c0c8", "#c3423f", "#3f6fb5", "#d9a62e", "#5b8f6a", "#e8e6e0", "#7a5a94", "#4a5158"];
  const bays = Array.from({ length: 8 }, (_, i) => [i * 110 + 8, 130, 94, 210]);
  const cars = [false, true, true, false, true, false, false, true];
  const noise = Int8Array.from({ length: W * H }, () => Math.round((Math.random() + Math.random() + Math.random() - 1.5) * 6));
  const buttons = bays.map(([x, y, w, h], i) => {
    const b = document.createElement("button"); b.type = "button"; b.className = "hit"; b.setAttribute("aria-label", `Bay ${i + 1}, car parked`);
    Object.assign(b.style, { left: `${100 * x / W}%`, top: `${100 * y / H}%`, width: `${100 * w / W}%`, height: `${100 * h / H}%` });
    b.addEventListener("click", () => { cars[i] = !cars[i]; draw(); }); $("park-stage").append(b); return b;
  });
  function car(x, y, w, h, color) {
    const bx = x + 13, bw = w - 26, by = y + 18, bh = h - 36;
    g.fillStyle = "#1c1f24"; for (const [wx, wy] of [[bx - 3, by + 28], [bx + bw - 5, by + 28], [bx - 3, by + bh - 54], [bx + bw - 5, by + bh - 54]]) g.fillRect(wx, wy, 8, 28);
    g.fillStyle = color; g.beginPath(); g.roundRect(bx, by, bw, bh, 20); g.fill();
    g.fillStyle = "#20262e"; g.beginPath(); g.roundRect(bx + 8, by + 40, bw - 16, 30, [12, 12, 4, 4]); g.roundRect(bx + 10, by + bh - 38, bw - 20, 20, [4, 4, 10, 10]); g.fill();
    g.fillStyle = "#fff6cf"; g.fillRect(bx + 8, by + 5, 12, 7); g.fillRect(bx + bw - 20, by + 5, 12, 7);
  }
  function draw() {
    g.fillStyle = "#5c6066"; g.fillRect(0, 0, W, H); g.fillStyle = "#7b8a72"; g.fillRect(0, 0, W, 70); g.fillStyle = "#a9aeb2"; g.fillRect(0, 70, W, 12);
    g.fillStyle = "#e9eaea"; for (let i = 0; i <= 8; i++) g.fillRect(Math.min(W - 5, Math.max(0, i * 110 - 2)), 120, 5, 230);
    bays.forEach((b, i) => { if (cars[i]) car(...b, paint[i]); });
    const image = g.getImageData(0, 0, W, H), d = image.data, light = $("light").value / 100;
    for (let i = 0, p = 0; p < noise.length; i += 4, p++) for (let c = 0; c < 3; c++) d[i + c] = d[i + c] * light + noise[p];
    g.putImageData(image, 0, 0);
    const read = V.readBays(V.toGray(d), W, bays), right = read.filter((r, i) => r.taken === cars[i]).length;
    read.forEach((r, i) => {
      const [x, y, w, h] = bays[i]; g.lineWidth = 6; g.strokeStyle = r.taken ? "#ff6b7d" : "#4fdc92"; g.strokeRect(x + 3, y + 3, w - 6, h - 6);
      g.font = "700 20px Cairo, sans-serif"; g.textAlign = "center"; g.fillStyle = "#fff"; g.fillText(r.taken ? "taken" : "free", x + w / 2, y + h + 32);
      buttons[i].setAttribute("aria-pressed", cars[i]);
    });
    say(`${read.filter(r => r.taken).length} bays read as taken. ${right} of 8 bays read correctly${right < 8 ? ": too dark to see the edges of the cars" : ""}.`);
  }
  $("light").addEventListener("input", perFrame(() => { $("light-out").value = `${$("light").value}%`; draw(); }));
  draw();
}

/* ---- The wall ---- */
function setUpWall() {
  const wall = $("wall"), items = [...wall.querySelectorAll(".hung")], go = $("step-up");
  let now = -1;
  const centre = el => el.offsetLeft + el.offsetWidth / 2 - wall.clientWidth / 2;
  function light(i) {
    if (i === now) return;
    now = i;
    items.forEach((el, n) => el.classList.toggle("lit", n === i));
    const el = items[i], live = "live" in el.dataset;
    go.href = `#p-${el.dataset.id}`; go.textContent = live ? "Operate this one" : "Step up to this one";
    $("wall-status").textContent = `Work ${el.dataset.id} of ${items.length}`;
    $("prev").disabled = i === 0; $("next").disabled = i === items.length - 1;
  }
  const nearest = () => items.reduce((b, el, i) => (Math.abs(centre(el) - wall.scrollLeft) < Math.abs(centre(items[b]) - wall.scrollLeft) ? i : b), 0);
  const show = (i, smooth = true) => { const n = Math.max(0, Math.min(items.length - 1, i)); wall.scrollTo({ left: centre(items[n]), behavior: smooth && !calm.matches ? "smooth" : "instant" }); };
  wall.addEventListener("scroll", perFrame(() => light(nearest())), { passive: true });
  $("prev").addEventListener("click", () => show(now - 1));
  $("next").addEventListener("click", () => show(now + 1));
  wall.addEventListener("keydown", e => {
    if (e.target !== wall || !["ArrowLeft", "ArrowRight"].includes(e.key)) return;
    e.preventDefault(); show(now + (e.key === "ArrowRight" ? 1 : -1));
  });
  items.forEach((el, i) => el.querySelector(".frame-space").addEventListener("click", () => { if (i !== now) show(i); }));
  const start = items.findIndex(el => el.dataset.id === "4");
  const settleOn = () => { show(now < 0 ? start : now, false); light(now < 0 ? start : now); };
  settleOn();
  new ResizeObserver(settleOn).observe(wall);
}

setUpWall();
// Canvas text needs the page's font; a tool that fails must not stop the others.
const ready = Promise.race([Promise.all(["500 21px Cairo", "700 21px Cairo"].map(f => document.fonts.load(f))), new Promise(r => setTimeout(r, 1500))]).catch(() => {});
ready.then(() => { for (const start of [setUpCoins, setUpScanner, setUpSheet, setUpParking]) { try { start(); } catch (err) { console.error(err); } } });
