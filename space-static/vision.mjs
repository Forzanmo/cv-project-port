// Small browser versions of four classical projects (1, 4, 5 and 7). Pure functions on pixel arrays, tested in test-vision.mjs.
// They follow the same ideas as the Python projects but are separate, simpler code. The measured results belong to the Python code.

export function toGray(rgba) {
  const g = new Uint8ClampedArray(rgba.length / 4);
  for (let i = 0, j = 0; j < g.length; i += 4, j++) g[j] = 0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2];
  return g;
}

/** Connected groups of non-zero mask pixels (4-neighbour), with area and bounding box. */
export function components(mask, w, h) {
  const seen = new Uint8Array(mask.length), stack = [], out = [];
  for (let s = 0; s < mask.length; s++) {
    if (!mask[s] || seen[s]) continue;
    let area = 0, x0 = w, x1 = 0, y0 = h, y1 = 0, sx = 0, sy = 0;
    const px = [];
    seen[s] = 1; stack.push(s);
    while (stack.length) {
      const p = stack.pop(), x = p % w, y = (p / w) | 0;
      px.push(p); area++; sx += x; sy += y;
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      if (x > 0 && mask[p - 1] && !seen[p - 1]) { seen[p - 1] = 1; stack.push(p - 1); }
      if (x < w - 1 && mask[p + 1] && !seen[p + 1]) { seen[p + 1] = 1; stack.push(p + 1); }
      if (y > 0 && mask[p - w] && !seen[p - w]) { seen[p - w] = 1; stack.push(p - w); }
      if (y < h - 1 && mask[p + w] && !seen[p + w]) { seen[p + w] = 1; stack.push(p + w); }
    }
    out.push({ area, x0, x1, y0, y1, cx: sx / area, cy: sy / area, px });
  }
  return out;
}

/** Exact distance from every mask pixel to the nearest background pixel (Felzenszwalb and Huttenlocher). */
export function distanceTransform(mask, w, h) {
  const INF = 1e9, n = Math.max(w, h), f = new Float64Array(n), d = new Float64Array(n);
  const v = new Int32Array(n), z = new Float64Array(n + 1), g = new Float64Array(w * h);
  const pass = len => {
    let k = 0; v[0] = 0; z[0] = -INF; z[1] = INF;
    for (let q = 1; q < len; q++) {
      let s = (f[q] + q * q - f[v[k]] - v[k] * v[k]) / (2 * q - 2 * v[k]);
      while (s <= z[k]) { k--; s = (f[q] + q * q - f[v[k]] - v[k] * v[k]) / (2 * q - 2 * v[k]); }
      k++; v[k] = q; z[k] = s; z[k + 1] = INF;
    }
    k = 0;
    for (let q = 0; q < len; q++) { while (z[k + 1] < q) k++; d[q] = (q - v[k]) ** 2 + f[v[k]]; }
  };
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) f[y] = mask[y * w + x] ? 1e7 : 0;
    pass(h);
    for (let y = 0; y < h; y++) g[y * w + x] = d[y];
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) f[x] = g[y * w + x];
    pass(w);
    for (let x = 0; x < w; x++) g[y * w + x] = Math.sqrt(d[x]);
  }
  return g;
}

/* ---- Project 4: coins ---- */
export const COIN_MM = { 25: 21, 50: 23, 100: 25 };      // piastres -> diameter, as in cvkit/synth.py
export const CARD_MM = 85.6;

/** Find the blue reference card for scale, then every coin; sizes in mm decide the denomination. */
export function countCoins(rgba, w, h) {
  const card = new Uint8Array(w * h), coin = new Uint8Array(w * h);
  for (let i = 0, j = 0; j < card.length; i += 4, j++) {
    const r = rgba[i], g = rgba[i + 1], b = rgba[i + 2];
    if (b > r + 30) card[j] = 1;
    else if (0.299 * r + 0.587 * g + 0.114 * b < 200) coin[j] = 1;
  }
  const ref = components(card, w, h).sort((a, b) => b.area - a.area)[0];
  if (!ref || ref.x1 - ref.x0 < 40) return { pxPerMm: null, coins: [], total: 0 };
  const pxPerMm = (ref.x1 - ref.x0 + 1) / CARD_MM, dist = distanceTransform(coin, w, h), coins = [];
  const least = 8 * pxPerMm;
  for (let guard = 0; guard < 40; guard++) {
    let best = least, at = -1;
    for (let p = 0; p < dist.length; p++) if (dist[p] > best) { best = dist[p]; at = p; }
    if (at < 0) break;
    const x = at % w, y = (at / w) | 0, r = best - 0.5, mm = 2 * r / pxPerMm;
    const value = Number(Object.keys(COIN_MM).reduce((a, k) => (Math.abs(COIN_MM[k] - mm) < Math.abs(COIN_MM[a] - mm) ? k : a)));
    coins.push({ x, y, r, mm, value: Math.abs(COIN_MM[value] - mm) <= 1.2 ? value : null });
    const reach = r * 1.05, yTop = Math.max(0, Math.floor(y - reach)), yEnd = Math.min(h - 1, Math.ceil(y + reach));
    for (let yy = yTop; yy <= yEnd; yy++) {
      for (let xx = Math.max(0, Math.floor(x - reach)); xx <= Math.min(w - 1, x + reach); xx++) {
        if ((xx - x) ** 2 + (yy - y) ** 2 <= reach * reach) dist[yy * w + xx] = 0;
      }
    }
  }
  return { pxPerMm, coins, total: coins.reduce((s, c) => s + (c.value ?? 0), 0) / 100 };
}

/* ---- Projects 1 and 5: homography ---- */
/** 3x3 matrix (row order, last entry 1) that maps the four `from` points onto the four `to` points. */
export function homography(from, to) {
  const A = [];
  from.forEach(([x, y], i) => {
    const [u, v] = to[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y, u], [0, 0, 0, x, y, 1, -v * x, -v * y, v]);
  });
  for (let c = 0; c < 8; c++) {
    let p = c;
    for (let r = c + 1; r < 8; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    if (Math.abs(A[p][c]) < 1e-9) return null;             // three corners on one line
    [A[c], A[p]] = [A[p], A[c]];
    for (let r = 0; r < 8; r++) {
      if (r === c) continue;
      const k = A[r][c] / A[c][c];
      for (let j = c; j < 9; j++) A[r][j] -= k * A[c][j];
    }
  }
  return [...A.map((row, i) => row[8] / row[i]), 1];
}

export function project(H, x, y) {
  const s = H[6] * x + H[7] * y + H[8];
  return [(H[0] * x + H[1] * y + H[2]) / s, (H[3] * x + H[4] * y + H[5]) / s];
}

/** Sample `src` through H (output pixel -> source pixel), bilinear; outside pixels keep `out` as it is. */
export function warp(src, sw, sh, H, out, ow, oh) {
  for (let y = 0; y < oh; y++) for (let x = 0; x < ow; x++) {
    const [u, v] = project(H, x, y);
    if (!(u >= 0 && v >= 0 && u < sw - 1 && v < sh - 1)) continue;
    const x0 = u | 0, y0 = v | 0, a = u - x0, b = v - y0, i = 4 * (y0 * sw + x0), o = 4 * (y * ow + x);
    for (let c = 0; c < 3; c++) {
      out[o + c] = (src[i + c] * (1 - a) + src[i + 4 + c] * a) * (1 - b) + (src[i + sw * 4 + c] * (1 - a) + src[i + sw * 4 + 4 + c] * a) * b;
    }
    out[o + 3] = 255;
  }
  return out;
}

/** Otsu's threshold for a grey image. */
export function otsu(gray) {
  const hist = new Float64Array(256);
  for (const v of gray) hist[v]++;
  let total = 0, sumB = 0, wB = 0, best = -1, at = 127;
  for (let i = 0; i < 256; i++) total += i * hist[i];
  for (let t = 0; t < 256; t++) {
    wB += hist[t]; if (!wB) continue;
    const wF = gray.length - wB; if (!wF) break;
    sumB += t * hist[t];
    const v = wB * wF * (sumB / wB - (total - sumB) / wF) ** 2;
    if (v > best) { best = v; at = t; }
  }
  return at;
}

/** Corners (top left, top right, bottom right, bottom left) of the largest bright area, or null if none is large enough. */
export function findPage(gray, w, h) {
  const t = otsu(gray), mask = new Uint8Array(gray.length);
  for (let i = 0; i < gray.length; i++) mask[i] = gray[i] > t ? 1 : 0;
  const page = components(mask, w, h).sort((a, b) => b.area - a.area)[0];
  if (!page || page.area < 0.08 * w * h || page.area > 0.95 * w * h) return null;
  const pick = score => page.px.reduce((b, p) => { const s = score(p % w, (p / w) | 0); return s > b[0] ? [s, p] : b; }, [-Infinity, 0])[1];
  return [pick((x, y) => -x - y), pick((x, y) => x - y), pick((x, y) => x + y), pick((x, y) => y - x)].map(p => [p % w, (p / w) | 0]);
}

/** Output size of a flattened page, from the lengths of its sides. */
export function pageSize(corners, longest = 520) {
  const len = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]), [a, b, c, d] = corners;
  const w = Math.max(len(a, b), len(d, c)), h = Math.max(len(a, d), len(b, c)), k = longest / Math.max(w, h, 1);
  return [Math.max(8, Math.round(w * k)), Math.max(8, Math.round(h * k))];
}

/** Black-and-white scan look: a pixel is ink when it is darker than its neighbourhood's mean. */
export function scanLook(rgba, w, h, radius = 14, offset = 10) {
  const gray = toGray(rgba), sum = new Float64Array((w + 1) * (h + 1)), out = new Uint8ClampedArray(rgba.length);
  for (let y = 0; y < h; y++) for (let x = 0, row = 0; x < w; x++) {
    row += gray[y * w + x]; sum[(y + 1) * (w + 1) + x + 1] = sum[y * (w + 1) + x + 1] + row;
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const x0 = Math.max(0, x - radius), x1 = Math.min(w, x + radius + 1), y0 = Math.max(0, y - radius), y1 = Math.min(h, y + radius + 1);
    const mean = (sum[y1 * (w + 1) + x1] - sum[y0 * (w + 1) + x1] - sum[y1 * (w + 1) + x0] + sum[y0 * (w + 1) + x0]) / ((x1 - x0) * (y1 - y0));
    const i = 4 * (y * w + x); out[i] = out[i + 1] = out[i + 2] = gray[y * w + x] < mean - offset ? 20 : 255; out[i + 3] = 255;
  }
  return out;
}

/* ---- Project 5: bubble sheet ---- */
export const SHEET = { w: 420, h: 520, questions: 7, choices: 4, x0: 120, dx: 70, y0: 92, dy: 56, r: 17, marker: 26 };
export const bubbleAt = (q, c) => [SHEET.x0 + c * SHEET.dx, SHEET.y0 + q * SHEET.dy];
export const markers = () => { const { w, h, marker: m } = SHEET; return [[m, m], [w - m, m], [w - m, h - m], [m, h - m]]; };

/** Find the four corner squares, undo the tilt, and read each bubble's share of dark pixels. */
export function gradeSheet(gray, w, h, key) {
  const mask = new Uint8Array(gray.length);
  for (let i = 0; i < gray.length; i++) mask[i] = gray[i] < 110 ? 1 : 0;
  const found = [null, null, null, null];
  for (const c of components(mask, w, h)) {
    const q = c.cy < h / 2 ? (c.cx < w / 2 ? 0 : 1) : (c.cx < w / 2 ? 3 : 2);
    if (c.area > 500 && (!found[q] || c.area > found[q].area)) found[q] = c;
  }
  if (found.some(c => !c)) return null;
  const H = homography(markers(), found.map(c => [c.cx, c.cy]));
  if (!H) return null;
  const rows = key.map((right, q) => {
    const fill = Array.from({ length: SHEET.choices }, (_, c) => {
      const [bx, by] = bubbleAt(q, c); let dark = 0, n = 0;
      for (let dy = -12; dy <= 12; dy += 2) for (let dx = -12; dx <= 12; dx += 2) {
        if (dx * dx + dy * dy > 144) continue;
        const [x, y] = project(H, bx + dx, by + dy); n++;
        if (gray[Math.round(y) * w + Math.round(x)] < 110) dark++;
      }
      return dark / n;
    });
    const marked = fill.flatMap((f, c) => (f > 0.45 ? [c] : []));
    const state = marked.length === 0 ? "blank" : marked.length > 1 ? "double" : marked[0] === right ? "right" : "wrong";
    return { marked, state, fill };
  });
  return { rows, score: rows.filter(r => r.state === "right").length };
}

/* ---- Project 7: parking bays ---- */
/** A bay is taken when enough of its pixels sit on an edge. A flat empty bay has almost none. */
export function bayEdges(gray, w, [x, y, bw, bh], strength = 24) {
  let edge = 0, n = 0;
  for (let yy = y + 1; yy < y + bh - 1; yy++) for (let xx = x + 1; xx < x + bw - 1; xx++) {
    const p = yy * w + xx, gx = gray[p + 1] - gray[p - 1], gy = gray[p + w] - gray[p - w]; n++;
    if (gx * gx + gy * gy > strength * strength) edge++;
  }
  return edge / n;
}
export const readBays = (gray, w, bays, limit = 0.012) => bays.map(b => { const edges = bayEdges(gray, w, b); return { edges, taken: edges > limit }; });
