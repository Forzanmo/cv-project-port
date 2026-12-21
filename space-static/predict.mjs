// Pure helpers for the flower demo and the ISP sliders (tested in test-ui.mjs).

const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

/** RGBA pixels of an n-pixel square image -> Float32Array in CHW order, ImageNet-normalised. */
export function toTensor(pixels, n) {
  const input = new Float32Array(3 * n);
  for (let ch = 0; ch < 3; ch++) {
    for (let i = 0; i < n; i++) input[ch * n + i] = (pixels[i * 4 + ch] / 255 - MEAN[ch]) / STD[ch];
  }
  return input;
}

/** The k most probable labels, highest first, with the score as a percentage string. */
export function topK(probs, labels, k = 5) {
  if (probs.length !== labels.length) throw Error("Model label mismatch.");
  return Array.from(probs, (score, i) => ({ score, label: labels[i] }))
    .sort((a, b) => b.score - a.score)
    .slice(0, k)
    .map(r => ({ ...r, percent: (r.score * 100).toFixed(1) }));
}

/** Text for a slider's <output>: gains to two decimals, gamma to one. */
export function formatSetting(id, value) {
  return Number(value).toFixed(id === "gamma" ? 1 : 2);
}
