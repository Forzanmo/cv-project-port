// Tests for the page logic added in the rebuild: prediction ranking, slider labels, gallery filter.
import assert from "node:assert/strict";
import { topK, formatSetting, toTensor } from "./predict.mjs";
import { applyFilter, statusText, visibleKinds } from "./gallery.mjs";

// topK: sorted, k items, labels kept with their scores; rejects a label/score mismatch.
const ranked = topK([0.1, 0.6, 0.3], ["a", "b", "c"], 2);
assert.deepEqual(ranked.map(r => r.label), ["b", "c"]);
assert.equal(ranked[0].percent, "60.0");
assert.throws(() => topK([0.5, 0.5], ["a"], 1));

// Slider labels: gains to two decimals, gamma to one.
assert.equal(formatSetting("red", "1.5"), "1.50");
assert.equal(formatSetting("gamma", "2"), "2.0");

// toTensor: CHW order, ImageNet normalisation.
const px = new Uint8ClampedArray([255, 0, 0, 255, 0, 255, 0, 255]);            // 2 pixels
const t = toTensor(px, 2);
assert.equal(t.length, 6);
assert.ok(Math.abs(t[0] - (1 - 0.485) / 0.229) < 1e-6);                         // R of pixel 0
assert.ok(Math.abs(t[3] - (1 - 0.456) / 0.224) < 1e-6);                         // G of pixel 1

// Gallery filter: groups hide when none of their cards match.
assert.deepEqual([...visibleKinds("all")].sort(), ["public", "real", "synthetic"]);
const { result, shown } = applyFilter([["synthetic", "public"], ["real"], ["synthetic"]], "real");
assert.equal(shown, 1);
assert.deepEqual(result.map(r => r.group), [false, true, false]);
assert.deepEqual(result[0].cards, [false, false]);
assert.equal(applyFilter([["real", "public"]], "all").shown, 2);
assert.equal(statusText(1, "public"), "1 project on public footage.");
assert.equal(statusText(18, "all"), "18 projects.");
console.log("UI logic tests passed");
