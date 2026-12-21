import { processISP, softmax } from "./isp.mjs";
import { toTensor, topK, formatSetting } from "./predict.mjs";

const $ = id => document.getElementById(id);
const canvas = $("original");
const ctx = canvas.getContext("2d", { willReadFrequently: true });
const TYPES = ["image/jpeg", "image/png", "image/webp"];
let original = null, bitmap = null, generation = 0, frame = 0, runtime = null, model = null;

function display(id, data, w, h) {
  const c = $(id);
  c.width = w; c.height = h;
  c.getContext("2d").putImageData(new ImageData(data, w, h), 0, 0);
}

function render() {
  frame = 0;
  if (!original) return;
  const { data, width: w, height: h } = original;
  const r = processISP(data, w, h, +$("red").value, +$("blue").value, +$("gamma").value);
  display("bayer", r.mosaic, w, h);
  display("demosaic", r.rgb, w, h);
  display("corrected", r.out, w, h);
}

for (const id of ["red", "blue", "gamma"]) {
  $(id).addEventListener("input", () => {
    $(`${id}-out`).value = formatSetting(id, $(id).value);
    if (!frame) frame = requestAnimationFrame(render);     // at most one render per frame
  });
}

async function useImage(source, label, leftHalf = false) {
  const version = ++generation;
  $("classify").disabled = true;
  $("predictions").replaceChildren();
  $("metrics").textContent = "";
  original = null; bitmap?.close(); bitmap = null;
  try {
    // The project 11 figure is two panels (our ISP | phone JPEG); the sample uses the left one only.
    const whole = await createImageBitmap(source);
    const next = leftHalf
      ? await createImageBitmap(whole, 0, 0, Math.floor(whole.width / 2), whole.height)
      : whole;
    if (leftHalf) whole.close();
    if (version !== generation) { next.close(); return; }
    if (next.width < 2 || next.height < 2 || next.width * next.height > 24_000_000) {
      next.close();
      throw Error("Choose an image between 2×2 pixels and 24 megapixels.");
    }
    bitmap = next;
    const scale = Math.min(1, 640 / Math.max(bitmap.width, bitmap.height));
    canvas.width = Math.max(2, Math.round(bitmap.width * scale));
    canvas.height = Math.max(2, Math.round(bitmap.height * scale));
    ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    original = ctx.getImageData(0, 0, canvas.width, canvas.height);
    render();
    $("status").textContent = `${label} loaded. Move the sliders, classify it, or choose your own image.`;
    $("classify").disabled = false;
    $("prediction-status").textContent = "Ready. The model (about 9 MB) loads on the first run.";
  } catch (err) {
    if (version === generation) $("status").textContent = err.message;
  }
}

$("upload").addEventListener("change", e => {
  const file = e.target.files[0];
  if (!file) return;
  if (!TYPES.includes(file.type) || file.size > 20 * 1024 * 1024) {
    $("status").textContent = "That file is not a JPEG, PNG or WebP under 20 MB. Choose another.";
    return;
  }
  useImage(file, "Your image");
});

async function loadSample(label) {
  $("status").textContent = "Loading the sample…";
  try {
    const res = await fetch("./img/p11_isp_demo.webp");
    if (!res.ok) throw Error();
    await useImage(await res.blob(), label, true);
  } catch {
    $("status").textContent = "The sample could not be loaded. Choose your own image instead.";
  }
}

$("sample").addEventListener("click", () => loadSample("The project 11 sample"));
// Show the ISP stages working from the start (no model is loaded until someone classifies).
loadSample("The project 11 sample (left panel)");

function loadRuntime() {
  // ONNX Runtime Web is fetched only when someone asks for a prediction.
  runtime ??= new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = "./runtime/ort.wasm.min.js";   // wasm-only bundle: no WebGPU/JSEP variant to fetch
    s.onload = () => (globalThis.ort ? resolve(globalThis.ort) : reject(Error("runtime did not start")));
    s.onerror = () => reject(Error("the inference runtime could not be downloaded"));
    document.head.append(s);
  }).catch(err => { runtime = null; throw err; });
  return runtime;
}

function loadModel(ort) {
  // One manifest fetch and one session for the page, however many clicks arrive while they load.
  model ??= (async () => {
    const res = await fetch("./model/flower_manifest.json");
    if (!res.ok) throw Error("the model manifest is missing");
    const manifest = await res.json();
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = new URL("./runtime/", location.href).href;
    const session = await ort.InferenceSession.create("./model/flower.onnx", { executionProviders: ["wasm"] });
    return { manifest, session };
  })().catch(err => { model = null; throw err; });
  return model;
}

function showPredictions(rows) {
  const list = $("predictions");
  list.replaceChildren(...rows.map(({ label, percent }) => {
    const li = document.createElement("li");
    const name = document.createElement("span");
    const pct = document.createElement("span");
    const bar = document.createElement("span");
    const fill = document.createElement("i");
    name.textContent = label;
    pct.textContent = `${percent}%`;
    bar.className = "bar";
    bar.setAttribute("aria-hidden", "true");
    fill.style.width = `${percent}%`;
    bar.append(fill);
    li.append(name, pct, bar);
    return li;
  }));
}

$("classify").addEventListener("click", async () => {
  if (!bitmap) return;
  const version = generation;
  $("classify").disabled = true;
  $("prediction-status").textContent = model ? "Running the model…" : "Downloading the model and runtime…";
  $("predictions").replaceChildren();
  try {
    const ort = await loadRuntime();
    const { manifest, session } = await loadModel(ort);
    if (version !== generation || !bitmap) return;
    const c = document.createElement("canvas");
    c.width = c.height = 128;
    const g = c.getContext("2d");
    g.drawImage(bitmap, 0, 0, 128, 128);
    const input = toTensor(g.getImageData(0, 0, 128, 128).data, 128 * 128);
    const result = await session.run({ image: new ort.Tensor("float32", input, [1, 3, 128, 128]) });
    if (version !== generation) return;
    showPredictions(topK(softmax(result.logits.data), manifest.labels, 5));
    $("prediction-status").textContent = "Top five of 20 classes, computed on this device.";
    $("metrics").textContent = `Held-out check: ${(100 * manifest.validation_accuracy).toFixed(1)}% accuracy on `
      + `the ${manifest.n_validation} images of the official validation split (${manifest.dataset}).`;
  } catch (err) {
    if (version === generation) {
      $("prediction-status").textContent = `Classification failed: ${err.message}. Reload the page to try again.`;
    }
  } finally {
    if (version === generation) $("classify").disabled = !bitmap;
  }
});
