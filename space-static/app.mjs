// Project 11's image pipeline and the Lab 11 flower classifier. Both stay on this device.
import { processISP, softmax } from "./isp.mjs";
import { toTensor, topK, formatSetting } from "./predict.mjs";

const $ = id => document.getElementById(id);
const canvas = $("original");
const ctx = canvas.getContext("2d", { willReadFrequently: true });
const TYPES = ["image/jpeg", "image/png", "image/webp"];
let original = null, generation = 0, frame = 0, runtime = null, model = null, photo = 0;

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

/** A file the page can use, or a sentence that says why not. */
function refusal(file) {
  return !TYPES.includes(file.type) || file.size > 20 * 1024 * 1024
    ? "That file is not a JPEG, PNG or WebP under 20 MB. Choose another." : "";
}

async function open(source) {
  const bitmap = await createImageBitmap(source).catch(() => { throw Error("That file could not be opened as a picture. Choose another."); });
  if (bitmap.width < 2 || bitmap.height < 2 || bitmap.width * bitmap.height > 24_000_000) {
    bitmap.close();
    throw Error("Choose an image between 2×2 pixels and 24 megapixels.");
  }
  return bitmap;
}

async function useImage(source, message) {
  const version = ++generation;
  try {
    const bitmap = await open(source);
    if (version !== generation) { bitmap.close(); return; }
    const scale = Math.min(1, 640 / Math.max(bitmap.width, bitmap.height));
    canvas.width = Math.max(2, Math.round(bitmap.width * scale));
    canvas.height = Math.max(2, Math.round(bitmap.height * scale));
    ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    bitmap.close();
    original = ctx.getImageData(0, 0, canvas.width, canvas.height);
    render();
    $("status").textContent = message;
  } catch (err) {
    if (version === generation) $("status").textContent = err.message;
  }
}

$("upload").addEventListener("change", e => {
  const file = e.target.files[0];
  e.target.value = "";                                     // the same file can be chosen again
  if (!file) return;
  const no = refusal(file);
  if (no) { $("status").textContent = no; return; }
  useImage(file, "Your photo is loaded. Move the sliders.");
});

async function loadSample() {
  try {
    const res = await fetch("./img/sample_city.webp");
    if (!res.ok) throw Error();
    await useImage(await res.blob(), "Move the sliders to change the finished picture.");
  } catch {
    $("status").textContent = "The sample could not be loaded. Use your own photo instead.";
  }
}
$("sample").addEventListener("click", loadSample);
loadSample();

function loadRuntime() {
  // ONNX Runtime Web is fetched only when someone asks for a prediction.
  runtime ??= new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = "./runtime/ort.wasm.min.js";   // wasm-only bundle: no WebGPU/JSEP variant to fetch
    s.onload = () => (globalThis.ort ? resolve(globalThis.ort) : reject(Error("The model could not start in this browser")));
    s.onerror = () => reject(Error("The model could not be downloaded"));
    document.head.append(s);
  }).catch(err => { runtime = null; throw err; });
  return runtime;
}

function loadModel(ort) {
  // One manifest fetch and one session for the page, however many clicks arrive while they load.
  model ??= (async () => {
    const res = await fetch("./model/flower_manifest.json");
    if (!res.ok) throw Error("The model could not be downloaded");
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

async function classify(file) {
  const version = ++photo, status = $("prediction-status"), list = $("predictions");
  list.replaceChildren();
  try {
    const bitmap = await open(file);
    if (version !== photo) { bitmap.close(); return; }
    const view = $("flower"), scale = Math.min(1, 720 / Math.max(bitmap.width, bitmap.height));
    view.width = Math.round(bitmap.width * scale); view.height = Math.round(bitmap.height * scale);
    view.getContext("2d").drawImage(bitmap, 0, 0, view.width, view.height);
    view.hidden = false; $("flower-empty").hidden = true;
    const c = document.createElement("canvas");
    c.width = c.height = 128;
    const g = c.getContext("2d");
    g.drawImage(bitmap, 0, 0, 128, 128);
    bitmap.close();
    status.textContent = model ? "Looking at your photo…" : "Fetching the model, about 9 MB…";
    const ort = await loadRuntime();
    const { manifest, session } = await loadModel(ort);
    if (version !== photo) return;
    const input = toTensor(g.getImageData(0, 0, 128, 128).data, 128 * 128);
    const result = await session.run({ image: new ort.Tensor("float32", input, [1, 3, 128, 128]) });
    if (version !== photo) return;
    showPredictions(topK(softmax(result.logits.data), manifest.labels, 5));
    status.textContent = "Its five best guesses out of 20 flowers.";
  } catch (err) {
    if (version === photo) status.textContent = `${err.message.replace(/[.]$/, "")}. Choose the photo again to retry.`;
  }
}

$("flower-file")?.addEventListener("change", e => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  const no = refusal(file);
  if (no) { $("prediction-status").textContent = no; return; }
  classify(file);
});
