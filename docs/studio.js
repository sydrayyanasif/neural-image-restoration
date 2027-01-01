"use strict";
const $ = (id) => document.getElementById(id),
  sum = (a) => a.reduce((a, b) => a + b, 0),
  fmt = (x) => x.toFixed(3);
addEventListener(
  "error",
  (e) => ($("error").textContent = e.message || "Unable to load resource"),
);
addEventListener(
  "unhandledrejection",
  (e) => ($("error").textContent = String(e.reason)),
);
function save(name, url) {
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
}
function csv(name, arr) {
  const keys = Object.keys(arr[0]),
    url = URL.createObjectURL(
      new Blob(
        [
          [
            keys.join(","),
            ...arr.map((r) => keys.map((k) => r[k]).join(",")),
          ].join("\n"),
        ],
        { type: "text/csv" },
      ),
    );
  save(name + ".csv", url);
  setTimeout(() => URL.revokeObjectURL(url), 3000);
}
const models = ["SRCNN", "Residual"];
let cases,
  nets,
  serial = 0;
async function init() {
  ort.env.wasm.numThreads = 1;
  const r = await fetch("cases.bin");
  if (!r.ok) throw Error("Test data unavailable");
  cases = new Float32Array(await r.arrayBuffer());
  nets = await Promise.all(
    models.map((name) =>
      ort.InferenceSession.create(name + ".onnx", {
        executionProviders: ["wasm"],
      }),
    ),
  );
  await refresh();
}
async function predict(x) {
  return Promise.all(
    nets.map(
      async (net) =>
        (await net.run({ image: new ort.Tensor("float32", x, [1, 1, 64, 64]) }))
          .output.data,
    ),
  );
}
function paint(canvas, width, height, pixels) {
  canvas.width = width;
  canvas.height = height;
  let ctx = canvas.getContext("2d"),
    im = ctx.createImageData(width, height);
  for (let i = 0; i < width * height; i++) {
    const c = pixels(i);
    if (typeof c === "number") im.data.fill(c * 255, i * 4, i * 4 + 3);
    else im.data.set(c, i * 4);
    im.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(im, 0, 0);
}

let images = {},
  width = 64,
  height = 64,
  custom;
async function prepare(file, native) {
  const bmp = await createImageBitmap(file),
    s = Math.min(bmp.width, bmp.height),
    original = bmp.width + " × " + bmp.height,
    scale = Math.min(1, 384 / Math.max(bmp.width, bmp.height));
  const c = document.createElement("canvas");
  c.width = native ? Math.max(1, Math.round(scale * bmp.width)) : 256;
  c.height = native ? Math.max(1, Math.round(scale * bmp.height)) : 256;
  const ctx = c.getContext("2d");
  if (native) ctx.drawImage(bmp, 0, 0, c.width, c.height);
  else
    ctx.drawImage(
      bmp,
      (bmp.width - s) / 2,
      (bmp.height - s) / 2,
      s,
      s,
      0,
      0,
      256,
      256,
    );
  bmp.close();
  const pixels = ctx.getImageData(0, 0, c.width, c.height).data;
  const target = Float32Array.from(
    { length: c.width * c.height },
    (_, i) =>
      (0.299 * pixels[4 * i] +
        0.587 * pixels[4 * i + 1] +
        0.114 * pixels[4 * i + 2]) /
      255,
  );
  const w = native ? c.width : 128,
    h = native ? c.height : 128;
  const low = native
    ? target
    : Float32Array.from({ length: 16384 }, (_, i) => {
        let k = 512 * Math.floor(i / 128) + 2 * (i % 128);
        return (
          (target[k] + target[k + 1] + target[k + 256] + target[k + 257]) / 4
        );
      });
  const kernel = (x) =>
    x <= 1
      ? 1.25 * x ** 3 - 2.25 * x * x + 1
      : -0.75 * x ** 3 + 3.75 * x * x - 6 * x + 3;
  const clamp = (x, limit) => Math.min(limit - 1, Math.max(0, x));
  const up = Float32Array.from({ length: 4 * w * h }, (_, i) => {
    let x = (i % (2 * w)) / 2 - 0.25,
      y = Math.floor(i / (2 * w)) / 2 - 0.25,
      value = 0;
    for (let a = Math.floor(x) - 1; a <= Math.floor(x) + 2; a++)
      for (let b = Math.floor(y) - 1; b <= Math.floor(y) + 2; b++)
        value +=
          kernel(Math.abs(x - a)) *
          kernel(Math.abs(y - b)) *
          low[w * clamp(b, h) + clamp(a, w)];
    return Math.max(0, Math.min(1, value));
  });
  return [up, target, 2 * w, 2 * h, original];
}
// Stitch interior pixels with an 8-pixel context halo around each tile.
async function tiled(x, w, h, id) {
  const result = models.map(() => new Float32Array(x.length));
  const cache = new Map();
  for (let r = 0; r < h; r += 48)
    for (let c = 0; c < w; c += 48) {
      if (id !== serial) return null;
      const a = Math.max(0, Math.min(h - 64, r - 8)),
        b = Math.max(0, Math.min(w - 64, c - 8)),
        origin = a * w + b;
      if (!cache.has(origin)) {
        const tile = Float32Array.from({ length: 4096 }, (_, i) =>
          a + (i >> 6) < h && b + (i % 64) < w
            ? x[(a + (i >> 6)) * w + b + (i % 64)]
            : 0,
        );
        cache.set(origin, await predict(tile));
      }
      const outputs = cache.get(origin);
      for (let j = r; j < Math.min(h, r + 48); j++)
        for (let k = c; k < Math.min(w, c + 48); k++)
          for (let m = 0; m < models.length; m++)
            result[m][j * w + k] = Math.max(
              0,
              Math.min(1, outputs[m][(j - a) * 64 + k - b]),
            );
    }
  return result;
}
function render() {
  const a = $("before").value,
    b = $("after").value;
  if (!images[a] || !images[b]) return;
  $("a").textContent = a;
  $("b").textContent = b;
  paint($("left"), width, height, (i) => images[a][i]);
  paint($("right"), width, height, (i) => images[b][i]);
  $("metrics").replaceChildren();
  if (!images.Reference) {
    $("metrics").textContent = "Custom image · No reference score";
    return;
  }
  $("metrics").innerHTML =
    "<small>PSNR AGAINST REFERENCE</small>" +
    ["Bicubic", ...models]
      .map((key) => {
        const mse =
          sum(images[key].map((v, i) => (v - images.Reference[i]) ** 2)) /
          images[key].length;
        return (
          '<div class="' +
          (b === key ? "picked" : "") +
          '">' +
          key +
          "<b>" +
          (-10 * Math.log10(mse)).toFixed(3) +
          " dB</b></div>"
        );
      })
      .join("");
}
async function refresh() {
  if (!nets) return;
  const id = ++serial,
    j = +$("n").value - 1,
    source = $("source").value,
    patch = source === "patch",
    native = source === "upload" && $("mode").value === "native";
  $("modeRow").hidden = source !== "upload";
  $("status").textContent = "Reconstructing…";
  $("export").disabled = true;
  $("patch").hidden = !patch;
  $("case").value = j + 1;
  const [x, y, w, h, original] = patch
    ? [
        cases.slice(j * 8192, j * 8192 + 4096),
        cases.slice(j * 8192 + 4096, j * 8192 + 8192),
        64,
        64,
      ]
    : await prepare(
        source === "photo"
          ? await (await fetch("photographer.png")).blob()
          : custom,
        native,
      );
  const res = await tiled(x, w, h, id);
  if (id !== serial || !res) return;
  width = w;
  height = h;
  $("stage").style.aspectRatio = w + " / " + h;
  $("stage").style.width = "min(100%, " + Math.min(1, w / h) * 640 + "px)";
  $("stage").style.marginInline = "auto";
  images = { Bicubic: x, SRCNN: res[0], Residual: res[1] };
  if (source !== "upload") images.Reference = y;
  for (const key of ["before", "after"]) {
    const sel = $(key),
      old = sel.value;
    sel.replaceChildren(
      ...Object.keys(images).map((name) => new Option(name, name)),
    );
    sel.value = images[old]
      ? old
      : key === "after"
        ? "Residual"
        : source === "upload"
          ? "Bicubic"
          : "SRCNN";
  }
  render();
  $("status").textContent =
    (source === "upload" ? "Original " + original + " · " : "") +
    (native ? "2×" : patch ? "Benchmark" : "Simulated") +
    " · " +
    w / 2 +
    " × " +
    h / 2 +
    "  →  " +
    w +
    " × " +
    h +
    "   ·   Grayscale";
  $("export").disabled = false;
}
$("wipe").oninput = () =>
  $("stage").style.setProperty("--split", $("wipe").value + "%");
$("before").onchange = $("after").onchange = render;
$("mode").onchange = $("source").onchange = $("n").oninput = refresh;
$("browse").onclick = () => $("file").click();
$("file").onchange = async () => {
  const file = $("file").files[0];
  if (!file) return;
  try {
    if (file.size > 20e6) throw Error("Choose an image smaller than 20 MB.");
    const bmp = await createImageBitmap(file);
    bmp.close();
    custom = file;
    $("error").textContent = "";
    if (!$("source").querySelector("[value=upload]"))
      $("source").add(new Option("Your image", "upload"));
    $("source").value = "upload";
    await refresh();
  } catch (e) {
    $("error").textContent = e.message;
  }
};
$("export").onclick = () =>
  save($("after").value + ".png", $("right").toDataURL());
init();
