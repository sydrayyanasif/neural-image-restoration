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
function paint(canvas, n, pixels) {
  canvas.width = canvas.height = n;
  let ctx = canvas.getContext("2d"),
    im = ctx.createImageData(n, n);
  for (let i = 0; i < n * n; i++) {
    const c = pixels(i);
    if (typeof c === "number") im.data.fill(c * 255, i * 4, i * 4 + 3);
    else im.data.set(c, i * 4);
    im.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(im, 0, 0);
}

let images = {},
  n = 64,
  custom;
async function prepare(file) {
  const bmp = await createImageBitmap(file),
    s = Math.min(bmp.width, bmp.height);
  const c = document.createElement("canvas");
  c.width = c.height = 256;
  const ctx = c.getContext("2d");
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
  const pixels = ctx.getImageData(0, 0, 256, 256).data;
  const target = Float32Array.from(
    { length: 65536 },
    (_, i) =>
      (0.299 * pixels[4 * i] +
        0.587 * pixels[4 * i + 1] +
        0.114 * pixels[4 * i + 2]) /
      255,
  );
  const low = Float32Array.from({ length: 16384 }, (_, i) => {
    let k = 512 * Math.floor(i / 128) + 2 * (i % 128);
    return (target[k] + target[k + 1] + target[k + 256] + target[k + 257]) / 4;
  });
  const kernel = (x) =>
    x <= 1
      ? 1.25 * x ** 3 - 2.25 * x * x + 1
      : -0.75 * x ** 3 + 3.75 * x * x - 6 * x + 3;
  const clamp = (x) => Math.min(127, Math.max(0, x));
  const up = Float32Array.from({ length: 65536 }, (_, i) => {
    let x = (i % 256) / 2 - 0.25,
      y = Math.floor(i / 256) / 2 - 0.25,
      value = 0;
    for (let a = Math.floor(x) - 1; a <= Math.floor(x) + 2; a++)
      for (let b = Math.floor(y) - 1; b <= Math.floor(y) + 2; b++)
        value +=
          kernel(Math.abs(x - a)) *
          kernel(Math.abs(y - b)) *
          low[128 * clamp(b) + clamp(a)];
    return Math.max(0, Math.min(1, value));
  });
  return [up, target];
}
// Stitch interior pixels with an 8-pixel context halo around each tile.
async function tiled(x, size, id) {
  const result = models.map(() => new Float32Array(x.length));
  for (let r = 0; r < size; r += 48)
    for (let c = 0; c < size; c += 48) {
      if (id !== serial) return null;
      const a = Math.min(size - 64, Math.max(0, r - 8)),
        b = Math.min(size - 64, Math.max(0, c - 8));
      const tile = Float32Array.from(
        { length: 4096 },
        (_, i) => x[(a + (i >> 6)) * size + b + (i % 64)],
      );
      const outputs = await predict(tile);
      for (let j = r; j < Math.min(size, r + 48); j++)
        for (let k = c; k < Math.min(size, c + 48); k++)
          for (let h = 0; h < 2; h++)
            result[h][j * size + k] = Math.max(
              0,
              Math.min(1, outputs[h][(j - a) * 64 + k - b]),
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
  paint($("left"), n, (i) => images[a][i]);
  paint($("right"), n, (i) => images[b][i]);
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
    size = patch ? 64 : 256;
  $("status").textContent = "Reconstructing…";
  $("export").disabled = true;
  $("patch").hidden = !patch;
  $("case").value = j + 1;
  const [x, y] = patch
    ? [
        cases.slice(j * 8192, j * 8192 + 4096),
        cases.slice(j * 8192 + 4096, j * 8192 + 8192),
      ]
    : await prepare(
        source === "photo"
          ? await (await fetch("photographer.png")).blob()
          : custom,
      );
  const res = await tiled(x, size, id);
  if (id !== serial || !res) return;
  n = size;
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
    n / 2 + " × " + n / 2 + "  →  " + n + " × " + n + "   ·   Grayscale";
  $("export").disabled = false;
}
$("wipe").oninput = () =>
  $("stage").style.setProperty("--split", $("wipe").value + "%");
$("before").onchange = $("after").onchange = render;
$("source").onchange = $("n").oninput = refresh;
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
