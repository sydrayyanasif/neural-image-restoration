const { chromium } = require("playwright"),
  http = require("http"),
  fs = require("fs"),
  path = require("path"),
  assert = require("node:assert/strict");
const root = path.resolve("docs");
const server = http.createServer((req, res) => {
  const file = path.resolve(
    root,
    "." + req.url.split("?")[0].replace(/\/$/, "/index.html"),
  );
  if (
    !file.startsWith(root + path.sep) ||
    !fs.existsSync(file) ||
    !fs.statSync(file).isFile()
  ) {
    res.writeHead(404);
    res.end();
    return;
  }
  res.setHeader(
    "Content-Type",
    {
      ".js": "text/javascript",
      ".mjs": "text/javascript",
      ".wasm": "application/wasm",
      ".html": "text/html",
      ".png": "image/png",
      ".css": "text/css",
      ".json": "application/json",
    }[path.extname(file)] || "application/octet-stream",
  );
  fs.createReadStream(file).pipe(res);
});
(async () => {
  let browser;
  try {
    const live = process.argv.includes("live");
    if (!live) await new Promise((r) => server.listen(0, "127.0.0.1", r));
    const url = live
      ? "https://sydrayyanasif.github.io/neural-image-restoration/"
      : "http://127.0.0.1:" + server.address().port + "/";
    browser = await chromium.launch({
      channel: process.env.BROWSER_CHANNEL,
      headless: true,
    });
    const p = await browser.newPage({ viewport: { width: 1240, height: 820 } }),
      errors = [];
    p.on("pageerror", (e) => errors.push(e.message));
    const download = async (id) => {
      const [d] = await Promise.all([p.waitForEvent("download"), p.click(id)]);
      assert(fs.statSync(await d.path()).size > 50);
    };
    async function widths() {
      for (let width of [390, 320, 800, 1240]) {
        await p.setViewportSize({ width, height: 820 });
        const actual = await p.evaluate(
          () => document.documentElement.scrollWidth,
        );
        assert(actual <= width + 1, "overflow " + actual + " vs " + width);
      }
    }
    const started = Date.now();
    assert((await p.goto(url, { timeout: 60000 })).ok());
    await p.waitForSelector("#metrics div", { timeout: 60000 });
    console.log("Cold page to photographer metrics (ms)", Date.now() - started);
    await p.fill("#wipe", "73");
    await p.evaluate(() => {
      window.runCount = 0;
      for (const net of nets) {
        const infer = net.run.bind(net);
        net.run = (...args) => {
          window.runCount++;
          return infer(...args);
        };
      }
    });
    await p.selectOption("#source", "patch");
    await p.waitForFunction(() =>
      document.querySelector("#metrics").textContent.includes("31.986"),
    );
    assert.equal(
      await p.evaluate(() => window.runCount),
      2,
      "one call per model on a 64px patch",
    );
    const result = await p.evaluate(async () => {
      const patch = images.Bicubic;
      const start = performance.now();
      const direct = await predict(patch);
      const directMs = performance.now() - start;
      const next = performance.now();
      const repeat = await tiled(patch, 64, 64, serial);
      return {
        directMs,
        warmTiledMs: performance.now() - next,
        exact: direct.every((a, m) =>
          a.every((v, i) => Math.max(0, Math.min(1, v)) === repeat[m][i]),
        ),
      };
    });
    assert(result.exact);
    console.log("Patch parity", result);
    await p.selectOption("#after", "SRCNN");
    await p.setInputFiles("#file", "docs/photographer.png");
    await p.getByText(/No reference score/).waitFor();
    await download("#export");
    const fixture = await p.evaluate(() => {
      const canvas = document.createElement("canvas");
      canvas.width = 5;
      canvas.height = 3;
      const ctx = canvas.getContext("2d");
      for (let i = 0; i < 15; i++) {
        const c = (i * 59) % 256;
        ctx.fillStyle = "rgb(" + [c, c, c].join(",") + ")";
        ctx.fillRect(i % 5, Math.floor(i / 5), 1, 1);
      }
      return canvas.toDataURL().split(",")[1];
    });
    await p.setInputFiles("#file", {
      name: "fixture.png",
      mimeType: "image/png",
      buffer: Buffer.from(fixture, "base64"),
    });
    await p.getByText(/Original 5 × 3.*10 × 6/).waitFor();
    const tensor = await p.evaluate(() => Array.from(images.Bicubic));
    // PyTorch interpolate on (arange(15)*59%256).reshape(1,1,3,5)/255
    // with scale_factor=2, mode=bicubic, align_corners=False and clamping.
    const expected = [
      0.0, 0.028156, 0.138419, 0.283931, 0.377926, 0.511581, 0.598131, 0.778799,
      0.946967, 1.0, 0.004871, 0.07356, 0.183824, 0.329335, 0.42333, 0.568704,
      0.678692, 0.748683, 0.734559, 0.727727, 0.077757, 0.146446, 0.25671,
      0.402221, 0.496216, 0.660892, 0.809482, 0.697181, 0.382812, 0.193689,
      0.17932, 0.248009, 0.358272, 0.503784, 0.597779, 0.774173, 0.946201,
      0.723223, 0.226562, 0.0, 0.252206, 0.320895, 0.431158, 0.57667, 0.670665,
      0.844577, 1.0, 0.812102, 0.354044, 0.077681, 0.29761, 0.366299, 0.476562,
      0.622074, 0.716069, 0.888741, 1.0, 0.865502, 0.426746, 0.162102,
    ];
    assert.equal(tensor.length, expected.length);
    assert(tensor.every((v, i) => Math.abs(v - expected[i]) < 0.000002));
    assert.deepEqual(
      await p.locator("#right").evaluate((c) => [c.width, c.height]),
      [10, 6],
    );
    await p.selectOption("#mode", "simulate");
    await p.getByText(/Simulated.*256 × 256/).waitFor();
    await p.getByText(/No reference score/).waitFor();
    await widths();
    assert.equal(await p.innerText("#error"), "");
    await p.locator('a[href="benchmark.html"]').first().click();
    await p.waitForSelector("#chart b");
    const initial = await p.innerText("#chart");
    await p.selectOption("#metric", "1");
    assert.notEqual(initial, await p.innerText("#chart"));
    await widths();
    await download("a[download]");
    assert.deepEqual(errors, []);
    console.log("PASS neural-image-restoration", url);
  } finally {
    if (browser) await browser.close();
    server.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
