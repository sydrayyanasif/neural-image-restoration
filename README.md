# Restoring detail at 2×

[**Open live demo**](https://sydrayyanasif.github.io/neural-image-restoration/) · [**Benchmark results**](https://sydrayyanasif.github.io/neural-image-restoration/benchmark.html) · [Watch the walkthrough](https://sydrayyanasif.github.io/media/neural-image-restoration.mp4)

Select one of 32 test patches for reference scores. The larger photographer example comes from a training image and is for visual inspection. Uploaded images stay in the browser. Save the right side as a PNG.

- **2× mode** keeps the input shape, fitting large images within 384 × 384 before doubling both dimensions with bicubic interpolation. A 160 × 90 image becomes 320 × 180. The page shows original, working and final dimensions.
- **Square simulation** takes a center crop, scales it to 256 × 256, averages 2 × 2 blocks to form a 128 × 128 input and reconstructs the square. This visual example uses a different degradation from the antialiased test pipeline. Neither upload mode reports reference metrics.

The browser reuses each unique tile origin within a prediction. It uses one forward pass per network for a 64-pixel patch. Smaller images are zero-padded and cropped. The browser check verifies full-patch pixel equality against direct inference and compares a non-square grayscale input tensor with PyTorch to within 0.000002. Browser and Pillow decoding, large-image resizing, rounding and small-image padding can still change final output.

![Sliding comparison of two grayscale reconstructions](docs/preview.png)

Can a small neural network recover more detail than bicubic interpolation under a short CPU training budget?

On 32 held-out patches, **bicubic won** at 40.108 dB PSNR and 0.9554 SSIM. The residual model achieved 40.103 dB and 0.9554. The compact SRCNN variant scored 28.313 dB and 0.8435.

![Experiment comparison](comparison.png)

## Explore the results

Use Python 3.13 in a fresh virtual environment. Run these commands in the repository root. The dashboard starts from the included scores and needs no training run.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Design

```mermaid
flowchart LR
  SourceImages --> Crops --> Downsample --> Upsample --> Networks --> Metrics
```

Train a compact [SRCNN](https://arxiv.org/abs/1501.00092) variant and residual CNN with L1 loss. The degradation operator downsamples each grayscale patch by two with antialiasing and interpolates back to 64 × 64. The interactive demo accepts a photo and shows three 2× reconstructions.

## Data and reproduction

[scikit-image examples](https://scikit-image.org/docs/stable/api/skimage.data.html) · 160 training patches from camera, coins, moon and page. Test patches come from text and clock. The split keeps source images separate. To use your own high-resolution PNGs, place images at least 64 pixels across in data/train and data/test and run python experiment.py --folder data.

```bash
python -m unittest -v
python experiment.py
```

The experiment replaces scores.csv and comparison.png. The default run trains for six epochs on CPU. Set --epochs to adjust the budget. New checkpoints are written to runs/. The dashboard always uses the reference weights in weights/ for interactive inference. Results can vary slightly across machines.

## Interpretation

Six epochs on four training images leave little room to learn a general restoration prior. Overlapping crops are correlated. The results do not establish performance on DIV2K. The direct CNN loses substantial detail. Compare longer schedules across multiple seeds before choosing a model.

## Run with Docker

```bash
docker build -t neural-image-restoration .
docker run --rm -p 127.0.0.1:8501:8501 neural-image-restoration
```

Open [the local dashboard](http://localhost:8501). The included workflow runs unit tests on pushes and pull requests.

## Browser inference

The demo runs both networks on the device using ONNX Runtime Web 1.22.0. See [runtime license](docs/ONNX-LICENSE) and [third-party notices](docs/ONNX-ThirdPartyNotices.txt). To regenerate the model files and example inputs from the included weights, install onnx==1.18.0 and run python export_web.py.

## Reproduce the benchmark

### What changes when images get noisy?

Compare 48 patches from three more photographs. With added noise, SRCNN led on structural similarity while bicubic retained a slight PSNR lead.

```mermaid
flowchart TD
A["Three photos"] --> B["Grayscale crops"] --> C["Bicubic resize"]
C --> D["Clean or noisy"] --> E["Frozen models"] --> F["PSNR and SSIM"]
```

Take a fixed 4 by 4 grid of 64-pixel patches from each of the astronaut, coffee and chelsea photographs. Downsample by two and upsample with bicubic interpolation. Add Gaussian noise with standard deviation 0.04 after upsampling for the second condition. Reuse the original weights.

On clean inputs, bicubic and the residual network differ by less than 0.003 dB on average. With noise, SRCNN raises mean SSIM from 0.566 to 0.751 relative to bicubic, while its PSNR trails by 0.24 dB. Three source photographs offer limited diversity.

Install the project requirements first, then run the following from the repository root.

```bash
python benchmark.py
```

The three additional images come from scikit-image. Use the included reference weights. The run writes [benchmark.csv](docs/benchmark.csv). After a benchmark rerun, use `python test_report.py` to refresh the chart and review the written conclusions. The unit suite checks the displayed values against the CSV.

[Data source · scikit-image sample photographs](https://scikit-image.org/docs/stable/api/skimage.data.html) · [Interactive report](https://sydrayyanasif.github.io/neural-image-restoration/benchmark.html) · [Browser checks](https://github.com/sydrayyanasif/neural-image-restoration/actions/workflows/browser.yml)

The browser workflow uses Playwright to exercise the demo, review mobile widths, change report metrics and download the results. To run locally, install Node.js 22 and run `npm install --no-save --package-lock=false playwright@1.56.1`, `npx playwright install chromium` and `node browser.cjs`.

## Licensing and attribution

Copyright © 2026 Syed Rayyan Ali. No open-source license has been granted for the original code. Third-party materials retain their respective terms.

The sample images come from [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html). The photographer image is the camera sample by Lav Varshney (CC0). See the source catalog for the individual image credits. The web runtime ships with its [ONNX Runtime license](docs/ONNX-LICENSE) and [third-party notices](docs/ONNX-ThirdPartyNotices.txt).
