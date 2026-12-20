# Restoring detail at 2×

[**Open live demo**](https://sydrayyanasif.github.io/neural-image-restoration/) · [Watch the walkthrough](https://sydrayyanasif.github.io/media/neural-image-restoration.mp4)

Select one of 32 test patches for reference scores. The larger photographer example comes from a training image and is for visual inspection. Uploaded images stay in the browser, which converts a center crop to 128 × 128 grayscale and reconstructs it at 256 × 256. Save the right side as a PNG.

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
