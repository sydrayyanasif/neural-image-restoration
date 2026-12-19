from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F


def conv(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(b, b, 3, padding=1),
        nn.ReLU(),
    )


from skimage import data
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            conv(1, 16), conv(16, 16), nn.Conv2d(16, 1, 3, padding=1)
        )

    def forward(self, x):
        return x + self.net(x)


def models():
    return {
        "Bicubic": None,
        "SRCNN": nn.Sequential(
            nn.Conv2d(1, 32, 9, padding=4),
            nn.ReLU(),
            nn.Conv2d(32, 16, 1),
            nn.ReLU(),
            nn.Conv2d(16, 1, 5, padding=2),
        ),
        "Residual": Residual(),
    }


def objective(p, y):
    return F.l1_loss(p, y)


def predict(net, x):
    return x if net is None else net(x).clamp(0, 1)


def metrics(p, y):
    return dict(
        PSNR=peak_signal_noise_ratio(y, p, data_range=1),
        SSIM=structural_similarity(y, p, data_range=1),
    )


def degrade(y):
    low = F.interpolate(y, scale_factor=0.5, mode="bicubic", antialias=True)
    return F.interpolate(
        low, size=y.shape[-2:], mode="bicubic", align_corners=False
    ).clamp(0, 1)


def dataset(folder=None):
    rng = np.random.default_rng(27)

    def crops(images, n):
        result = []
        for im in images:
            h, w = im.shape
            for i in range(n):
                r, c = rng.integers([h - 63, w - 63])
                result.append(im[r : r + 64, c : c + 64])
        return result

    if folder:

        def read(part):
            for f in sorted((folder / part).glob("*.png")):
                yield np.asarray(Image.open(f).convert("L"))

        train, test = crops(read("train"), 4), crops(read("test"), 3)
    else:
        train = crops([data.camera(), data.coins(), data.moon(), data.page()], 40)
        test = crops([data.text(), data.clock()], 16)
    if not train or len(test) < 3:
        raise ValueError("Need PNG files in train and test")
    y = torch.tensor(np.stack(train + test), dtype=torch.float32)[:, None] / 255
    return degrade(y), y, len(train)


def run(epochs=6, folder=None):
    torch.set_num_threads(2)
    torch.manual_seed(27)
    x, y, split = dataset(folder)
    rows = []
    images = {"Input": x[split:], "Target": y[split:]}
    for name, net in models().items():
        if net is not None:
            opt = torch.optim.Adam(net.parameters(), lr=0.003)
            for _ in range(epochs):
                for ids in torch.randperm(split).split(8):
                    opt.zero_grad()
                    loss = objective(net(x[ids]), y[ids])
                    loss.backward()
                    opt.step()
            net.eval()
            Path("runs").mkdir(exist_ok=True)
            torch.save(net.state_dict(), f"runs/{name}.pt")
        with torch.no_grad():
            pred = predict(net, x[split:])
        images[name] = pred
        for i, (p, t) in enumerate(zip(pred, y[split:])):
            rows.append(
                dict(model=name, sample=i, **metrics(p[0].numpy(), t[0].numpy()))
            )
    fig, axes = plt.subplots(3, len(images), figsize=(12, 7), squeeze=False)
    for j, (key, arr) in enumerate(images.items()):
        for i in range(3):
            ax = axes[i, j]
            ax.imshow(arr[i, 0], cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            if i == 0:
                ax.set_title(key)
    fig.tight_layout()
    fig.savefig("comparison.png", dpi=120)
    plt.close(fig)
    df = pd.DataFrame(rows)
    df.to_csv("scores.csv", index=False)
    print(df.groupby("model").mean().drop(columns="sample"))
    return df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    run(args.epochs, args.folder)
