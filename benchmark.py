"""Compare degradation severity on three additional photographs."""

import numpy as np
import pandas as pd
import torch
from skimage import data
from skimage.color import rgb2gray
from experiment import predict, metrics, degrade
from inference import trained


@torch.no_grad()
def benchmark():
    nets = trained()
    rows = []
    for photo in ["astronaut", "coffee", "chelsea"]:
        image = rgb2gray(getattr(data, photo)())
        h, w = image.shape
        patches = np.stack(
            [
                image[r : r + 64, c : c + 64]
                for r in np.linspace(0, h - 64, 4, dtype=int)
                for c in np.linspace(0, w - 64, 4, dtype=int)
            ]
        )
        y = torch.tensor(patches, dtype=torch.float32)[:, None]
        clean = degrade(y)
        noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(19))
        for sigma in [0, 0.04]:
            x = (clean + sigma * noise).clamp(0, 1)
            for name, net in nets.items():
                out = predict(net, x)
                scores = pd.DataFrame(
                    [metrics(a, b) for a, b in zip(out[:, 0].numpy(), y[:, 0].numpy())]
                )
                rows.append(
                    dict(
                        photo=photo,
                        noise=sigma,
                        model=name,
                        PSNR=scores.PSNR.mean(),
                        SSIM=scores.SSIM.mean(),
                    )
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    result = benchmark()
    assert len(result) and not result.isna().any().any()
    result.to_csv("docs/benchmark.csv", index=False, float_format="%.6f", lineterminator="\n")
    print(result.to_string(index=False))
