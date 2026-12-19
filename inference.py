import streamlit as st
import numpy as np
from PIL import Image
import torch
from experiment import models, predict


@st.cache_resource
def trained():
    nets = models()
    for key, model in nets.items():
        if model is not None:
            with np.load("weights/" + key + ".npz", allow_pickle=False) as state:
                model.load_state_dict(
                    {k: torch.from_numpy(state[k]) for k in state.files}
                )
            model.eval()
    return nets


def show():
    st.subheader("Try the bundled reference weights")
    uploaded = st.file_uploader(
        "Grayscale or color input, converted to grayscale", type=["png", "jpg", "jpeg"]
    )
    if uploaded is None:
        return
    image = Image.open(uploaded).convert("L")
    image.thumbnail((384, 384))
    x = torch.tensor(np.asarray(image) / 255, dtype=torch.float32)[None, None]
    x = torch.nn.functional.interpolate(
        x, scale_factor=2, mode="bicubic", align_corners=False
    ).clamp(0, 1)
    with torch.no_grad():
        for col, (name, net) in zip(st.columns(3), trained().items()):
            col.image(predict(net, x)[0, 0].numpy(), caption=name, width="stretch")
