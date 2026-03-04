import os
import time
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet


REPO_ROOT = Path(__file__).resolve().parent
WEIGHTS_DIR = REPO_ROOT / "weights"
DEFAULT_MODEL_PATH = WEIGHTS_DIR / "RealESRGAN_x4plus.pth"
OUTPUT_DIR = REPO_ROOT / "outputs_gradio"
OUTPUT_DIR.mkdir(exist_ok=True)

# Simple in-process cache so the model loads once.
_MODEL_CACHE = {}


def _load_model(model_path: str, outscale: int, tile: int):
    key = (model_path, outscale, tile)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    # RealESRGAN_x4plus architecture (RRDBNet 23 blocks)
    model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        scale=4
    )

    # device="cpu" forces CPU inference.
    upsampler = RealESRGANer(
        scale=4,
        model_path=model_path,
        model=model,
        tile=tile,
        tile_pad=10,
        pre_pad=0,
        half=False,
        device="cpu",
    )

    _MODEL_CACHE[key] = upsampler
    return upsampler


def upscale_image(img: Image.Image, model_path: str, outscale: float, tile: int):
    if img is None:
        raise gr.Error("Please upload an image.")

    # Validate weights path
    model_path = model_path.strip()
    if model_path == "":
        model_path = str(DEFAULT_MODEL_PATH)

    if not os.path.isfile(model_path):
        raise gr.Error(
            f"Model weights not found at:\n{model_path}\n\n"
            f"Tip: download weights into {WEIGHTS_DIR} (e.g., RealESRGAN_x4plus.pth)."
        )

    # PIL -> numpy (RGB)
    img_rgb = np.array(img.convert("RGB"))

    upsampler = _load_model(model_path=model_path, outscale=int(round(outscale)), tile=tile)

    t0 = time.time()
    output, _ = upsampler.enhance(img_rgb, outscale=outscale)
    dt = time.time() - t0

    out_img = Image.fromarray(output)

    # Save output
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = OUTPUT_DIR / f"upscaled_{ts}.png"
    out_img.save(out_path)

    return out_img, str(out_path), f"{dt:.2f}s (CPU)"


with gr.Blocks(title="Real-ESRGAN Demo (CPU)") as demo:
    gr.Markdown("## Real-ESRGAN Upscale Demo (CPU)\nUpload an image, click **Upscale**. CPU will be slow.")

    with gr.Row():
        inp = gr.Image(type="pil", label="Input image")
        out = gr.Image(type="pil", label="Upscaled output")

    with gr.Row():
        model_path = gr.Textbox(
            label="Model weights path",
            value=str(DEFAULT_MODEL_PATH),
            placeholder=str(DEFAULT_MODEL_PATH),
        )
        outscale = gr.Slider(1, 4, value=4, step=0.5, label="Output scale")
        tile = gr.Slider(0, 512, value=256, step=64, label="Tile (0 disables tiling)")

    with gr.Row():
        btn = gr.Button("Upscale")
        out_path = gr.Textbox(label="Saved output path", interactive=False)
        timing = gr.Textbox(label="Runtime", interactive=False)

    btn.click(
        fn=upscale_image,
        inputs=[inp, model_path, outscale, tile],
        outputs=[out, out_path, timing],
    )

demo.launch()
