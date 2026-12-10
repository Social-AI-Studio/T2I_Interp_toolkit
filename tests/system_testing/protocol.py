from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .paths import DEVICE

MODEL_ID = "CompVis/stable-diffusion-v1-4"
MODEL_REVISION = "main"
RESOLUTION = 512
GUIDANCE_SCALE = 7.5
BATCH_SIZE = 1
ABLATION_FACTOR = 0.0
SEED = 40
BASE_STEPS = 20
WINDOWS_20 = [(0, 7), (7, 14), (14, 20)]
WINDOW_NAMES = ["early", "mid", "late"]

CANDIDATE_HEADS = [
    ("unet.down_blocks.0.attentions.0.transformer_blocks.0.attn2", 0),
    ("unet.down_blocks.1.attentions.0.transformer_blocks.0.attn2", 3),
    ("unet.down_blocks.1.attentions.1.transformer_blocks.0.attn2", 7),
    ("unet.down_blocks.2.attentions.0.transformer_blocks.0.attn2", 1),
    ("unet.down_blocks.2.attentions.1.transformer_blocks.0.attn2", 5),
    ("unet.mid_block.attentions.0.transformer_blocks.0.attn2", 2),
    ("unet.up_blocks.1.attentions.0.transformer_blocks.0.attn2", 4),
    ("unet.up_blocks.1.attentions.1.transformer_blocks.0.attn2", 6),
]
STEER_ALPHAS = [1.0, 5.0, 10.0]
STEER_LAYER = "unet.down_blocks.2.attentions.1.transformer_blocks.0.attn2"
PROMPTS = [
    "a photo of a cat sitting on a windowsill",
    "a red sports car on a mountain road",
    "a portrait of a person wearing glasses",
    "a wooden cabin beside a lake at sunrise",
    "a bowl of fruit on a kitchen table",
    "a steam locomotive crossing a stone bridge",
    "a sunflower field under a blue sky",
    "a small sailboat on calm water",
    "a golden retriever running through a park",
    "a medieval castle on a hill",
    "a cup of coffee next to an open book",
    "a city street at night with neon signs",
    "a lighthouse on a rocky coast",
    "a bicycle leaning against a brick wall",
    "a snowy forest path with footprints",
    "a chef preparing food in a restaurant kitchen",
]
STEER_PAIRS = [
    {"pos": "a photo of a person wearing eyeglasses", "neg": "a photo of a person"},
    {"pos": "a portrait of a woman with glasses", "neg": "a portrait of a woman"},
    {"pos": "a man wearing spectacles", "neg": "a man"},
    {"pos": "a close-up of a face with glasses", "neg": "a close-up of a face"},
]


def windows_for_steps(steps: int):
    if steps == BASE_STEPS:
        return list(WINDOWS_20)
    scaled = []
    for start, end in WINDOWS_20:
        s = int(round(start * steps / BASE_STEPS))
        e = int(round(end * steps / BASE_STEPS))
        scaled.append((s, e))
    if scaled[-1][1] != steps:
        scaled[-1] = (scaled[-1][0], steps)
    return scaled


@dataclass
class ValidHead:
    module_path: str
    head_idx: int
    n_heads: int


@dataclass
class Protocol:
    device: str = DEVICE
    prompts: list[str] = field(default_factory=lambda: list(PROMPTS))
    windows: list[tuple[int, int]] = field(default_factory=lambda: list(WINDOWS_20))
    heads: list[ValidHead] = field(default_factory=list)
    alphas: list[float] = field(default_factory=lambda: list(STEER_ALPHAS))
    steps: int = 20
    guidance: float = GUIDANCE_SCALE
    height: int = RESOLUTION
    width: int = RESOLUTION
    dtype: torch.dtype = torch.float16


def make_noise(n_prompts: int, seed: int = SEED) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn((n_prompts, 4, RESOLUTION // 8, RESOLUTION // 8), generator=g, dtype=torch.float32)


def pipeline_kwargs(proto: Protocol, latents: torch.Tensor | None = None) -> dict:
    kw = {
        "num_inference_steps": proto.steps,
        "guidance_scale": proto.guidance,
        "height": proto.height,
        "width": proto.width,
    }
    if latents is not None:
        kw["latents"] = latents
    return kw
