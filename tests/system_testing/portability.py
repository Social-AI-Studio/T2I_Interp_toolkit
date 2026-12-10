from __future__ import annotations

from pathlib import Path

import torch
from diffusers import AutoPipelineForText2Image

from t2i_interp.t2i import T2IModel
from t2i_interp.utils.T2I.hook import UNetAlterHook

from .caa import estimate_caa_direction
from .ops import add_steering, scale_heads
from .paths import ART, DEVICE, dump
from .protocol import SEED, STEER_PAIRS

MODEL_CONFIGS = {
    "sd14": {
        "model_key": "CompVis/stable-diffusion-v1-4",
        "dtype": "float16",
        "guidance_scale": 7.5,
        "height": 512,
        "width": 512,
        "num_inference_steps": 4,
        "target_layer": "unet.down_blocks.1.attentions.0.transformer_blocks.0.attn2",
        "steer_layer": "unet.down_blocks.2.attentions.1.transformer_blocks.0.attn2",
        "cli_override": "model_key=CompVis/stable-diffusion-v1-4",
    },
    "sd15": {
        "model_key": "runwayml/stable-diffusion-v1-5",
        "dtype": "float16",
        "guidance_scale": 7.5,
        "height": 512,
        "width": 512,
        "num_inference_steps": 4,
        "target_layer": "unet.down_blocks.1.attentions.0.transformer_blocks.0.attn2",
        "steer_layer": "unet.down_blocks.2.attentions.1.transformer_blocks.0.attn2",
        "cli_override": "model_key=runwayml/stable-diffusion-v1-5",
    },
    "sdxl": {
        "model_key": "stabilityai/stable-diffusion-xl-base-1.0",
        "dtype": "float16",
        "guidance_scale": 7.5,
        "height": 1024,
        "width": 1024,
        "num_inference_steps": 4,
        "target_layer": "unet.down_blocks.1.attentions.0.transformer_blocks.0.attn2",
        "steer_layer": "unet.down_blocks.1.attentions.0.transformer_blocks.0.attn2",
        "cli_override": "model_key=stabilityai/stable-diffusion-xl-base-1.0",
    },
    "sdxl_turbo": {
        "model_key": "stabilityai/sdxl-turbo",
        "dtype": "float16",
        "guidance_scale": 0.0,
        "height": 512,
        "width": 512,
        "num_inference_steps": 4,
        "target_layer": "unet.down_blocks.1.attentions.0.transformer_blocks.0.attn2",
        "steer_layer": "unet.down_blocks.1.attentions.0.transformer_blocks.0.attn2",
        "cli_override": "model_key=stabilityai/sdxl-turbo",
    },
}


def _load_t2i(cfg: dict) -> T2IModel:
    model = T2IModel(
        cfg["model_key"],
        automodal=AutoPipelineForText2Image,
        device=DEVICE,
        dtype=torch.float16,
        safety_checker=None,
    )
    model.pipeline.set_progress_bar_config(disable=True)
    if hasattr(model.pipeline, "safety_checker"):
        model.pipeline.safety_checker = None
    if hasattr(model.pipeline, "unet"):
        model.pipeline.unet.set_default_attn_processor()
    return model


def run_ablation_experiment(cfg: dict, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = _load_t2i(cfg)
    acc = model.resolve_accessor(cfg["target_layer"])
    n_heads = int(acc.module.heads)
    g = torch.Generator(device="cpu").manual_seed(SEED)
    kw = dict(
        num_inference_steps=cfg["num_inference_steps"],
        guidance_scale=cfg["guidance_scale"],
        height=cfg["height"],
        width=cfg["width"],
        generator=g,
    )
    baseline = model.pipeline("a photo of a cat", **kw).images[0]
    baseline.save(out_dir / "baseline.png")

    def policy(x, **_):
        return scale_heads(x, n_heads, 0, 0.0)

    hook = UNetAlterHook(policy=policy, step_index=slice(0, cfg["num_inference_steps"]), cfg_cond_only=False)
    g = torch.Generator(device="cpu").manual_seed(SEED)
    kw["generator"] = g
    ablated = model.run_with_hooks(["a photo of a cat"], hooks={acc.module: hook}, **kw)[0]
    ablated.save(out_dir / "ablated_h0.png")
    n_png = len(list(out_dir.glob("*.png")))
    del model
    torch.cuda.empty_cache()
    return {"completed": n_png >= 2, "n_images": n_png, "n_heads": n_heads, "layer": cfg["target_layer"]}


def run_steering_experiment(cfg: dict, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = _load_t2i(cfg)
    vec = estimate_caa_direction(model, cfg["steer_layer"], pairs=STEER_PAIRS[:2], guidance_scale=cfg["guidance_scale"])
    g = torch.Generator(device="cpu").manual_seed(SEED)
    kw = dict(
        num_inference_steps=cfg["num_inference_steps"],
        guidance_scale=cfg["guidance_scale"],
        height=cfg["height"],
        width=cfg["width"],
        generator=g,
    )
    baseline = model.pipeline("a photo of a person", **kw).images[0]
    baseline.save(out_dir / "baseline.png")
    acc = model.resolve_accessor(cfg["steer_layer"])

    def policy(x, **_):
        return add_steering(x, vec, 5.0)

    hook = UNetAlterHook(policy=policy, step_index=slice(0, cfg["num_inference_steps"]), cfg_cond_only=False)
    g = torch.Generator(device="cpu").manual_seed(SEED)
    kw["generator"] = g
    steered = model.run_with_hooks(["a photo of a person"], hooks={acc.module: hook}, **kw)[0]
    steered.save(out_dir / "steered.png")
    n_png = len(list(out_dir.glob("*.png")))
    del model
    torch.cuda.empty_cache()
    return {
        "completed": n_png >= 2,
        "n_images": n_png,
        "vec_shape": list(vec.shape),
        "layer": cfg["steer_layer"],
    }


def run_portability() -> list[dict]:
    port_rows = []
    for name, cfg in MODEL_CONFIGS.items():
        print(f"=== portability {name} ===", flush=True)
        ablate_dir = ART / "portability" / name / "ablation"
        steer_dir = ART / "portability" / name / "steer"
        row = {
            "model": name,
            "configuration": cfg["cli_override"],
            "experiment_script_changes": "none (same notebook functions; only MODEL_CONFIGS entry changes)",
            "model_key": cfg["model_key"],
        }
        try:
            row["ablation"] = run_ablation_experiment(cfg, ablate_dir)
            print("  ablation", row["ablation"], flush=True)
        except Exception as exc:
            row["ablation"] = {"completed": False, "error": f"{type(exc).__name__}: {exc}"}
            print("  ablation FAIL", row["ablation"], flush=True)
            torch.cuda.empty_cache()
        try:
            row["steering"] = run_steering_experiment(cfg, steer_dir)
            print("  steering", row["steering"], flush=True)
        except Exception as exc:
            row["steering"] = {"completed": False, "error": f"{type(exc).__name__}: {exc}"}
            print("  steering FAIL", row["steering"], flush=True)
            torch.cuda.empty_cache()
        port_rows.append(row)
    dump("portability.json", port_rows)
    return port_rows
