from __future__ import annotations

import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline
from nnsight.modeling.diffusion import DiffusionModel

from .ops import add_steering, scale_heads
from .protocol import (
    ABLATION_FACTOR,
    MODEL_ID,
    MODEL_REVISION,
    Protocol,
    ValidHead,
    pipeline_kwargs,
)


def _prep_pipe(pipe, device: str):
    pipe.to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.unet.set_default_attn_processor()
    pipe.set_progress_bar_config(disable=True)
    if hasattr(pipe, "safety_checker"):
        pipe.safety_checker = None
    return pipe


def _nn_pipe(model: DiffusionModel):
    if getattr(model, "pipeline", None) is not None:
        return model.pipeline
    return model._model.pipeline


def nn_load_model(device: str) -> DiffusionModel:
    model = DiffusionModel(
        MODEL_ID,
        automodel=StableDiffusionPipeline,
        dispatch=True,
        torch_dtype=torch.float16,
        revision=MODEL_REVISION,
        safety_checker=None,
    )
    pipe = _nn_pipe(model)
    _prep_pipe(pipe, device)
    return model


def _nn_resolve(model: DiffusionModel, path: str):
    obj = model
    for part in path.split("."):
        obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
    return obj


def nn_validate_heads(model: DiffusionModel, candidates) -> list[ValidHead]:
    valid = []
    for path, head_idx in candidates:
        n_heads = int(_nn_resolve(model, path).heads)
        if not (0 <= head_idx < n_heads):
            raise ValueError(f"{path} has {n_heads} heads; {head_idx} is out of range")
        valid.append(ValidHead(module_path=path, head_idx=head_idx, n_heads=n_heads))
    return valid


def nn_baseline(model, prompt, latents, proto, output_type="pil"):
    kw = pipeline_kwargs(proto, latents=latents.to(device=proto.device, dtype=torch.float16))
    kw["output_type"] = output_type
    with model.generate(prompt, **kw) as tracer:
        result = tracer.result.save()
    return result.images


def nn_ablate(model, prompt, latents, proto, head: ValidHead, window, output_type="pil"):
    layer = _nn_resolve(model, head.module_path)
    start, end = window
    kw = pipeline_kwargs(proto, latents=latents.to(device=proto.device, dtype=torch.float16))
    kw["output_type"] = output_type
    with model.generate(prompt, **kw) as tracer:
        for _step in tracer.iter[start:end]:
            hs = layer.output
            layer.output = scale_heads(hs, head.n_heads, head.head_idx, ABLATION_FACTOR)
        result = tracer.result.save()
    return result.images


def nn_steer(model, prompt, latents, proto, layer_path, vec, alpha, window, output_type="pil"):
    layer = _nn_resolve(model, layer_path)
    start, end = window
    kw = pipeline_kwargs(proto, latents=latents.to(device=proto.device, dtype=torch.float16))
    kw["output_type"] = output_type
    with model.generate(prompt, **kw) as tracer:
        for _step in tracer.iter[start:end]:
            hs = layer.output
            layer.output = add_steering(hs, vec, alpha)
        result = tracer.result.save()
    return result.images


def nn_run_ablation(model, proto, noise) -> int:
    n = 0
    total = len(proto.prompts) * len(proto.heads) * len(proto.windows)
    for p_i, prompt in enumerate(proto.prompts):
        latents = noise[p_i : p_i + 1]
        for head in proto.heads:
            for window in proto.windows:
                nn_ablate(model, prompt, latents, proto, head, window)
                n += 1
                if n % 32 == 0 or n == total:
                    print(f"    NNsight ablation {n}/{total}", flush=True)
    return n


def nn_run_steering(model, proto, noise, vec, layer_path) -> int:
    n = 0
    total = len(proto.prompts) * len(proto.alphas) * len(proto.windows)
    for p_i, prompt in enumerate(proto.prompts):
        latents = noise[p_i : p_i + 1]
        for alpha in proto.alphas:
            for window in proto.windows:
                nn_steer(model, prompt, latents, proto, layer_path, vec, alpha, window)
                n += 1
                if n % 24 == 0 or n == total:
                    print(f"    NNsight steering {n}/{total}", flush=True)
    return n
