from __future__ import annotations

import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline

from t2i_interp.t2i import T2IModel
from t2i_interp.utils.T2I.hook import UNetAlterHook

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


def dr_load_model(device: str) -> T2IModel:
    model = T2IModel(
        MODEL_ID,
        automodal=StableDiffusionPipeline,
        device=device,
        dtype=torch.float16,
        safety_checker=None,
        revision=MODEL_REVISION,
    )
    _prep_pipe(model.pipeline, device)
    return model


def dr_validate_heads(model: T2IModel, candidates) -> list[ValidHead]:
    valid = []
    for path, head_idx in candidates:
        acc = model.resolve_accessor(path)
        n_heads = int(getattr(acc.module, "heads"))
        if not (0 <= head_idx < n_heads):
            raise ValueError(f"{path} has {n_heads} heads; {head_idx} is out of range")
        valid.append(ValidHead(module_path=path, head_idx=head_idx, n_heads=n_heads))
    return valid


def _dr_generate(model: T2IModel, prompt: str, latents: torch.Tensor, proto: Protocol, hooks: dict, output_type: str = "pil"):
    kw = pipeline_kwargs(proto, latents=latents.to(device=proto.device, dtype=torch.float16))
    kw["output_type"] = output_type
    return model.run_with_hooks([prompt], hooks=hooks, return_images=True, **kw)


def dr_baseline(model, prompt, latents, proto, output_type="pil"):
    return _dr_generate(model, prompt, latents, proto, hooks={}, output_type=output_type)


def dr_ablate(model, prompt, latents, proto, head: ValidHead, window, output_type="pil"):
    acc = model.resolve_accessor(head.module_path)

    def policy(x, **_):
        return scale_heads(x, head.n_heads, head.head_idx, ABLATION_FACTOR)

    hook = UNetAlterHook(policy=policy, step_index=slice(window[0], window[1]), cfg_cond_only=False)
    return _dr_generate(model, prompt, latents, proto, hooks={acc.module: hook}, output_type=output_type)


def dr_steer(model, prompt, latents, proto, layer_path, vec, alpha, window, output_type="pil"):
    acc = model.resolve_accessor(layer_path)

    def policy(x, **_):
        return add_steering(x, vec, alpha)

    hook = UNetAlterHook(policy=policy, step_index=slice(window[0], window[1]), cfg_cond_only=False)
    return _dr_generate(model, prompt, latents, proto, hooks={acc.module: hook}, output_type=output_type)


def dr_run_ablation(model, proto, noise) -> int:
    n = 0
    total = len(proto.prompts) * len(proto.heads) * len(proto.windows)
    for p_i, prompt in enumerate(proto.prompts):
        latents = noise[p_i : p_i + 1]
        for head in proto.heads:
            for window in proto.windows:
                dr_ablate(model, prompt, latents, proto, head, window)
                n += 1
                if n % 32 == 0 or n == total:
                    print(f"    DreamReader ablation {n}/{total}", flush=True)
    return n


def dr_run_steering(model, proto, noise, vec, layer_path) -> int:
    n = 0
    total = len(proto.prompts) * len(proto.alphas) * len(proto.windows)
    for p_i, prompt in enumerate(proto.prompts):
        latents = noise[p_i : p_i + 1]
        for alpha in proto.alphas:
            for window in proto.windows:
                dr_steer(model, prompt, latents, proto, layer_path, vec, alpha, window)
                n += 1
                if n % 24 == 0 or n == total:
                    print(f"    DreamReader steering {n}/{total}", flush=True)
    return n
