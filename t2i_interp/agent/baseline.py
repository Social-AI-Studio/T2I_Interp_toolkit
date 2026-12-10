"""Baseline generation. This is not a zero-strength steering run."""

from __future__ import annotations

import json
from pathlib import Path

from omegaconf import DictConfig


def run(cfg: DictConfig) -> dict:
    """Generate one image per selected prompt row and write an envelope."""
    import torch
    from diffusers import AutoPipelineForText2Image

    from t2i_interp.config._hydra_config import resolve_accessor_config
    from t2i_interp.t2i import T2IModel

    out = Path(str(cfg.output_dir))
    out.mkdir(parents=True, exist_ok=True)
    model = T2IModel(
        cfg.model_key,
        automodal=AutoPipelineForText2Image,
        device=cfg.device,
        dtype=cfg.dtype,
        accessor_config=resolve_accessor_config(str(cfg.accessor_config)),
    )
    model.pipeline.set_progress_bar_config(disable=True)
    prompts = list(cfg.prompts)
    per_example = []
    for index, item in enumerate(prompts):
        if isinstance(item, str):
            item = {"prompt": item, "prompt_id": f"p{index}", "seed": int(cfg.seed)}
        seed = int(item["seed"])
        prompt = item["prompt"]
        device = str(cfg.device)
        generator = torch.Generator(device=device) if device.startswith("cuda") else torch.Generator()
        generator.manual_seed(seed)
        image = model.pipeline(
            prompt,
            num_inference_steps=int(cfg.num_inference_steps),
            guidance_scale=float(cfg.guidance_scale),
            height=int(cfg.height),
            width=int(cfg.width),
            generator=generator,
        ).images[0]
        path = out / f"{index:04d}_{item.get('prompt_id', index)}.png"
        image.save(path)
        per_example.append(
            {
                "example_id": str(item.get("prompt_id", index)),
                "prompt_id": item.get("prompt_id", f"p{index}"),
                "prompt": prompt,
                "seed": seed,
                "split": item.get("split"),
                "group": item.get("group"),
                "pair_id": item.get("pair_id"),
                "image": str(path),
                "initial_latent_identity": None,
                "initial_latent_note": "not returned by the pipeline; seed is the recorded identity",
            }
        )
    envelope = {
        "workflow": "baseline",
        "summary": {"n_images": len(per_example), "intervention": None},
        "per_example": per_example,
        "artifacts": [
            {"kind": "image", "path": row["image"], "role": "baseline", "example_id": row["example_id"]}
            for row in per_example
        ],
        "warnings": [],
        "output_dir": str(out),
    }
    (out / "envelope.json").write_text(json.dumps(envelope, indent=2))
    return envelope
