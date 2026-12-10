from __future__ import annotations

import torch

from t2i_interp.linear_steering import CAA
from t2i_interp.t2i import T2IModel

from .protocol import STEER_LAYER, STEER_PAIRS


def estimate_caa_direction(
    model: T2IModel,
    layer_path: str = STEER_LAYER,
    pairs=None,
    guidance_scale: float = 7.5,
) -> torch.Tensor:
    pairs = pairs or STEER_PAIRS
    acc = model.resolve_accessor(layer_path)
    pos_list, neg_list = [], []
    for pair in pairs:
        for prompt, dest in ((pair["pos"], pos_list), (pair["neg"], neg_list)):
            cache = model.run_with_cache(
                [prompt],
                accessors=[acc],
                all_steps=False,
                num_inference_steps=1,
                guidance_scale=guidance_scale,
            )
            act = cache[acc.attr_name]
            if isinstance(act, dict):
                act = act[max(act)]
            act = act.detach().float()
            dest.append(act.reshape(-1, act.shape[-1]).mean(dim=0).cpu())
    caa = CAA()
    vec = caa.fit(pos_list, neg_list, attr_name=layer_path)
    return vec.squeeze(0).contiguous()
