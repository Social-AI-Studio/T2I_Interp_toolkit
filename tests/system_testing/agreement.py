from __future__ import annotations

import json

import torch

from .caa import estimate_caa_direction
from .dreamreader import dr_ablate, dr_baseline, dr_load_model, dr_steer, dr_validate_heads
from .metrics import stats, to_array
from .nnsight_impl import nn_ablate, nn_baseline, nn_load_model, nn_steer, nn_validate_heads
from .paths import ART, DEVICE, dump
from .protocol import CANDIDATE_HEADS, MODEL_ID, MODEL_REVISION, STEER_LAYER, Protocol, make_noise

VEC_PATH = ART / "steering_direction.pt"
NN_CACHE = ART / "nnsight_agreement_cache.pt"


def _proto():
    proto = Protocol(device=DEVICE, steps=4, prompts=["a portrait of a person wearing glasses"])
    noise = make_noise(1)
    return proto, noise


def ensure_steering_vec(model=None) -> torch.Tensor:
    if VEC_PATH.is_file():
        return torch.load(VEC_PATH, map_location="cpu", weights_only=True)
    own = model is None
    if own:
        print(f"Loading DreamReader on {DEVICE} to estimate CAA direction...", flush=True)
        model = dr_load_model(DEVICE)
    print("Estimating CAA direction with t2i_interp.linear_steering.CAA...", flush=True)
    steer_vec = estimate_caa_direction(model, STEER_LAYER, guidance_scale=7.5)
    torch.save(steer_vec.cpu(), VEC_PATH)
    print("vec", tuple(steer_vec.shape), "norm", float(steer_vec.norm()), flush=True)
    if own:
        del model
        torch.cuda.empty_cache()
    return steer_vec


def run_nnsight_agreement() -> dict:
    """NNsight-only generations. DreamReader is not loaded."""
    proto, noise = _proto()
    steer_vec = ensure_steering_vec()
    prompt = proto.prompts[0]
    latents = noise[0:1]
    window = (0, proto.steps)

    print("Loading NNsight...", flush=True)
    nn_model = nn_load_model(DEVICE)
    heads = nn_validate_heads(nn_model, CANDIDATE_HEADS[:1])
    proto.heads = heads
    head = heads[0]

    print("NNsight generations...", flush=True)
    cache = {
        "head": head.__dict__,
        "window": list(window),
        "nn_base": to_array(nn_baseline(nn_model, prompt, latents, proto)),
        "nn_ab": to_array(nn_ablate(nn_model, prompt, latents, proto, head, window)),
        "nn_st": to_array(nn_steer(nn_model, prompt, latents, proto, STEER_LAYER, steer_vec, 5.0, window)),
        "nn_base_lat": to_array(nn_baseline(nn_model, prompt, latents, proto, output_type="latent")),
        "nn_ab_lat": to_array(nn_ablate(nn_model, prompt, latents, proto, head, window, output_type="latent")),
    }
    torch.save(cache, NN_CACHE)
    dump("nnsight_agreement_partial.json", {"head": head.__dict__, "window": list(window), "device": DEVICE})
    del nn_model
    torch.cuda.empty_cache()
    print("wrote", NN_CACHE, flush=True)
    return cache


def run_dreamreader_agreement() -> dict:
    """DreamReader generations, then compare to the saved NNsight cache."""
    if not NN_CACHE.is_file():
        raise FileNotFoundError(f"Run NNsight agreement first; missing {NN_CACHE}")
    nn_cache = torch.load(NN_CACHE, map_location="cpu", weights_only=False)
    proto, noise = _proto()
    steer_vec = ensure_steering_vec()
    prompt = proto.prompts[0]
    latents = noise[0:1]
    window = tuple(nn_cache["window"])

    print(f"Loading DreamReader on {DEVICE}...", flush=True)
    dr_model = dr_load_model(DEVICE)
    heads = dr_validate_heads(dr_model, CANDIDATE_HEADS[:1])
    proto.heads = heads
    head = heads[0]

    print("DreamReader generations...", flush=True)
    dr_base = dr_baseline(dr_model, prompt, latents, proto)
    dr_ab = dr_ablate(dr_model, prompt, latents, proto, head, window)
    dr_st = dr_steer(dr_model, prompt, latents, proto, STEER_LAYER, steer_vec, 5.0, window)
    dr_base2 = dr_baseline(dr_model, prompt, latents, proto)
    dr_base_lat = dr_baseline(dr_model, prompt, latents, proto, output_type="latent")
    dr_ab_lat = dr_ablate(dr_model, prompt, latents, proto, head, window, output_type="latent")

    del dr_model
    torch.cuda.empty_cache()

    agree = {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "device": DEVICE,
        "steps": proto.steps,
        "head": head.__dict__,
        "window": list(window),
        "hook_cleanup_baseline_max_abs": stats(to_array(dr_base), to_array(dr_base2))["max_abs"],
        "images": {
            "baseline": stats(to_array(dr_base), nn_cache["nn_base"]),
            "head_ablation": stats(to_array(dr_ab), nn_cache["nn_ab"]),
            "steering_alpha5": stats(to_array(dr_st), nn_cache["nn_st"]),
        },
        "latents": {
            "baseline": stats(to_array(dr_base_lat), nn_cache["nn_base_lat"]),
            "head_ablation": stats(to_array(dr_ab_lat), nn_cache["nn_ab_lat"]),
        },
    }
    dump("agreement.json", agree)
    print(json.dumps(agree, indent=2))
    return agree


def run_nnsight_then_dreamreader_agreement() -> dict:
    run_nnsight_agreement()
    return run_dreamreader_agreement()
