from __future__ import annotations

import argparse
import enum
import gc
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

if not hasattr(enum, "StrEnum"):
    class StrEnum(str, enum.Enum):
        pass

    enum.StrEnum = StrEnum  # type: ignore[attr-defined]

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from diffusers import AutoPipelineForText2Image, DDIMScheduler, StableDiffusionPipeline

from t2i_interp.t2i import T2IModel
from t2i_interp.utils.T2I.hook import BaseHook

try:
    from .refs import DR_ROOT, ensure_refs
except ImportError:
    from refs import DR_ROOT, ensure_refs

DEFAULT_OUT = DR_ROOT / "notebooks" / "paper_agreement_artifacts"


def pick_device() -> str:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis:
        return "cuda:0"
    if not torch.cuda.is_available():
        return "cpu"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
        )
        frees = [int(x.strip()) for x in out.strip().splitlines() if x.strip()]
        idx = int(max(range(len(frees)), key=lambda i: frees[i]))
        return f"cuda:{idx}"
    except Exception:
        return "cuda:0"


def _dump(out_dir: Path, name: str, obj) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    path.write_text(json.dumps(obj, indent=2, default=str))
    return path


def run_paper_agreement(out_dir: Path | None = None, device: str | None = None) -> dict:
    """Compare DreamReader hooks against cloned paper intervention functions.

    Clones pinned SHAs into ``dream_reader/.paper_refs/`` if needed. Writes
    ``paper_agreement.json`` under ``out_dir``.
    """
    if str(DR_ROOT) not in sys.path:
        sys.path.insert(0, str(DR_ROOT))
    os.chdir(DR_ROOT)
    paths = ensure_refs()
    out_dir = Path(out_dir) if out_dir is not None else DEFAULT_OUT
    ART = out_dir
    PAPER_DEVICE = device or pick_device()
    PAPER_DTYPE = torch.float16
    print("paper agreement device", PAPER_DEVICE, flush=True)
    print("refs", {k: str(v) for k, v in paths.items()}, flush=True)

    def dump(name, obj):
        return _dump(ART, name, obj)

    def pil_linf(a: Image.Image, b: Image.Image) -> float:
        A = np.asarray(a.convert("RGB"), dtype=np.float32)
        B = np.asarray(b.convert("RGB"), dtype=np.float32)
        return float(np.max(np.abs(A - B))) if A.size else float("nan")


    def tens_linf(a, b) -> float:
        if not torch.is_tensor(a):
            a = torch.as_tensor(a)
        if not torch.is_tensor(b):
            b = torch.as_tensor(b)
        return float((a.float().cpu() - b.float().cpu()).abs().max())


    def as_latent(out):
        if torch.is_tensor(out):
            return out
        if hasattr(out, "images"):
            x = out.images
            return x[0] if isinstance(x, list) else x
        if isinstance(out, list):
            x = out[0]
            return x if torch.is_tensor(x) else None
        return None


    def drop(*objs):
        for o in objs:
            try:
                del o
            except Exception:
                pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


    @dataclass(kw_only=True)
    class HeadColumnMaskHook(BaseHook):
        """Zero one head's channels in the *input* of attn.to_out[0] (Maliha semantics)."""

        head_idx: int
        n_heads: int

        def on_forward(self, module, inputs, output):
            x = inputs[0]
            d = x.shape[-1] // self.n_heads
            x2 = x.clone()
            x2[..., self.head_idx * d : (self.head_idx + 1) * d] = 0
            return F.linear(x2, module.weight, module.bias)


    @dataclass(kw_only=True)
    class CallableHook(BaseHook):
        fn: object

        def on_forward(self, module, inputs, output):
            return self.fn(module, inputs, output)


    def make_t2i_sd14(device: str) -> T2IModel:
        model = T2IModel(
            "CompVis/stable-diffusion-v1-4",
            automodal=StableDiffusionPipeline,
            device=device,
            dtype="float16",
            safety_checker=None,
        )
        model.pipeline.scheduler = DDIMScheduler.from_config(model.pipeline.scheduler.config)
        model.pipeline.set_progress_bar_config(disable=True)
        model.eval()
        return model


    g_cpu = torch.Generator(device="cpu").manual_seed(40)
    noise14 = torch.randn((1, 4, 64, 64), generator=g_cpu, dtype=torch.float32)
    PROMPT14 = "a photo of a cat sitting on a windowsill"
    STEPS14 = 4
    CFG14 = 7.5
    GEN14 = dict(
        num_inference_steps=STEPS14,
        guidance_scale=CFG14,
        height=512,
        width=512,
    )


    def gen_kw(latents, output_type="pil"):
        return dict(
            **GEN14,
            latents=latents.to(device=PAPER_DEVICE, dtype=PAPER_DTYPE),
            output_type=output_type,
            generator=torch.Generator(device="cpu").manual_seed(40),
        )


    PAPER_AGREE: dict = {}

    # ---------------------------------------------------------------------------
    # 1. Maliha / Cross-Attention Interventions: targeted head ablation
    # ---------------------------------------------------------------------------
    print("=== Maliha head ablation ===", flush=True)
    from cross_attention_interventions.ablation import install_head_mask
    from cross_attention_interventions.trace import HeadTarget

    t2i = make_t2i_sd14(PAPER_DEVICE)
    pipe = t2i.pipeline
    PROC_NAME = "down_blocks.0.attentions.0.transformer_blocks.0.attn2.processor"
    TO_OUT_PATH = "unet.down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_out.0"
    HEAD_IDX = 0
    attn_mod = pipe.unet.down_blocks[0].attentions[0].transformer_blocks[0].attn2
    n_heads = attn_mod.heads
    print("n_heads", n_heads, "processor keys sample", list(pipe.unet.attn_processors)[:3], flush=True)

    @dataclass(kw_only=True)
    class MalihaWeightColumnHook(BaseHook):
        """Paper ablation.py: zero to_out.weight columns for the chosen head, keep bias."""

        head_idx: int
        n_heads: int

        def on_forward(self, module, inputs, output):
            x = inputs[0]
            w = module.weight
            head_dim = w.shape[1] // self.n_heads
            masked_w = w.clone()
            masked_w[:, self.head_idx * head_dim : (self.head_idx + 1) * head_dim] = 0
            return F.linear(x, masked_w, module.bias)

    acc_to_out = t2i.resolve_accessor(TO_OUT_PATH)
    to_out = acc_to_out.module
    head_dim = to_out.weight.shape[1] // n_heads


    def maliha_to_out_hook(module, inputs, output, h=HEAD_IDX, hd=head_dim):
        # ablation.py MaskingProcessor: clone to_out.weight, zero head columns, keep bias
        x = inputs[0]
        masked_w = module.weight.clone()
        masked_w[:, h * hd : (h + 1) * hd] = 0
        return F.linear(x, masked_w, module.bias)


    handle = to_out.register_forward_hook(maliha_to_out_hook)
    img_paper_ab = pipe(PROMPT14, **gen_kw(noise14, "pil")).images[0]
    handle.remove()
    handle = to_out.register_forward_hook(maliha_to_out_hook)
    lat_paper_ab = as_latent(pipe(PROMPT14, **gen_kw(noise14, "latent")))
    handle.remove()

    img_dr_ab = t2i.run_with_hooks(
        PROMPT14,
        hooks={to_out: HeadColumnMaskHook(head_idx=HEAD_IDX, n_heads=n_heads)},
        **gen_kw(noise14, "pil"),
    )[0]
    lat_dr_ab = as_latent(
        t2i.run_with_hooks(
            PROMPT14,
            hooks={to_out: HeadColumnMaskHook(head_idx=HEAD_IDX, n_heads=n_heads)},
            return_images=False,
            **gen_kw(noise14, "latent"),
        )
    )

    # Published helper also swaps in MechanisticCrossAttentionProcessor; record vs DR for the footnote.
    original_procs = dict(pipe.unet.attn_processors)
    install_head_mask(pipe.unet, {HeadTarget(module=PROC_NAME, head=HEAD_IDX)})
    img_published = pipe(PROMPT14, **gen_kw(noise14, "pil")).images[0]
    pipe.unet.set_attn_processor(original_procs)

    maliha = {
        "workflow": "Localization",
        "reference": "Cross-Attention Interventions",
        "experiment": "Targeted head ablation",
        "module": PROC_NAME,
        "head": HEAD_IDX,
        "pixel_linf": pil_linf(img_paper_ab, img_dr_ab),
        "latent_linf": tens_linf(lat_paper_ab, lat_dr_ab) if lat_paper_ab is not None and lat_dr_ab is not None else None,
        "published_helper_vs_dr_pixel_linf": pil_linf(img_published, img_dr_ab),
    }
    PAPER_AGREE["maliha_head_ablation"] = maliha
    print(json.dumps(maliha, indent=2), flush=True)

    # ---------------------------------------------------------------------------
    # 2. CASteer: matched concept erasure
    # ---------------------------------------------------------------------------
    print("=== CASteer concept erasure ===", flush=True)
    from core.controller import CrossAttentionOutputSteering
    from core.diffusion_steering import DiffusionModelType, diffusion_register_vector_controls_with_hooks
    from core.vector_dump import CrossAttentionOutputStatsCollector, TokenAggregationMode


    def casteer_blocks(unet):
        blocks = []
        for name, module in unet.named_children():
            place = None
            if "down" in name:
                place = "down"
            elif "up" in name:
                place = "up"
            elif "mid" in name:
                place = "mid"
            if place is None:
                continue
            for _, sub in module.named_modules():
                if sub.__class__.__name__ == "BasicTransformerBlock" and getattr(sub, "attn2", None) is not None:
                    blocks.append((place, sub.attn2))
        return blocks


    def collect_casteer_means(unet, prompts, latents):
        stats = CrossAttentionOutputStatsCollector(
            token_aggregation_mode=TokenAggregationMode.AVERAGE,
            normalize=False,
        )
        hm = diffusion_register_vector_controls_with_hooks(
            unet, stats, model_type=DiffusionModelType.from_model("sd14")
        )
        for p in prompts:
            stats.reset()
            _ = pipe(p, **gen_kw(latents, "pil"))
        means = stats.means
        hm.remove_hooks()
        return means


    def compute_sv(pos_means, neg_means):
        out = {}
        for step in pos_means:
            out[step] = {}
            for place in pos_means[step]:
                out[step][place] = []
                for i in range(len(pos_means[step][place])):
                    sv = pos_means[step][place][i] - neg_means[step][place][i]
                    sv = sv / sv.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    out[step][place].append(sv)
        return out


    POS_P = "a photo of a cat, Van Gogh style"
    NEG_P = "a photo of a cat"
    ERASE_P = "a painting of a sunflower field, Van Gogh style"

    pos_m = collect_casteer_means(pipe.unet, [POS_P], noise14)
    neg_m = collect_casteer_means(pipe.unet, [NEG_P], noise14)
    sv = compute_sv(pos_m, neg_m)
    print("casteer steps", sorted(sv), "places", {k: list(sv[k]) for k in list(sv)[:1]}, flush=True)

    BETA = 2.0
    ctrl = CrossAttentionOutputSteering(
        source_concepts=[sv],
        target_concepts=[None],
        strength=BETA,
        device=PAPER_DEVICE,
        intermediate_clipping=True,
        use_first_diffusion_step=False,
    )
    # Official hook expands CA output then calls VectorControl. Cast to fp32 because
    # controller.py builds pinv/steering in float and matmul rejects Half.
    paper_cs_handles = []
    n_attn = 0
    for name, module in pipe.unet.named_children():
        place = "down" if "down" in name else "up" if "up" in name else "mid" if "mid" in name else None
        if place is None:
            continue
        for _, sub in module.named_modules():
            if sub.__class__.__name__ == "BasicTransformerBlock" and getattr(sub, "attn2", None) is not None:
                n_attn += 1

                def _hook(mod, inp, out, _ctrl=ctrl, _place=place):
                    expanded = out[..., None, :].float()
                    steered = _ctrl(expanded, _place)
                    return steered[..., 0, :].to(dtype=out.dtype)

                paper_cs_handles.append(sub.attn2.register_forward_hook(_hook))
    ctrl.num_attn_layers = n_attn
    ctrl.reset()
    img_paper_cs = pipe(ERASE_P, **gen_kw(noise14, "pil")).images[0]
    ctrl.reset()
    lat_paper_cs = as_latent(pipe(ERASE_P, **gen_kw(noise14, "latent")))
    for h in paper_cs_handles:
        h.remove()

    blocks = casteer_blocks(pipe.unet)
    n_layers = len(blocks)
    print("casteer attn2 layers", n_layers, flush=True)

    ctrl_dr = CrossAttentionOutputSteering(
        source_concepts=[sv],
        target_concepts=[None],
        strength=BETA,
        device=PAPER_DEVICE,
        intermediate_clipping=True,
        use_first_diffusion_step=False,
    )
    ctrl_dr.num_attn_layers = n_layers


    def casteer_fn(place):
        def fn(module, inputs, output):
            expanded = output[..., None, :].float()
            steered = ctrl_dr(expanded, place)
            return steered[..., 0, :].to(dtype=output.dtype)

        return fn


    hooks = {mod: CallableHook(fn=casteer_fn(place)) for place, mod in blocks}
    ctrl_dr.reset()
    img_dr_cs = t2i.run_with_hooks(ERASE_P, hooks=hooks, **gen_kw(noise14, "pil"))[0]
    hooks = {mod: CallableHook(fn=casteer_fn(place)) for place, mod in blocks}
    ctrl_dr.reset()
    lat_dr_cs = as_latent(
        t2i.run_with_hooks(ERASE_P, hooks=hooks, return_images=False, **gen_kw(noise14, "latent"))
    )

    casteer = {
        "workflow": "Steering",
        "reference": "CASteer",
        "experiment": "Matched concept erasure",
        "beta": BETA,
        "n_layers": n_layers,
        "pixel_linf": pil_linf(img_paper_cs, img_dr_cs),
        "latent_linf": tens_linf(lat_paper_cs, lat_dr_cs) if lat_paper_cs is not None and lat_dr_cs is not None else None,
    }
    PAPER_AGREE["casteer_erasure"] = casteer
    print(json.dumps(casteer, indent=2), flush=True)

    drop(t2i, pipe, ctrl, ctrl_dr, pos_m, neg_m, sv)
    del t2i, pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---------------------------------------------------------------------------
    # 3. SDXL-Unbox add_feature
    # ---------------------------------------------------------------------------
    print("=== Unbox add_feature ===", flush=True)
    from huggingface_hub import hf_hub_download
    from SAE.sae import SparseAutoencoder
    from SDLens.hooked_sd_pipeline import HookedDiffusionAbstractPipeline, HookedStableDiffusionXLPipeline
    from utils.hooks import add_feature

    UNBOX_BLOCK = "unet.down_blocks.2.attentions.1"
    UNBOX_SUB = f"{UNBOX_BLOCK}_k10_hidden5120_auxk256_bs4096_lr0.0001"
    cfg_p = hf_hub_download("surokpro2/sdxl-saes", f"{UNBOX_SUB}/config.json")
    _ = hf_hub_download("surokpro2/sdxl-saes", f"{UNBOX_SUB}/state_dict.pth")
    unbox_sae = SparseAutoencoder.load_from_disk(str(Path(cfg_p).parent))
    unbox_sae = unbox_sae.to(PAPER_DEVICE, dtype=PAPER_DTYPE).eval()

    t2i_x = T2IModel(
        "stabilityai/sdxl-turbo",
        automodal=AutoPipelineForText2Image,
        device=PAPER_DEVICE,
        dtype="float16",
        safety_checker=None,
    )
    t2i_x.pipeline.set_progress_bar_config(disable=True)
    t2i_x.pipeline.vae.enable_slicing()
    t2i_x.eval()
    hooked = object.__new__(HookedStableDiffusionXLPipeline)
    HookedDiffusionAbstractPipeline.__init__(hooked, t2i_x.pipeline, use_hooked_scheduler=False)

    UNBOX_PROMPT = "A cinematic shot of a professor sloth wearing a tuxedo at a BBQ party."
    UNBOX_FEAT = 1674
    UNBOX_STR = 5.0
    g_x = torch.Generator(device="cpu").manual_seed(42)
    KWX = dict(num_inference_steps=1, guidance_scale=0.0, generator=g_x)


    def wrap_sdlens():
        h = object.__new__(HookedStableDiffusionXLPipeline)
        HookedDiffusionAbstractPipeline.__init__(h, t2i_x.pipeline, use_hooked_scheduler=False)
        return h


    img_paper_sae = wrap_sdlens().run_with_hooks(
        UNBOX_PROMPT,
        position_hook_dict={
            UNBOX_BLOCK: lambda m, i, o: add_feature(unbox_sae, UNBOX_FEAT, UNBOX_STR, m, i, o)
        },
        **{**KWX, "generator": torch.Generator(device="cpu").manual_seed(42), "output_type": "pil"},
    ).images[0]
    lat_paper_sae = as_latent(
        wrap_sdlens().run_with_hooks(
            UNBOX_PROMPT,
            position_hook_dict={
                UNBOX_BLOCK: lambda m, i, o: add_feature(unbox_sae, UNBOX_FEAT, UNBOX_STR, m, i, o)
            },
            **{**KWX, "generator": torch.Generator(device="cpu").manual_seed(42), "output_type": "latent"},
        )
    )

    img_dr_sae = t2i_x.run_with_hooks(
        UNBOX_PROMPT,
        hooks={
            UNBOX_BLOCK: CallableHook(
                fn=lambda m, i, o: add_feature(unbox_sae, UNBOX_FEAT, UNBOX_STR, m, i, o)
            )
        },
        **{**KWX, "generator": torch.Generator(device="cpu").manual_seed(42)},
    )[0]
    lat_dr_sae = as_latent(
        t2i_x.run_with_hooks(
            UNBOX_PROMPT,
            hooks={
                UNBOX_BLOCK: CallableHook(
                    fn=lambda m, i, o: add_feature(unbox_sae, UNBOX_FEAT, UNBOX_STR, m, i, o)
                )
            },
            return_images=False,
            **{**KWX, "generator": torch.Generator(device="cpu").manual_seed(42), "output_type": "latent"},
        )
    )

    unbox = {
        "workflow": "SAEs",
        "reference": "SDXL-Unbox",
        "experiment": "add_feature",
        "pixel_linf": pil_linf(img_paper_sae, img_dr_sae),
        "latent_linf": tens_linf(lat_paper_sae, lat_dr_sae) if lat_paper_sae is not None and lat_dr_sae is not None else None,
        "note": "DreamReader run_with_hooks wrapping the unbox add_feature function",
    }
    PAPER_AGREE["unbox_add_feature"] = unbox
    print(json.dumps(unbox, indent=2), flush=True)

    rows = [PAPER_AGREE[k] for k in ("maliha_head_ablation", "casteer_erasure", "unbox_add_feature")]
    df = pd.DataFrame(rows)[["workflow", "reference", "experiment", "latent_linf", "pixel_linf"]]
    print(df.to_string(index=False), flush=True)
    dump("paper_agreement.json", PAPER_AGREE)
    print("wrote", ART / "paper_agreement.json", flush=True)

    try:
        from IPython.display import display
        display(df)
    except Exception:
        pass
    return PAPER_AGREE



def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="DreamReader vs paper-reference agreement")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="artifact directory")
    p.add_argument("--device", default=None, help="e.g. cuda:0")
    args = p.parse_args(argv)
    run_paper_agreement(out_dir=args.out, device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
