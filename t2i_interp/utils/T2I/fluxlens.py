"""FluxLens-style SAE loading and activation collection for FLUX.1-schnell.

RE-N-Y trained Top-K SAEs on six transformer sites (CC3M prompts, first step,
256^2). ``saevis.ipynb`` in that repo scores CLIP *pooled text* tensors from a
precomputed safetensors store. Flux has no such cache — activations must be
sampled on the fly from the pipeline, matching ``fluxsae.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin, hf_hub_download
from safetensors.torch import load_file

from t2i_interp.utils.T2I.hook import BaseHook
from t2i_interp.utils.trace import TraceDict


# Hugging Face ids + MMDiT hook sites from RE-N-Y/sae README / fluxsae.py.
# Dual-stream transformer_blocks return (text, image); stream 0/1 selects which.
FLUX_SAE_SITES: list[dict[str, Any]] = [
    {
        "name": "single_transformer_blocks.9",
        "hf": "RE-N-Y/cc3m-single_transformer_blocks.9",
        "path": "transformer.single_transformer_blocks.9",
        "stream": None,
        "lens": "single_transformer_blocks.9",
    },
    {
        "name": "single_transformer_blocks.37",
        "hf": "RE-N-Y/cc3m-single_transformer_blocks.37",
        "path": "transformer.single_transformer_blocks.37",
        "stream": None,
        "lens": "single_transformer_blocks.37",
    },
    {
        "name": "transformer_blocks.0-0",
        "hf": "RE-N-Y/cc3m-transformer_blocks.0-0",
        "path": "transformer.transformer_blocks.0",
        "stream": 0,
        "lens": "transformer_blocks.0-0",
    },
    {
        "name": "transformer_blocks.0-1",
        "hf": "RE-N-Y/cc3m-transformer_blocks.0-1",
        "path": "transformer.transformer_blocks.0",
        "stream": 1,
        "lens": "transformer_blocks.0-1",
    },
    {
        "name": "transformer_blocks.18-0",
        "hf": "RE-N-Y/cc3m-transformer_blocks.18-0",
        "path": "transformer.transformer_blocks.18",
        "stream": 0,
        "lens": "transformer_blocks.18-0",
    },
    {
        "name": "transformer_blocks.18-1",
        "hf": "RE-N-Y/cc3m-transformer_blocks.18-1",
        "path": "transformer.transformer_blocks.18",
        "stream": 1,
        "lens": "transformer_blocks.18-1",
    },
]


class TopkSparseAutoencoder(nn.Module, PyTorchModelHubMixin):
    """RE-N-Y Top-K SAE (same layout as autoencoder.py in RE-N-Y/sae)."""

    def __init__(self, features: int, pages: int, k: int, sample=None):
        super().__init__()
        self.features = features
        self.pages = pages
        self.k = k
        self.encoder = nn.Linear(features, pages)
        self.encoder.bias.data.zero_()
        self.decoder = nn.Linear(pages, features, bias=False)
        self.bias = nn.Parameter(torch.zeros(features))

    def encode(self, x: torch.Tensor, return_topk: bool = False):
        post = nn.functional.relu(self.encoder(x - self.bias))
        tops = post.topk(self.k, sorted=False, dim=-1)
        buf = torch.zeros_like(post)
        encoded = buf.scatter_(dim=-1, index=tops.indices, src=tops.values)
        if return_topk:
            return encoded, tops.values, tops.indices
        return encoded

    def decode(self, x: torch.Tensor):
        return self.decoder(x) + self.bias

    def forward(self, x: torch.Tensor, output_features: bool = False):
        z = self.encode(x)
        recon = self.decode(z)
        return (recon, z) if output_features else recon


def load_flux_sae(repo_id: str, device: str, dtype: torch.dtype = torch.bfloat16) -> TopkSparseAutoencoder:
    """Load a RE-N-Y Flux SAE without leaving extra fp32 Hub copies in RAM."""
    cfg_path = hf_hub_download(repo_id, "config.json")
    import json

    with open(cfg_path) as f:
        cfg = json.load(f)
    weight_path = hf_hub_download(repo_id, "model.safetensors")
    raw = load_file(weight_path, device="cpu")
    sae = TopkSparseAutoencoder(cfg["features"], cfg["pages"], cfg["k"])
    sae.load_state_dict({k: (v.to(dtype) if v.is_floating_point() else v) for k, v in raw.items()})
    del raw
    return sae.to(device=device).eval()


class _StoreHook(BaseHook):
    """Keep the raw module output (tensor or (text, image) tuple)."""

    last: Any = None

    def on_forward(self, module, inputs, output):
        self.last = output
        return None


def _select_stream(output: Any, stream: int | None) -> torch.Tensor:
    if isinstance(output, (tuple, list)):
        idx = 0 if stream is None else int(stream)
        return output[idx]
    return output


def collect_flux_site_acts(
    model,
    prompts: list[str],
    *,
    height: int = 256,
    width: int = 256,
    num_inference_steps: int = 1,
    guidance_scale: float = 0.0,
    max_sequence_length: int = 256,
    seed: int = 0,
) -> tuple[list, dict[str, torch.Tensor]]:
    """Generate once; capture first-step activations at all unique Flux SAE paths."""
    unique_paths = list(dict.fromkeys(s["path"] for s in FLUX_SAE_SITES))
    stores = {p: _StoreHook(step_index=0) for p in unique_paths}
    resolved = {model.resolve_accessor(p).module: stores[p] for p in unique_paths}

    device = str(model.device)
    gen = torch.Generator(device=device).manual_seed(seed) if device.startswith("cuda") else torch.Generator().manual_seed(seed)
    model.pipeline.set_progress_bar_config(disable=True)
    with torch.no_grad():
        with TraceDict(list(resolved.keys()), resolved):
            out = model.pipeline(
                prompts,
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                max_sequence_length=max_sequence_length,
                generator=gen,
            )
    images = out.images
    acts: dict[str, torch.Tensor] = {}
    for site in FLUX_SAE_SITES:
        raw = stores[site["path"]].last
        if raw is None:
            raise RuntimeError(f"No activation captured at {site['path']}")
        x = _select_stream(raw, site["stream"]).detach()
        acts[site["name"]] = x.cpu()
    return images, acts


@dataclass
class FeatureHits:
    feature: int
    values: torch.Tensor  # (topk,)
    example_idx: torch.Tensor  # (topk,)


def encode_pooled(
    sae: TopkSparseAutoencoder,
    acts: torch.Tensor,
    device: str,
    chunk: int = 256,
) -> torch.Tensor:
    """(B, ..., d) -> pooled SAE codes (B, pages). Mean over tokens; encode in chunks."""
    d_in = sae.features
    if acts.shape[-1] != d_in:
        raise ValueError(f"expected last dim {d_in}, got {tuple(acts.shape)}")
    dtype = next(sae.parameters()).dtype
    flat = acts.reshape(acts.shape[0], -1, d_in)
    b, ntok, _ = flat.shape
    acc = torch.zeros(b, sae.pages, device=device, dtype=torch.float32)
    tokens = flat.reshape(-1, d_in)
    n = tokens.shape[0]
    for i in range(0, n, chunk):
        sl = tokens[i : i + chunk].to(device=device, dtype=dtype)
        z = sae.encode(sl).float()
        rows = torch.arange(i, i + sl.shape[0], device=device) // ntok
        acc.index_add_(0, rows, z)
        del z, sl
    acc /= ntok
    return acc


def top_features_and_examples(
    codes: torch.Tensor,
    *,
    n_features: int = 8,
    n_examples: int = 4,
) -> list[FeatureHits]:
    """codes: (B, pages). Rank features by max activation; keep top examples each."""
    max_per_feat = codes.max(dim=0).values
    feat_idx = torch.topk(max_per_feat, k=min(n_features, codes.shape[1])).indices
    hits = []
    for f in feat_idx.tolist():
        vals, idx = torch.topk(codes[:, f], k=min(n_examples, codes.shape[0]))
        hits.append(FeatureHits(feature=f, values=vals.cpu(), example_idx=idx.cpu()))
    return hits
