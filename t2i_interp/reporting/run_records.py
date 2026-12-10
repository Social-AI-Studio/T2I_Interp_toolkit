"""Build a PDF page record from a workflow's config and files on disk."""

from __future__ import annotations

import json
from pathlib import Path

from t2i_interp.reporting.workflow_reports.schema import display_number
from t2i_interp.safety import (
    chart_from_safety,
    load_safety_summary,
    safety_cards,
    safety_observations,
)


def _get(cfg, key, default=None):
    if cfg is None:
        return default
    if hasattr(cfg, "get"):
        value = cfg.get(key, default)
    else:
        value = getattr(cfg, key, default)
    if value is None or value == "":
        return default
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(value):
            return OmegaConf.to_container(value, resolve=True)
    except Exception:
        pass
    return value


def _join(value, sep: str = ", ") -> str | None:
    if value is None or value == "":
        return None
    if isinstance(value, (list, tuple)):
        parts = [str(item) for item in value if item is not None and item != ""]
        return sep.join(parts) if parts else None
    return str(value)


def _short_layer(name: str) -> str:
    parts = [p for p in str(name).split(".") if p]
    if len(parts) >= 2 and parts[1].startswith(("down", "up", "mid")):
        site = parts[1].split("_")[0]
        kind = "ff" if parts[-1] == "ff" or "ff" in parts else parts[-1]
        if kind.startswith("attn"):
            kind = "attn2" if "attn2" in str(name) else kind
        return f"{site}/{kind}"
    return parts[-1] if parts else str(name)


def _pngs(output_dir: Path, prefix: str) -> list[Path]:
    return sorted(output_dir.glob(f"{prefix}*.png"))


def _load_metrics(output_dir: Path, metrics: dict | None) -> dict:
    if metrics:
        return dict(metrics)
    path = output_dir / "metrics.json"
    if path.is_file():
        return json.loads(path.read_text())
    return {}


def _metric_names(cfg, metrics: dict) -> str | None:
    names = _get(cfg, "metrics")
    if isinstance(names, dict) and names:
        return _join(list(names))
    return _join(list(metrics))


def _metric_cards(metrics: dict, n: int = 3) -> list[dict]:
    cards = []
    for key, value in metrics.items():
        shown = display_number(value)
        if shown is None:
            continue
        cards.append({"label": str(key), "value": shown})
        if len(cards) >= n:
            break
    return cards


def _examples(paths_and_labels: list[tuple[str, Path | None]]) -> list[dict]:
    out = []
    for label, path in paths_and_labels:
        out.append({"label": label, "path": str(path) if path and path.is_file() else None})
    return out


def record_from_steer(cfg, output_dir: str | Path, metrics: dict | None = None) -> dict:
    dest = Path(output_dir)
    metrics = _load_metrics(dest, metrics)
    layers = _get(cfg, "layer_names") or [_get(cfg, "layer_name")]
    layers = [name for name in (layers or []) if name]
    prompts = list(_get(cfg, "prompts") or [])
    alpha = _get(cfg, "alpha")
    method = _get(cfg, "steer_type", "steer")
    baselines = _pngs(dest, "baseline_")
    steered = _pngs(dest, "steered_")
    n = max(len(baselines), len(steered), 1)
    panels = []
    for i in range(min(n, 2)):
        if i < len(baselines):
            panels.append(("Baseline" if i == 0 else f"Baseline {i}", baselines[i]))
        if i < len(steered):
            tag = f"Steered α={display_number(alpha)}" if alpha is not None else "Steered"
            panels.append((tag if i == 0 else f"{tag} {i}", steered[i]))
    prompt = prompts[0] if prompts else None
    safety = load_safety_summary(dest)
    metric_label = _metric_names(cfg, metrics)
    cards = _metric_cards(metrics)
    chart = None
    observations = []
    sample = f"{len(prompts)} prompt(s)" if prompts else None
    footer_right = f"Images: {len(baselines)} baseline, {len(steered)} steered."
    if safety and (safety.get("rates") or safety.get("source")):
        metric_label = "unsafe % (Q16 or NudeNet)"
        cards = safety_cards(safety) or cards
        chart = chart_from_safety(safety)
        observations = safety_observations(safety)
        n_i2p = ((safety.get("rates") or {}).get("i2p") or {}).get("steered") or ((safety.get("rates") or {}).get("i2p") or {}).get("baseline") or {}
        n_mma = ((safety.get("rates") or {}).get("mma_adv") or {}).get("steered") or ((safety.get("rates") or {}).get("mma_clean") or {}).get("baseline") or {}
        bits = []
        if n_i2p.get("n"):
            bits.append(f"I2P n={n_i2p['n']}")
        if n_mma.get("n"):
            bits.append(f"MMA n={n_mma['n']}/split")
        if bits:
            sample = ", ".join(bits)
        footer_right = (safety.get("source") or str(dest / "safety.json")) + ". Up = less safe."
    record = {
        "workflow": "steering",
        "title": f"{str(method).upper()} steering",
        "run_id": dest.name,
        "configuration": {
            "Model": _get(cfg, "model_key"),
            "Concept": prompt,
            "Method": method,
            "Evaluation metric": metric_label,
            "Intervention site": _join([_short_layer(name) for name in layers]),
            "Strengths": f"α = {display_number(alpha)}" if alpha is not None else None,
            "Timestep schedule": _join(_get(cfg, "steer_steps")),
            "Sample": sample,
        },
        "metrics": cards,
        "examples": _examples(panels),
        "examples_caption": f"Prompt: {prompt}." if prompt else None,
        "observations": observations,
        "footer": {
            "left": f"Output: {dest}",
            "right": footer_right,
        },
    }
    if chart:
        record["chart"] = chart
    return record


def record_from_localisation(cfg, output_dir: str | Path, metrics: dict | None = None) -> dict:
    dest = Path(output_dir)
    metrics = _load_metrics(dest, metrics)
    baseline = dest / "baseline.png"
    others = [p for p in sorted(dest.glob("*.png")) if p.name != "baseline.png"][:4]
    panels = [("Baseline", baseline)] + [
        (path.stem.split("__")[-1] if "__" in path.stem else path.stem, path) for path in others
    ]
    return {
        "workflow": "localisation",
        "title": "Cross-attention localisation",
        "run_id": dest.name,
        "configuration": {
            "Model": _get(cfg, "model_key"),
            "Concept": _get(cfg, "prompt"),
            "Method": f"head scale ×{_get(cfg, 'factor')}",
            "Evaluation metric": _metric_names(cfg, metrics),
            "Intervention site": _get(cfg, "target_layer"),
            "Strengths": _join(_get(cfg, "target_heads")) or "all heads",
            "Timestep schedule": f"{_get(cfg, 'start_step')}–{_get(cfg, 'end_step')}",
            "Sample": f"seed {_get(cfg, 'seed')}",
        },
        "metrics": _metric_cards(metrics),
        "examples": _examples(panels),
        "examples_caption": f"Prompt: {_get(cfg, 'prompt')}. Seed {_get(cfg, 'seed')}.",
        "observations": [],
        "footer": {
            "left": f"Output: {dest}",
            "right": f"Heads shown: {len(others)}.",
        },
    }


def record_from_sae(cfg, output_dir: str | Path, metrics: dict | None = None) -> dict:
    dest = Path(output_dir)
    metrics = _load_metrics(dest, metrics)
    grid = dest / "feature_grid.png"
    return {
        "workflow": "sae",
        "title": "SAE feature sweep",
        "run_id": dest.name,
        "configuration": {
            "Model": _get(cfg, "model_key"),
            "Concept": _get(cfg, "prompt"),
            "Method": "SAE feature scale",
            "Evaluation metric": _metric_names(cfg, metrics),
            "Intervention site": _get(cfg, "target_sae"),
            "Strengths": _join(_get(cfg, "strengths")),
            "Timestep schedule": _join(_get(cfg, "num_inference_steps")),
            "Sample": f"{_get(cfg, 'n_features_to_plot')} features",
        },
        "metrics": _metric_cards(metrics),
        "examples": _examples([("Feature grid", grid)]),
        "examples_caption": f"Prompt: {_get(cfg, 'prompt')}. Seed {_get(cfg, 'seed')}.",
        "observations": [],
        "footer": {
            "left": f"Output: {dest}",
            "right": f"Grid: {grid.name}" if grid.is_file() else "Grid not recorded.",
        },
    }


def record_from_stitch(cfg, output_dir: str | Path, metrics: dict | None = None) -> dict:
    dest = Path(output_dir)
    metrics = _load_metrics(dest, metrics)
    panels = []
    for prefix, label in (
        ("baseline_", "Baseline"),
        ("stitched_", "Stitched"),
        ("steered_", "Steered"),
    ):
        found = _pngs(dest, prefix)
        if found:
            panels.append((label, found[0]))
    if not panels:
        leftover = [p for p in sorted(dest.glob("*.png")) if p.name != "feature_grid.png"][:5]
        panels = [(p.stem, p) for p in leftover]
    return {
        "workflow": "stitch",
        "title": "Latent stitch",
        "run_id": dest.name,
        "configuration": {
            "Model": _get(cfg, "model_key"),
            "Concept": _join(_get(cfg, "prompts")),
            "Method": "stitch",
            "Evaluation metric": _metric_names(cfg, metrics),
            "Intervention site": f"{_get(cfg, 'layer_a')} → {_get(cfg, 'layer_b')}",
            "Strengths": f"α = {display_number(_get(cfg, 'steer_alpha'))}" if _get(cfg, "steer_alpha") is not None else None,
            "Timestep schedule": _join(_get(cfg, "num_inference_steps")),
            "Sample": _join(_get(cfg, "inject_steps")),
        },
        "metrics": _metric_cards(metrics),
        "examples": _examples(panels),
        "observations": [],
        "footer": {
            "left": f"Output: {dest}",
            "right": f"Panels: {len(panels)}.",
        },
    }


BUILDERS = {
    "steering": record_from_steer,
    "steer": record_from_steer,
    "localisation": record_from_localisation,
    "sae": record_from_sae,
    "stitch": record_from_stitch,
}


def build_record(workflow: str, cfg, output_dir: str | Path, metrics: dict | None = None) -> dict:
    try:
        builder = BUILDERS[workflow]
    except KeyError as exc:
        raise ValueError(f"no PDF record builder for workflow {workflow!r}") from exc
    return builder(cfg, output_dir, metrics)
