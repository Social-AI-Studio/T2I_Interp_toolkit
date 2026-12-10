"""Allowlisted config composition. Caller Hydra targets never reach a runner."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from omegaconf import OmegaConf

from t2i_interp.agent.capabilities import AGENT_FIELDS, METRIC_REGISTRY, RUNNER_FIELDS, SAE_SPEC_KEYS
from t2i_interp.agent.errors import AgentError

_COMPOSE_LOCK = threading.Lock()
_BASE_CACHE: dict[str, dict] = {}

_HYDRA_CONFIG = {
    "steer": "steer/run",
    "localise": "localisation/run",
    "sae": "sae/run",
    "stitch": "stitch/run",
}

_BASELINE_DEFAULTS = {
    "model_key": "runwayml/stable-diffusion-v1-5",
    "device": "cuda:0",
    "dtype": "float16",
    "accessor_config": "modules_to_pick.yaml",
    "num_inference_steps": 30,
    "guidance_scale": 7.5,
    "height": 512,
    "width": 512,
    "seed": 0,
    "prompts": [],
    "metrics": None,
}


def _reject_dangerous(value, path: str) -> None:
    if isinstance(value, str):
        if "${" in value:
            raise AgentError(f"{path} contains a Hydra resolver; those are not accepted")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key) in {"_target_", "_partial_target_", "_args_"} or str(key).startswith("_target"):
                raise AgentError(f"{path}.{key} is an executable config target; pass a registered name")
            _reject_dangerous(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_dangerous(item, f"{path}[{index}]")
        return
    if not isinstance(value, (int, float, bool, type(None))):
        raise AgentError(f"{path} has unsupported type {type(value).__name__}")


def _json_safe(value, path: str):
    _reject_dangerous(value, path)
    try:
        json.dumps(value)
    except TypeError as exc:
        raise AgentError(f"{path} is not JSON data") from exc
    return value


def base_config(workflow: str) -> dict:
    if workflow == "baseline":
        return dict(_BASELINE_DEFAULTS)
    if workflow not in _HYDRA_CONFIG:
        raise AgentError(f"unknown workflow {workflow!r}")
    with _COMPOSE_LOCK:
        cached = _BASE_CACHE.get(workflow)
        if cached is not None:
            return json.loads(json.dumps(cached))
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra

        from t2i_interp.config._hydra_config import config_dir

        GlobalHydra.instance().clear()
        with initialize_config_dir(version_base=None, config_dir=config_dir()):
            cfg = compose(config_name=_HYDRA_CONFIG[workflow])
        container = OmegaConf.to_container(cfg, resolve=True)
        container.pop("hydra", None)
        _BASE_CACHE[workflow] = container
        GlobalHydra.instance().clear()
        return json.loads(json.dumps(container))


def _metric_nodes(names: list, extensions: dict) -> dict:
    nodes = {}
    for name in names:
        if name in METRIC_REGISTRY:
            nodes[name] = {"_target_": METRIC_REGISTRY[name]["target"]}
            continue
        ext = extensions.get(name)
        if ext is None:
            raise AgentError(f"metric {name!r} is not registered")
        if ext["status"] == "syntax_error":
            raise AgentError(f"extension {name!r} failed validation")
        nodes[name] = {
            "_target_": "t2i_interp.agent.extensions.RegisteredExtensionScorer",
            "extension_id": ext["id"],
        }
    return nodes


def _check_sites(workflow: str, merged: dict, errors: list[str]) -> None:
    accessor = str(merged.get("accessor_config") or "")
    flux = "flux" in accessor
    model_key = str(merged.get("model_key") or "")
    if "FLUX" in model_key.upper() and not flux:
        errors.append("Flux model_key requires accessor_config=modules_to_pick_flux.yaml")
    if flux and "stable-diffusion" in model_key:
        errors.append("Stable Diffusion model_key is paired with the Flux accessor file")
    layers = []
    for key in ("layer_names", "layer_name", "target_layer", "layer_a", "layer_b"):
        value = merged.get(key)
        if isinstance(value, str):
            layers.append(value)
        elif isinstance(value, list):
            layers.extend(str(item) for item in value)
    for layer in layers:
        unet = layer.startswith("unet.") or "down_blocks" in layer or "up_blocks" in layer or "mid_block" in layer
        transformer = layer.startswith("transformer.") or layer.startswith("single_transformer")
        if flux and unet and not transformer:
            errors.append(f"{layer!r} is a UNet site; Flux accessors will not resolve it")
        if not flux and transformer:
            errors.append(f"{layer!r} is a Flux site; use accessor_config=modules_to_pick_flux.yaml")
    if workflow == "sae":
        activation = merged.get("activation_dim")
        saes = merged.get("saes") or {}
        if isinstance(saes, dict):
            for name, spec in saes.items():
                if not isinstance(spec, dict):
                    errors.append(f"saes.{name} must be a mapping")
                    continue
                extra = set(spec) - SAE_SPEC_KEYS
                if extra:
                    errors.append(f"saes.{name} has unsupported keys {sorted(extra)}")
                input_dim = spec.get("input_dim")
                if activation is not None and input_dim is not None and int(activation) != int(input_dim):
                    errors.append(
                        f"SAE {name} input_dim={input_dim} does not match activation_dim={activation}"
                    )
                path = spec.get("path")
                if not path or not Path(str(path)).is_file():
                    errors.append(f"SAE checkpoint for {name!r} is missing ({path})")


def select_rows(dataset: dict, config: dict) -> tuple[list[dict], list[str]]:
    errors = []
    rows = list(dataset.get("rows") or [])
    split = config.get("split")
    if split:
        rows = [row for row in rows if row.get("split") == split]
    wanted = config.get("prompt_ids")
    if wanted:
        wanted_set = set(wanted)
        rows = [row for row in rows if row.get("prompt_id") in wanted_set]
        found = {row.get("prompt_id") for row in rows}
        missing = wanted_set - found
        if missing:
            errors.append(f"prompt_ids not in this dataset version: {sorted(missing)}")
    if not rows:
        errors.append("no dataset rows selected")
    return rows, errors


def validate_config(
    workflow: str,
    config: dict,
    dataset: dict | None,
    *,
    extensions: dict,
    study: dict,
    images_used: int,
    has_baseline: bool,
    has_zero: bool,
    split_access: list[dict],
) -> dict:
    if workflow not in RUNNER_FIELDS:
        raise AgentError(f"unknown workflow {workflow!r}")
    config = _json_safe(config or {}, "config")
    unknown = set(config) - RUNNER_FIELDS[workflow] - AGENT_FIELDS
    errors = [f"unsupported field {name!r} for {workflow}" for name in sorted(unknown)]
    if "output_dir" in config:
        errors.append("output_dir is assigned by the service")
    warnings: list[str] = []
    merged = base_config(workflow)
    runner_cfg = {key: value for key, value in config.items() if key in RUNNER_FIELDS[workflow]}
    if "metrics" in runner_cfg:
        metrics = runner_cfg["metrics"]
        if not isinstance(metrics, list) or not all(isinstance(item, str) for item in metrics):
            errors.append("metrics must be a list of registered names, not Hydra nodes")
            runner_cfg.pop("metrics")
        else:
            try:
                runner_cfg["metrics"] = _metric_nodes(metrics, extensions)
            except AgentError as exc:
                errors.append(str(exc))
                runner_cfg.pop("metrics", None)
    if workflow == "sae" and "saes" in runner_cfg:
        try:
            _reject_dangerous(runner_cfg["saes"], "saes")
        except AgentError as exc:
            errors.append(str(exc))
    merged.update({key: value for key, value in runner_cfg.items() if key != "metrics" or isinstance(value, dict)})
    if isinstance(runner_cfg.get("metrics"), dict):
        merged["metrics"] = runner_cfg["metrics"]

    rows: list[dict] = []
    if dataset is None:
        errors.append("dataset_id is required so prompts and seeds are versioned")
    else:
        rows, row_errors = select_rows(dataset, config)
        errors.extend(row_errors)
    if workflow in {"localise", "sae"} and len(rows) > 1:
        errors.append(f"{workflow} accepts one prompt per run; create one experiment per row")
    if workflow in {"steer", "stitch"} and not config.get("training_dataset_id"):
        errors.append(
            f"{workflow} trains from a dataset before it generates; "
            "link training_dataset_id. The default runner dataset is not assumed to match this study."
        )
    _check_sites(workflow, merged, errors)

    prompt_payload = [
        {
            "prompt": row["prompt"],
            "id": row["prompt_id"],
            "prompt_id": row["prompt_id"],
            "seed": int(row["seed"]),
            "split": row.get("split"),
            "group": row.get("group"),
            "pair_id": row.get("pair_id"),
        }
        for row in rows
    ]
    if workflow == "baseline":
        merged["prompts"] = prompt_payload
    elif workflow == "steer":
        merged["prompts"] = prompt_payload
        if prompt_payload and merged.get("seed") is None:
            merged["seed"] = int(prompt_payload[0]["seed"])
        warnings.append(
            "t2i-steer fits a direction from dataset_name, then generates cfg.prompts. "
            "Those are different sources; both are stored. Random directions are not simulated."
        )
    elif workflow == "stitch":
        merged["prompts"] = [row["prompt"] for row in prompt_payload]
        warnings.append("t2i-stitch trains a mapper from dataset_name before generation.")
    elif workflow in {"localise", "sae"} and len(prompt_payload) == 1:
        merged["prompt"] = prompt_payload[0]["prompt"]
        merged["seed"] = int(prompt_payload[0]["seed"])

    estimate = _estimate(workflow, merged, prompt_payload)
    policy = (study or {}).get("evaluation_policy") or {}
    required = set(policy.get("required_controls") or [])
    block_controls = bool(policy.get("block_on_missing_controls"))

    def control(name: str, ok: bool, detail: str) -> None:
        if ok or name not in required and name not in {"matched_baseline", "zero_strength"}:
            if not ok and name in {"matched_baseline", "zero_strength"} and workflow != "baseline":
                warnings.append(detail)
            return
        if not ok:
            (errors if block_controls else warnings).append(detail)

    if workflow != "baseline":
        control(
            "matched_baseline",
            has_baseline,
            "no succeeded baseline run in this study yet",
        )
    if workflow == "steer":
        is_zero = float(merged.get("alpha") or 0) == 0.0
        control("zero_strength", has_zero or is_zero, "no zero-strength steer run recorded")
    if workflow == "localise":
        is_identity = float(merged.get("factor") if merged.get("factor") is not None else 0) == 1.0
        control("zero_strength", has_zero or is_identity, "no identity (factor=1) localisation run recorded")
    if "random_direction" in required or "random_feature" in required:
        message = "random-direction and random-feature controls are not implemented; they are not simulated"
        (errors if block_controls else warnings).append(message)

    split = config.get("split")
    if split:
        prior_eval = [row for row in split_access if row["split"] == split and row["purpose"] == "evaluation"]
        if prior_eval:
            warnings.append(
                f"split {split!r} was already used for evaluation; this experiment marks it as used for development"
            )
    budget = (study or {}).get("max_images")
    projected = images_used + int(estimate["images"]) + int(estimate.get("training_images") or 0)
    if budget is not None and projected > int(budget):
        errors.append(
            f"estimated {projected} images exceeds study budget {budget} ({images_used} already used)"
        )

    # Drop non-runner bookkeeping before the runner sees the config.
    resolved = {key: value for key, value in merged.items() if key not in {"hydra"}}
    if isinstance(resolved.get("wandb"), dict):
        resolved["wandb"] = dict(resolved["wandb"])
        resolved["wandb"]["project"] = None
    if isinstance(resolved.get("report"), dict):
        resolved["report"] = dict(resolved["report"])
        resolved["report"]["pdf"] = False
    resolved["_selected_rows"] = prompt_payload
    ok = not errors
    return {
        "ok": ok,
        "errors": errors,
        "warnings": warnings,
        "estimate": estimate,
        "resolved": resolved,
        "selected_rows": prompt_payload,
    }


def _estimate(workflow: str, merged: dict, rows: list[dict]) -> dict:
    n = len(rows)
    training = 0
    notes = ["Sampling unit is one example (prompt_id, seed), not a spatial site."]
    if workflow == "baseline":
        images = n
    elif workflow == "steer":
        images = n * (2 if merged.get("use_baseline", True) else 1)
        training = int(merged.get("max_samples") or 0)
        notes.append("training_images counts the runner's max_samples cap, not a measured step count.")
    elif workflow == "localise":
        heads = merged.get("target_heads")
        n_heads = len(list(heads)) if isinstance(heads, list) else 1
        if heads is None:
            notes.append("target_heads is null; head count is known only after the model loads. Estimate uses 1.")
        images = n * (1 + n_heads)
    elif workflow == "sae":
        strengths = merged.get("strengths") or []
        n_feat = int(merged.get("n_features_to_plot") or 1)
        images = n * (1 + n_feat * max(1, len(list(strengths))))
    else:
        images = n + int(merged.get("max_samples") or 0)
        notes.append("stitch image count is an upper bound covering training samples plus prompts.")
    return {"images": images, "training_images": training, "notes": notes, "n_examples": n}
