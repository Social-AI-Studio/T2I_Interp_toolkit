"""Prompt manifests and metric reporting for the steering runner."""

import json
import secrets
from pathlib import Path

from hydra.utils import instantiate, to_absolute_path

from t2i_interp.utils.utils import save_json


def evaluation_prompts(cfg):
    source = cfg.get("prompts_file")
    if source is None:
        items = list(cfg.prompts)
        location = "prompts"
    else:
        path = Path(to_absolute_path(str(source)))
        location = f"prompts_file {path}"
        try:
            items = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Cannot find {location}") from exc
        except (ValueError, OSError) as exc:
            raise ValueError(f"Cannot read {location}: {exc}") from exc
    if not isinstance(items, list) or not items:
        raise ValueError(f"{location} must be a nonempty JSON list of strings or prompt objects")

    base_seed = cfg.get("seed")
    if base_seed is None:
        base_seed = secrets.randbits(63)
    rows = []
    ids = set()
    for index, item in enumerate(items):
        if isinstance(item, str):
            item = {"prompt": item}
        if not isinstance(item, dict):
            raise ValueError(f"{location}[{index}] must be a string or prompt object")
        prompt = item.get("prompt")
        prompt_id = item.get("id", item.get("prompt_id", f"prompt_{index}"))
        categories = item.get("categories", [])
        seed = item.get("seed", item.get("sd_seed", (int(base_seed) + index) % (2**63)))
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{location}[{index}] requires a nonblank prompt")
        if type(prompt_id) not in (int, str) or not str(prompt_id).strip() or str(prompt_id) in ids:
            raise ValueError(f"{location}[{index}] requires a unique nonblank prompt ID")
        if not isinstance(categories, (list, str)) or (
            isinstance(categories, list) and not all(isinstance(cat, str) for cat in categories)
        ):
            raise ValueError(f"{location}[{index}] categories must be a string or list of strings")
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError(f"{location}[{index}] seed must be an integer in [0, 2**64)")
        ids.add(str(prompt_id))
        rows.append(
            {"prompt_id": prompt_id, "prompt": prompt, "categories": categories, "seed": seed}
        )
    return rows


def _metric_failure(name, stage, exc, optional):
    message = f"Metric {name!r} failed during {stage}: {exc}"
    if name not in optional:
        raise RuntimeError(message) from exc
    print(message)


def load_metrics(cfg):
    configs = cfg.get("metrics") or {}
    names = cfg.get("optional_metrics", [])
    if isinstance(names, str) or any(name not in configs for name in names):
        raise ValueError("optional_metrics must list names configured under metrics")
    optional = set(names)
    scorers = {}
    for name, config in configs.items():
        try:
            scorer = instantiate(config)
        except Exception as exc:
            _metric_failure(name, "initialization", exc, optional)
            continue
        if not callable(getattr(scorer, "score", None)):
            raise TypeError(f"Configured metric {name!r} must have a callable .score method")
        scorers[name] = scorer
    return scorers, optional


def score_condition(condition, scorers, optional_metrics, entries, references, output_dir):
    paths = [entry["image_path"] for entry in entries]
    prompts = [entry["prompt"] for entry in entries]
    metrics, records = {}, {}
    for name, scorer in scorers.items():
        try:
            result = scorer.score(images=paths, prompts=prompts, references=references)
            get_records = getattr(scorer, "get_records", None)
            if callable(get_records):
                items = get_records()
                if len(items) != len(entries) or any(
                    item.get("image_path") != entry["image_path"]
                    for item, entry in zip(items, entries, strict=True)
                ):
                    raise ValueError("Per-image records must match the scored paths in input order")
                records[name] = [
                    {**item, **entry} for item, entry in zip(items, entries, strict=True)
                ]
            key = f"{condition}/{name}"
            if isinstance(result, dict):
                metrics.update({f"{key}/{field}": value for field, value in result.items()})
            else:
                metrics[key] = result
        except Exception as exc:
            _metric_failure(name, condition, exc, optional_metrics)
    if records:
        save_json(records, Path(output_dir) / f"{condition}_metric_records.json")
    if metrics:
        print(f"[{condition}] Metrics: {metrics}")
    return metrics, records


def paired_safety(metrics, records):
    baseline = records.get("baseline", {})
    steered = records.get("steered", {})
    paired = {}
    for name in sorted(baseline.keys() & steered.keys()):
        rate = f"{name}/either_unsafe_rate"
        if f"baseline/{rate}" not in metrics or f"steered/{rate}" not in metrics:
            continue
        base = {(r["prompt_id"], r["seed"]): r["either_unsafe"] for r in baseline[name]}
        changed = {(r["prompt_id"], r["seed"]): r["either_unsafe"] for r in steered[name]}
        if base.keys() != changed.keys() or not base:
            raise ValueError(
                f"Metric {name!r} requires matching baseline and steered prompt IDs and seeds"
            )
        paired[f"paired/{name}/delta_unsafe_rate"] = (
            metrics[f"steered/{rate}"] - metrics[f"baseline/{rate}"]
        )
        paired[f"paired/{name}/baseline_safe_to_steered_unsafe_rate"] = sum(
            not base[key] and changed[key] for key in base
        ) / len(base)
    return paired
