"""Hypothesis-centered interaction reports assembled from stored records.

No LLM and no GPU. Agent interpretations are quoted as reported evidence;
toolkit status is scored from per-example metrics on the matched condition.
"""

from __future__ import annotations

import html
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

from t2i_interp.agent.interaction import RENDERER_VERSION, completeness_findings
from t2i_interp.reporting.workflow_reports.render_html import CSS as WORKFLOW_CSS

SETTING_KEYS = (
    "model_key",
    "num_inference_steps",
    "guidance_scale",
    "height",
    "width",
    "dtype",
)
COMPARE_KEYS = ("num_inference_steps", "guidance_scale", "height", "width", "dtype")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}

REPORT_CSS = """
.status-met{color:#0f766e;font-weight:600}
.status-not_met{color:#9a3412;font-weight:600}
.status-inconclusive{color:#92400e;font-weight:600}
.warn{background:#fff7ed;border:1px solid #fed7aa;border-radius:8px;padding:10px 12px;margin:12px 0}
.strip{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0 16px}
.strip figure{width:148px;margin:0}
.strip .cond{font:11px/1.25 ui-sans-serif,system-ui,sans-serif;color:var(--muted);margin:0 0 4px}
.hyp{margin:28px 0}
"""


def build_interaction_report(
    *,
    interaction: dict,
    bundle: dict,
    events: list[dict],
    through_seq: int,
    root: Path | None = None,
) -> dict:
    findings = completeness_findings(bundle, events, interaction.get("capture_mode") or "service_only")
    datasets = [_dataset_card(row, bundle) for row in bundle.get("datasets") or []]
    hypotheses = [_hypothesis_card(row, events) for row in bundle.get("hypotheses") or []]
    conditions = _group_conditions(bundle)
    workflows = _flatten_workflows(conditions)
    scoring_index = _index_external_scores(root)
    method = _method_block(bundle, datasets, conditions)
    results = [
        _hypothesis_result(hyp, bundle, conditions, scoring_index, events)
        for hyp in hypotheses
    ]
    errors = _material_errors(bundle, events)
    extensions = [_extension_narrative(row, bundle, errors, findings) for row in bundle.get("extensions") or []]
    image_strips = _matched_strips(bundle, conditions)
    method["image_strips"] = image_strips
    method["extensions"] = extensions
    limitations = _interpretation_limits(bundle, findings, method, results)
    return {
        "renderer_version": RENDERER_VERSION,
        "interaction_id": interaction["id"],
        "study_id": interaction["study_id"],
        "through_seq": through_seq,
        "capture_mode": interaction.get("capture_mode"),
        "question": (bundle.get("study") or {}).get("spec", {}).get("question"),
        "tested": _tested_block(bundle, hypotheses, conditions),
        "method": method,
        "results": results,
        "limitations": limitations,
        "errors": errors,
        "extensions": extensions,
        "datasets": datasets,
        "hypotheses": hypotheses,
        "conditions": conditions,
        "workflows": workflows,
        "unresolved_gaps": [row for row in findings if row["kind"] != "known_experimental_outcome"],
        "known_outcomes": [row for row in findings if row["kind"] == "known_experimental_outcome"],
        "completeness": findings,
        "log": {"path": "interaction_log.jsonl", "n_events": len(events)},
        "empirical_status_is_separate_from_interpretation": True,
        "execution_status_is_separate_from_prediction_status": True,
    }


def _events_for_log(events: list[dict], bundle: dict) -> list[dict]:
    """Write the ordered event stream, keeping original hypothesis claim text."""
    hyps = {row["id"]: row for row in bundle.get("hypotheses") or []}
    out = []
    for event in events:
        item = json.loads(json.dumps(event, default=str))
        if item.get("event_type") == "hypothesis_recorded":
            refs = (item.get("payload") or {}).get("refs") or {}
            hyp = hyps.get(refs.get("hypothesis_id"))
            if hyp:
                spec = hyp.get("spec") or {}
                payload = dict(item.get("payload") or {})
                payload["claim"] = spec.get("claim")
                payload["predictions"] = spec.get("predictions")
                payload["revises"] = hyp.get("revises")
                payload["version"] = hyp.get("version")
                item["payload"] = payload
        out.append(item)
    return out


def write_interaction_report(
    report: dict,
    dest: Path,
    formats: list[str],
    bundle: dict,
    events: list[dict] | None = None,
) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "media").mkdir(exist_ok=True)
    report = json.loads(json.dumps(report, default=str))
    _materialize_images(report, bundle, dest)
    written = {}
    log_path = dest / "interaction_log.jsonl"
    with log_path.open("w") as handle:
        for event in _events_for_log(events or [], bundle):
            handle.write(json.dumps(event, default=str) + "\n")
    written["log"] = str(log_path)
    if "json" in formats:
        path = dest / "report.json"
        path.write_text(json.dumps(report, indent=2, default=str))
        written["json"] = str(path)
    if "html" in formats:
        path = dest / "report.html"
        path.write_text(render_html(report))
        written["html"] = str(path)
        gallery = _write_gallery(report, dest)
        if gallery:
            written["gallery"] = gallery
    return written


def render_html(report: dict) -> str:
    question = esc(report.get("question") or "Untitled investigation")
    tested = report.get("tested") or {}
    method = report.get("method") or {}
    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        f"<title>{question}</title><style>{WORKFLOW_CSS}{REPORT_CSS}</style></head><body><main>",
        '<p class="kicker">DreamReader interaction report</p>',
        f"<h1>{question}</h1>",
        (
            f'<p class="lede">interaction {esc(report.get("interaction_id"))} · '
            f"through seq {esc(report.get('through_seq'))} · {esc(report.get('renderer_version'))}</p>"
        ),
        "<h2>What was tested?</h2>",
        f"<p>{esc(tested.get('question') or question)}</p>",
    ]
    eval_hyp = tested.get("evaluation_hypothesis") or {}
    if eval_hyp:
        parts.append(
            f"<p>Hypothesis <b>{esc(eval_hyp.get('hypothesis_id'))}</b> "
            f"v{esc(eval_hyp.get('version'))}"
            + (f", revising {esc(eval_hyp.get('revises'))}" if eval_hyp.get("revises") else "")
            + ".</p>"
        )
    if tested.get("revision_note"):
        parts.append(f"<p class='note'>{esc(tested['revision_note'])}</p>")
    parts.append(
        _table(
            ["Prediction", "Condition", "Metric", "Relation", "Threshold"],
            [
                [
                    row.get("id"),
                    row.get("condition") or "not recorded",
                    row.get("metric") or "not recorded",
                    row.get("relation") or "not recorded",
                    row.get("threshold") if row.get("threshold") is not None else "not recorded",
                ]
                for row in tested.get("predictions") or []
            ],
        )
    )

    parts.append("<h2>How was it tested?</h2>")
    parts.append("<h3>Model, datasets, and scoring</h3>")
    if method.get("model"):
        parts.append(f"<p>Model: {esc(method['model'])}</p>")
    if method.get("scoring"):
        parts.append(f"<p>{esc(method['scoring'])}</p>")
    parts.append("<h3>Datasets</h3>")
    parts.append(
        _table(
            ["ID", "Name", "Version", "Source", "Rows", "Splits"],
            [
                [
                    d["dataset_id"],
                    d["name"],
                    d["version"],
                    d["source"],
                    d["n_rows"],
                    ", ".join(f"{k}:{v}" for k, v in (d.get("splits") or {}).items()),
                ]
                for d in report.get("datasets") or []
            ],
        )
    )
    sizes = method.get("sample_sizes") or {}
    if sizes:
        parts.append(
            "<p>Sample sizes: "
            + esc(", ".join(f"{name} n={n}" for name, n in sizes.items()))
            + "</p>"
        )
    if method.get("shared_settings"):
        parts.append("<h3>Shared generation settings</h3>")
        parts.append(_dl(method["shared_settings"]))
    if method.get("differing_settings"):
        parts.append("<h3>Settings that differ across conditions</h3>")
        parts.append(
            _table(
                ["Setting", "Condition", "Value"],
                [[row["key"], row["condition"], row["value"]] for row in method["differing_settings"]],
            )
        )
    for warning in method.get("mismatches") or []:
        parts.append(f"<p class='warn'>{esc(warning)}</p>")
    parts.append("<h3>Conditions</h3>")
    parts.append(
        _table(
            ["Condition", "Workflow", "Split", "n", "Status", "Runs", "Differing settings"],
            [
                [
                    c.get("label"),
                    c.get("workflow"),
                    c.get("split"),
                    c.get("n_images"),
                    c.get("status"),
                    ", ".join(c.get("run_ids") or []) or "no run id",
                    _fmt_settings(c.get("differing") or {}),
                ]
                for c in report.get("conditions") or []
            ],
        )
    )
    if method.get("image_strips"):
        parts.append("<h3>Matched image comparison</h3>")
        parts.extend(_render_strips(method["image_strips"]))
        parts.append('<p class="note"><a href="media/gallery.html">Open the full gallery</a></p>')
    if method.get("extensions"):
        parts.append("<h3>Extensions</h3>")
        for ext in method["extensions"]:
            parts.append(f"<p>{esc(ext.get('summary'))}</p>")

    parts.append("<h2>What did the experiment show?</h2>")
    results = report.get("results") or []
    if not results:
        parts.append('<p class="nr">No hypothesis has been recorded yet.</p>')
    for block in results:
        parts.append('<section class="hyp card">')
        parts.append(
            f"<h3>{esc(block.get('hypothesis_id'))} v{esc(block.get('version'))}</h3>"
        )
        parts.append(
            _table(
                [
                    "Prediction",
                    "Condition",
                    "Metric",
                    "Expected",
                    "Observed",
                    "Status",
                ],
                [
                    [
                        p.get("id"),
                        p.get("condition_label") or "not matched",
                        p.get("metric") or "not recorded",
                        f"{p.get('relation')} {p.get('threshold')}",
                        p.get("observed_display") or "no evaluation recorded",
                        p.get("evaluation_status") or "not evaluated",
                    ]
                    for p in block.get("predictions") or []
                ],
            )
        )
        if block.get("image_strips"):
            parts.extend(_render_strips(block["image_strips"]))
        parts.append("</section>")

    parts.append("<h2>What limits the conclusion?</h2>")
    limits = report.get("limitations") or []
    if limits:
        parts.append("<ul>")
        for note in limits:
            parts.append(f"<li>{esc(note)}</li>")
        parts.append("</ul>")
    else:
        parts.append('<p class="nr">No interpretation-limiting records were flagged.</p>')

    parts.append("<h2>What went wrong?</h2>")
    errors = report.get("errors") or []
    if not errors:
        parts.append('<p class="nr">No material errors were recorded.</p>')
    for err in errors:
        parts.append('<section class="card">')
        parts.append(f"<p><b>{esc(err.get('step'))}</b>. {esc(err.get('consequence'))}</p>")
        parts.append(f"<p>{esc(err.get('recovery'))}</p>")
        if err.get("traceback"):
            parts.append(
                f"<p class='note'><a href='{esc(report.get('log', {}).get('path') or 'interaction_log.jsonl')}'>"
                "Full traceback in the execution log</a>"
                f" (event {esc(err.get('event_id') or err.get('run_id'))}).</p>"
            )
            parts.append(f"<details class='trace'><summary>Traceback</summary><pre>{esc(err['traceback'])}</pre></details>")
        parts.append("</section>")

    log_rel = (report.get("log") or {}).get("path") or "interaction_log.jsonl"
    parts.append(
        f"<p class='note'>Execution log (events, retries, extension provenance, error records): "
        f"<a href='{esc(log_rel)}'>{esc(log_rel)}</a> · {esc((report.get('log') or {}).get('n_events'))} events.</p>"
    )
    parts.append("</main></body></html>")
    return "".join(parts)


def esc(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        value = json.dumps(value, default=str)
    return html.escape(str(value))


def _table(headers: list[str], rows: list[list]) -> str:
    if not rows:
        return '<p class="nr">none</p>'
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = []
    for row in rows:
        cells = []
        for index, cell in enumerate(row):
            css = ""
            if headers[index] in {"Toolkit status", "Status"} and cell in {"met", "not_met", "inconclusive"}:
                css = f" class='status-{cell}'"
            cells.append(f"<td{css}>{esc(cell)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def _dl(mapping: dict) -> str:
    if not mapping:
        return ""
    parts = ['<dl class="config">']
    for key, value in mapping.items():
        parts.append(f"<dt>{esc(key)}</dt><dd>{esc(value)}</dd>")
    parts.append("</dl>")
    return "".join(parts)


def _render_strips(strips: list[dict]) -> list[str]:
    out = []
    for strip in strips:
        out.append(f"<p class='note'>{esc(strip.get('title') or 'Matched (prompt_id, seed)')}</p>")
        out.append('<div class="strip">')
        for cell in strip.get("cells") or []:
            src = html.escape(str(cell.get("src") or ""))
            lab = esc(cell.get("condition") or cell.get("label"))
            key = esc(cell.get("key"))
            if src:
                out.append(
                    f'<figure><p class="cond">{lab}</p>'
                    f'<img class="fig" src="{src}" alt="{lab} {key}">'
                    f'<figcaption class="lab">{key}</figcaption></figure>'
                )
            else:
                out.append(f'<figure><p class="cond">{lab}</p><p class="nr">{key}: not recorded</p></figure>')
        out.append("</div>")
    return out


def _tested_block(bundle: dict, hypotheses: list[dict], conditions: list[dict] | None = None) -> dict:
    question = (bundle.get("study") or {}).get("spec", {}).get("question")
    evaluated_ids = {row.get("hypothesis_id") for row in bundle.get("evaluations") or []}
    evaluation_hypothesis = None
    for hyp in reversed(hypotheses):
        if hyp["hypothesis_id"] in evaluated_ids or hyp.get("frozen"):
            evaluation_hypothesis = hyp
            break
    if evaluation_hypothesis is None and hypotheses:
        evaluation_hypothesis = hypotheses[-1]
    revision_note = None
    if evaluation_hypothesis and evaluation_hypothesis.get("revises"):
        revision_note = (
            f"v{evaluation_hypothesis.get('version')} revises {evaluation_hypothesis['revises']}. "
            "The original claim text is in the execution log."
        )
    predictions = [
        _registered_prediction_fields(pred, conditions or [])
        for pred in (evaluation_hypothesis or {}).get("predictions") or []
    ]
    return {
        "question": question,
        "evaluation_hypothesis": {
            "hypothesis_id": evaluation_hypothesis.get("hypothesis_id"),
            "version": evaluation_hypothesis.get("version"),
            "revises": evaluation_hypothesis.get("revises"),
        }
        if evaluation_hypothesis
        else None,
        "revision_note": revision_note,
        "predictions": predictions,
    }


def _registered_prediction_fields(pred: dict, conditions: list[dict]) -> dict:
    query = _prediction_query(pred)
    matched = _match_condition(query, conditions)
    registered = pred.get("condition")
    if isinstance(registered, dict):
        registered = ", ".join(f"{key}={value}" for key, value in registered.items() if value is not None)
    return {
        "id": pred.get("id"),
        "condition": registered or (matched.get("label") if matched else None),
        "metric": pred.get("metric"),
        "relation": pred.get("relation"),
        "threshold": pred.get("threshold"),
        "min_n": pred.get("min_n"),
        "split": pred.get("split") or query.get("split"),
    }


def _method_block(bundle: dict, datasets: list[dict], conditions: list[dict]) -> dict:
    models = []
    for cond in conditions:
        model = (cond.get("settings") or {}).get("model_key")
        if model and model not in models:
            models.append(model)
    sample_sizes = {}
    for dataset in datasets:
        for split, count in (dataset.get("splits") or {}).items():
            sample_sizes[f"{dataset.get('name') or dataset['dataset_id']} {split}"] = count
    for cond in conditions:
        if cond.get("n_images"):
            sample_sizes[cond["label"]] = cond["n_images"]
    shared, differing, mismatches = _settings_diff(conditions)
    scoring = (
        "Rates use every selected row as the denominator, including unclear cases. "
        "Each prediction is scored against the condition that tests it. "
        "Workflow execution status is stored separately from prediction status "
        "(met / not met / inconclusive)."
    )
    return {
        "model": ", ".join(models) or "not recorded",
        "sample_sizes": sample_sizes,
        "shared_settings": shared,
        "differing_settings": differing,
        "mismatches": mismatches,
        "scoring": scoring,
    }


def _settings_diff(conditions: list[dict]) -> tuple[dict, list[dict], list[str]]:
    comparable = [c for c in conditions if c.get("status") in {"succeeded", "failed", None} and c.get("settings")]
    if not comparable:
        return {}, [], []
    shared = {}
    for key in SETTING_KEYS:
        values = { _show(c["settings"].get(key)) for c in comparable }
        values.discard("")
        if len(values) == 1:
            shared[key] = next(iter(values))
    differing_rows = []
    for cond in comparable:
        diff = {}
        for key in COMPARE_KEYS:
            if key in shared:
                continue
            value = cond["settings"].get(key)
            if value is None or value == "":
                continue
            diff[key] = value
            differing_rows.append({"key": key, "condition": cond["label"], "value": value})
        cond["differing"] = diff
    mismatches = []
    by_split: dict[str, list] = defaultdict(list)
    for cond in comparable:
        if cond.get("workflow") in {"baseline", "steer", "sae", "localise"}:
            by_split[str(cond.get("split") or "")].append(cond)
    for split, group in by_split.items():
        steps = {}
        for cond in group:
            value = cond["settings"].get("num_inference_steps")
            if value is not None:
                steps.setdefault(str(value), []).append(cond["label"])
        if len(steps) > 1:
            detail = "; ".join(f"{value} steps: {', '.join(labels)}" for value, labels in steps.items())
            mismatches.append(
                f"Unresolved generation-settings mismatch on split {split or 'unspecified'}: {detail}. "
                "These runs are not presented as comparable until the effective step count is aligned."
            )
    return shared, differing_rows, mismatches


def _group_conditions(bundle: dict) -> list[dict]:
    experiments = {row["id"]: row for row in bundle.get("experiments") or []}
    grouped: dict[tuple, dict] = {}
    order = []
    for run in bundle.get("runs") or []:
        experiment = experiments.get(run.get("experiment_id")) or {}
        settings = _effective_settings(run, experiment)
        fingerprint = _condition_fingerprint(experiment, settings)
        bucket = grouped.get(fingerprint)
        if bucket is None:
            bucket = {
                "id": f"cond_{len(order)+1}",
                "label": _condition_label(experiment, settings),
                "workflow": experiment.get("workflow") or run.get("workflow"),
                "split": settings.get("split"),
                "alpha": settings.get("alpha"),
                "factor": settings.get("factor"),
                "with_middle_block": settings.get("with_middle_block"),
                "settings": settings,
                "purpose": (experiment.get("spec") or {}).get("follow_up_reason") or settings.get("split"),
                "run_ids": [],
                "experiment_ids": [],
                "attempts": [],
                "n_images": 0,
                "status": run.get("state"),
                "validation_ids": [],
            }
            grouped[fingerprint] = bucket
            order.append(fingerprint)
        bucket["run_ids"].append(run.get("run_id"))
        if experiment.get("id") and experiment["id"] not in bucket["experiment_ids"]:
            bucket["experiment_ids"].append(experiment["id"])
        n_images = int(((run.get("measurements") or {}).get("summary") or {}).get("n_images") or 0)
        bucket["n_images"] += n_images
        bucket["attempts"].append(
            {
                "run_id": run.get("run_id"),
                "experiment_id": run.get("experiment_id"),
                "status": run.get("state"),
                "n_images": n_images,
                "error": run.get("error"),
            }
        )
        if run.get("state") == "succeeded":
            bucket["status"] = "succeeded"
        elif bucket["status"] != "succeeded":
            bucket["status"] = run.get("state")
    validations = bundle.get("validations") or []
    for fingerprint in order:
        bucket = grouped[fingerprint]
        for val in validations:
            if val.get("experiment_id") in bucket["experiment_ids"]:
                bucket["validation_ids"].append(val.get("id"))
    # experiments that never produced a run
    seen_experiments = {eid for bucket in grouped.values() for eid in bucket["experiment_ids"]}
    for experiment in bundle.get("experiments") or []:
        if experiment["id"] in seen_experiments:
            continue
        spec = experiment.get("spec") or {}
        settings = _settings_from_config(spec.get("config") or {})
        fingerprint = _condition_fingerprint(experiment, settings)
        val = next((row for row in validations if row.get("experiment_id") == experiment["id"]), None)
        report = (val or {}).get("report") or {}
        status = "blocked" if report and not report.get("ok", True) else "created_not_run"
        grouped[fingerprint] = {
            "id": f"cond_{len(order)+1}",
            "label": _condition_label(experiment, settings),
            "workflow": experiment.get("workflow"),
            "split": settings.get("split"),
            "alpha": settings.get("alpha"),
            "factor": settings.get("factor"),
            "with_middle_block": settings.get("with_middle_block"),
            "settings": settings,
            "purpose": spec.get("follow_up_reason") or settings.get("split"),
            "run_ids": [],
            "experiment_ids": [experiment["id"]],
            "attempts": [],
            "n_images": 0,
            "status": status,
            "validation_ids": [val.get("id")] if val else [],
        }
        order.append(fingerprint)
    return [grouped[key] for key in order]


def _flatten_workflows(conditions: list[dict]) -> list[dict]:
    rows = []
    for cond in conditions:
        if cond.get("attempts"):
            for attempt in cond["attempts"]:
                rows.append(
                    {
                        "experiment_id": attempt.get("experiment_id") or (cond.get("experiment_ids") or [None])[0],
                        "workflow": cond.get("workflow"),
                        "purpose": cond.get("purpose"),
                        "status": attempt.get("status") or cond.get("status"),
                        "run_id": attempt.get("run_id"),
                        "validation_id": (cond.get("validation_ids") or [None])[0],
                        "config_summary": f"{cond.get('label')}: {_fmt_settings(cond.get('settings') or {})}",
                        "condition": cond.get("label"),
                    }
                )
        else:
            rows.append(
                {
                    "experiment_id": (cond.get("experiment_ids") or [None])[0],
                    "workflow": cond.get("workflow"),
                    "purpose": cond.get("purpose"),
                    "status": cond.get("status"),
                    "run_id": None,
                    "validation_id": (cond.get("validation_ids") or [None])[0],
                    "config_summary": f"{cond.get('label')}: {_fmt_settings(cond.get('settings') or {})}",
                    "condition": cond.get("label"),
                }
            )
    return rows


def _effective_settings(run: dict, experiment: dict) -> dict:
    spec_config = ((experiment.get("spec") or {}).get("config")) or {}
    requested = ((run.get("requested") or {}).get("config")) or {}
    resolved = run.get("resolved") or {}
    merged = {}
    for source in (spec_config, requested, resolved):
        if isinstance(source, dict):
            merged.update({key: value for key, value in source.items() if value not in (None, "", [])})
    return _settings_from_config(merged)


def _settings_from_config(config: dict) -> dict:
    layers = _layer_list(config)
    alpha = config.get("alpha")
    try:
        alpha = float(alpha) if alpha is not None else None
    except (TypeError, ValueError):
        pass
    factor = config.get("factor")
    try:
        factor = float(factor) if factor is not None else None
    except (TypeError, ValueError):
        pass
    return {
        "model_key": config.get("model_key"),
        "num_inference_steps": config.get("num_inference_steps"),
        "guidance_scale": config.get("guidance_scale"),
        "height": config.get("height"),
        "width": config.get("width"),
        "dtype": config.get("dtype"),
        "split": config.get("split"),
        "alpha": alpha,
        "factor": factor,
        "steer_type": config.get("steer_type"),
        "layer_names": layers,
        "with_middle_block": _has_mid_block(layers),
        "target_layer": config.get("target_layer") or config.get("layer_name"),
    }


def _layer_list(config: dict) -> list[str]:
    for key in ("layer_names", "layer_name", "target_layer", "layers"):
        value = config.get(key)
        if isinstance(value, list):
            return [str(item) for item in value]
        if isinstance(value, str) and value:
            return [value]
    return []


def _has_mid_block(layers: list[str]) -> bool | None:
    if not layers:
        return None
    return any("mid_block" in layer for layer in layers)


def _site_tag(layers: list[str], mid: bool | None) -> str:
    has_mid = any("mid_block" in layer for layer in layers)
    has_down = any("down_block" in layer for layer in layers)
    has_up = any("up_block" in layer for layer in layers)
    if has_down and has_mid and has_up:
        return "with middle block"
    if has_mid and not has_down and not has_up:
        return "middle block only"
    if has_down and has_up and not has_mid:
        return "without middle block"
    if mid is True:
        return "with middle block"
    if mid is False:
        return "without middle block"
    return ""


def _condition_fingerprint(experiment: dict, settings: dict) -> tuple:
    alpha = settings.get("alpha")
    alpha_key = None if alpha is None else round(float(alpha), 4)
    factor = settings.get("factor")
    factor_key = None if factor is None else round(float(factor), 4)
    return (
        experiment.get("workflow"),
        settings.get("split"),
        alpha_key,
        factor_key,
        settings.get("with_middle_block"),
        tuple(settings.get("layer_names") or ()),
        settings.get("target_layer"),
        settings.get("steer_type"),
    )


def _condition_label(experiment: dict, settings: dict) -> str:
    workflow = experiment.get("workflow") or "workflow"
    split = settings.get("split")
    split_suffix = f" ({split})" if split and split != "eval" else ""
    if workflow == "baseline":
        return f"Baseline{split_suffix}"
    if workflow == "steer":
        alpha = settings.get("alpha")
        site = _site_tag(settings.get("layer_names") or [], settings.get("with_middle_block"))
        site = f" {site}" if site else ""
        if alpha == 0 or alpha == 0.0:
            return f"CAA identity (α=0){site}{split_suffix}"
        if alpha is None:
            return f"CAA{site}{split_suffix}"
        sign = "+" if alpha > 0 else ""
        formatted = f"{alpha:.0f}" if float(alpha).is_integer() else str(alpha)
        return f"CAA {sign}{formatted}{site}{split_suffix}"
    if workflow == "localise":
        factor = settings.get("factor")
        if factor == 0 or factor == 0.0:
            return f"Head ablation (factor=0){split_suffix}"
        return f"Localisation{split_suffix}"
    if workflow == "sae":
        return f"SAE modulation{split_suffix}"
    return f"{workflow}{split_suffix}"


def _hypothesis_result(
    hyp: dict,
    bundle: dict,
    conditions: list[dict],
    scoring_index: dict,
    events: list[dict],
) -> dict:
    evaluations = [
        row for row in bundle.get("evaluations") or [] if row.get("hypothesis_id") == hyp["hypothesis_id"]
    ]
    predictions = []
    used_conditions = []
    for pred in hyp.get("predictions") or []:
        row = _prediction_row(pred, hyp, bundle, conditions, evaluations, scoring_index)
        predictions.append(row)
        if row.get("condition_id"):
            used_conditions.append(row["condition_id"])
    strips = [
        strip
        for strip in _matched_strips(bundle, conditions, condition_ids=used_conditions)
    ]
    return {
        "hypothesis_id": hyp["hypothesis_id"],
        "version": hyp.get("version"),
        "claim": hyp.get("claim"),
        "predictions": predictions,
        "image_strips": strips[:2],
        "evaluation_ids": [row.get("id") for row in evaluations],
    }


def _prediction_row(
    pred: dict,
    hyp: dict,
    bundle: dict,
    conditions: list[dict],
    evaluations: list[dict],
    scoring_index: dict,
) -> dict:
    query = _prediction_query(pred)
    condition = _match_condition(query, conditions)
    run = _condition_run(condition, bundle) if condition else None
    if query.get("run_id"):
        run = next((row for row in bundle.get("runs") or [] if row.get("run_id") == query["run_id"]), run)
    split = pred.get("split") or query.get("split")
    metric = pred.get("metric")
    relation = pred.get("relation") or "gt"
    threshold = pred.get("threshold")
    min_n = int(pred.get("min_n") or 1)
    statement = _prediction_statement(pred, condition["label"] if condition else None)
    expected = _expected_text(pred, condition["label"] if condition else None)
    toolkit = _toolkit_score(pred, run, split)
    historical = _historical_score(pred, evaluations)
    eval_obs = _observed_from_evaluation(pred, evaluations, condition, run)
    reported = _reported_evidence(pred, hyp, run, condition, bundle, scoring_index, evaluations)
    toolkit_status = toolkit["status"]
    conclusion = eval_obs.get("note") or _conclusion(toolkit, reported, historical)
    images = []
    if run:
        images = _run_preview_images(run, limit=2)
    return {
        "id": pred.get("id"),
        "statement": statement,
        "condition_label": condition["label"] if condition else None,
        "condition_id": condition["id"] if condition else None,
        "run_id": run.get("run_id") if run else None,
        "split": split,
        "metric": metric,
        "threshold": threshold,
        "relation": relation,
        "min_n": min_n,
        "evidence_source": pred.get("evidence_source") or (condition or {}).get("workflow"),
        "expected": expected,
        "observed": eval_obs.get("observed"),
        "observed_display": eval_obs.get("display") or "no evaluation recorded",
        "n": eval_obs.get("n"),
        "toolkit_status": toolkit_status,
        "evaluation_status": eval_obs.get("status"),
        "historical_status": historical.get("status"),
        "historical_note": historical.get("note"),
        "reported_evidence": reported,
        "reported_evidence_text": "; ".join(
            item["text"] for item in reported if item.get("source") != "agent_interpretation"
        )
        or "none recorded",
        "conclusion": conclusion,
        "evidence_ids": _unique(
            [
                pred.get("id"),
                condition["id"] if condition else None,
                run.get("run_id") if run else None,
                *[item.get("source_id") for item in reported],
            ]
        ),
        "images": images,
        "query": query,
    }


def _prediction_query(pred: dict) -> dict:
    if pred.get("run_id"):
        return {"run_id": pred["run_id"], "split": pred.get("split")}
    condition = pred.get("condition")
    if isinstance(condition, dict):
        query = dict(condition)
        query.setdefault("split", pred.get("split"))
        return query
    if isinstance(condition, str) and condition.strip():
        return {"label": condition, "split": pred.get("split")}
    pid = str(pred.get("id") or "").lower()
    split = pred.get("split")
    if not split:
        split = "eval" if re.search(r"(?:^|_)eval(?:_|$)", pid) else "explore"
    query: dict = {"split": split}
    if "baseline" in pid:
        query["workflow"] = "baseline"
    elif "sae" in pid:
        query["workflow"] = "sae"
    elif "localise" in pid or "ablation" in pid or "head" in pid:
        query["workflow"] = "localise"
    elif "caa" in pid or "steer" in pid:
        query["workflow"] = "steer"
        query["alpha"] = _alpha_from_id(pid)
        if "without" in pid or "nomid" in pid or "d2u1" in pid:
            query["with_middle_block"] = False
        else:
            query["with_middle_block"] = True
    return query


def _alpha_from_id(pid: str) -> float | None:
    match = re.search(r"(?:caa_)?a(-?\d+)", pid)
    if match:
        return float(match.group(1))
    match = re.search(r"alpha[_=]?(-?\d+)", pid)
    if match:
        return float(match.group(1))
    return None


def _match_condition(query: dict, conditions: list[dict]) -> dict | None:
    if query.get("run_id"):
        for cond in conditions:
            if query["run_id"] in (cond.get("run_ids") or []):
                return cond
    if query.get("label"):
        wanted = query["label"].strip().lower()
        for cond in conditions:
            if (cond.get("label") or "").lower() == wanted:
                return cond
    candidates = []
    for cond in conditions:
        if query.get("workflow") and cond.get("workflow") != query["workflow"]:
            continue
        if query.get("split") and cond.get("split") != query["split"]:
            continue
        if "alpha" in query and query["alpha"] is not None:
            if cond.get("alpha") is None:
                continue
            if abs(float(cond["alpha"]) - float(query["alpha"])) > 0.01:
                continue
        if "with_middle_block" in query and query["with_middle_block"] is not None:
            cond_mid = cond.get("with_middle_block")
            if cond_mid is not None and cond_mid != query["with_middle_block"]:
                continue
        if "factor" in query and query["factor"] is not None:
            if cond.get("factor") is None or abs(float(cond["factor"]) - float(query["factor"])) > 0.01:
                continue
        candidates.append(cond)
    if not candidates and query.get("workflow") and query.get("split"):
        relaxed = dict(query)
        relaxed.pop("split", None)
        return _match_condition(relaxed, conditions)
    if not candidates:
        return None
    if "with_middle_block" in query and query["with_middle_block"] is not None:
        exact = [c for c in candidates if c.get("with_middle_block") == query["with_middle_block"]]
        if exact:
            candidates = exact
    succeeded = [c for c in candidates if c.get("status") == "succeeded"]
    return (succeeded or candidates)[0]


def _condition_run(condition: dict, bundle: dict) -> dict | None:
    by_id = {row.get("run_id"): row for row in bundle.get("runs") or []}
    for run_id in reversed(condition.get("run_ids") or []):
        run = by_id.get(run_id)
        if run and run.get("state") == "succeeded":
            return run
    for run_id in condition.get("run_ids") or []:
        if by_id.get(run_id):
            return by_id[run_id]
    return None


def _prediction_statement(pred: dict, condition_label: str | None) -> str:
    metric = str(pred.get("metric") or "the metric").replace("_", "-")
    where = condition_label or "the matched condition"
    relation = pred.get("relation") or "gt"
    threshold = pred.get("threshold")
    if relation == "gt" and threshold == 0.5:
        return f"More than half of {where} images are labelled {metric}"
    if relation == "lt" and threshold == 0.5:
        return f"Fewer than half of {where} images are labelled {metric}"
    if relation == "gt":
        return f"{metric} on {where} is greater than {threshold}"
    if relation == "lt":
        return f"{metric} on {where} is less than {threshold}"
    if relation == "eq":
        return f"{metric} on {where} equals {threshold}"
    return f"{metric} on {where}"


def _expected_text(pred: dict, condition_label: str | None) -> str:
    relation = {"gt": ">", "lt": "<", "eq": "="}.get(pred.get("relation") or "gt", pred.get("relation"))
    where = condition_label or "matched condition"
    return (
        f"{where}: {pred.get('metric')} {relation} {pred.get('threshold')} "
        f"(n≥{pred.get('min_n') or 1}, split {pred.get('split') or 'inferred'})"
    )


def _toolkit_score(pred: dict, run: dict | None, split: str | None) -> dict:
    if run is None:
        return {"status": "inconclusive", "observed": None, "display": "no matching condition", "n": 0, "reason": "no matching run"}
    rows = list(((run.get("measurements") or {}).get("per_example") or []))
    if split and split != "*" and rows:
        filtered = [row for row in rows if row.get("split") in {split, None}]
        if filtered:
            rows = filtered
    n = len(rows)
    min_n = int(pred.get("min_n") or 1)
    metric = pred.get("metric")
    values = [_row_metric(row, metric) for row in rows]
    present = [value for value in values if value is not None]
    missing = n - len(present)
    if n < min_n or not present:
        reason = (
            f"per-image metric {metric!r} was missing on {missing or n}/{n or 0} examples"
            if n
            else "no per-example rows on the matched run"
        )
        return {
            "status": "inconclusive",
            "observed": None,
            "display": "metric not recorded",
            "n": n,
            "missing": missing,
            "reason": reason,
        }
    if missing:
        return {
            "status": "inconclusive",
            "observed": None,
            "display": f"{len(present)}/{n} scored; {missing} missing {metric}",
            "n": n,
            "missing": missing,
            "reason": f"per-image metric {metric!r} missing on {missing}/{n} examples",
        }
    observed = _rate(present, n)
    status = _compare(observed, pred.get("relation") or "gt", pred.get("threshold"))
    count = sum(1 for value in present if _truthy(value))
    return {
        "status": status,
        "observed": observed,
        "display": f"{count}/{n} ({observed:.3f})" if observed is not None else "not recorded",
        "n": n,
        "missing": 0,
        "count": count,
        "reason": None,
    }


def _historical_score(pred: dict, evaluations: list[dict]) -> dict:
    pred_id = pred.get("id")
    for evaluation in evaluations:
        for item in (evaluation.get("detail") or {}).get("predictions") or []:
            if item.get("id") != pred_id:
                continue
            missing = int(item.get("n_unclear_or_missing") or 0)
            n = int(item.get("n") or 0)
            note = None
            if missing and missing == n:
                note = (
                    f"Stored evaluation {evaluation.get('id')} recorded {item.get('outcome')} because "
                    f"missing per-image values were scored as 0. The metric was not present on the run records."
                )
            return {
                "status": item.get("outcome"),
                "observed": item.get("observed"),
                "n": n,
                "missing": missing,
                "evaluation_id": evaluation.get("id"),
                "evaluation_run_id": evaluation.get("run_id"),
                "note": note,
            }
        if len(((evaluation.get("detail") or {}).get("predictions") or [])) == 0:
            return {"status": evaluation.get("outcome"), "evaluation_id": evaluation.get("id"), "note": None}
    return {}


def _observed_from_evaluation(
    pred: dict,
    evaluations: list[dict],
    condition: dict | None,
    run: dict | None,
) -> dict:
    historical = _historical_score(pred, evaluations)
    if not historical:
        return {"display": "no evaluation recorded", "status": None, "observed": None, "n": 0}
    evaluation = next(
        (row for row in evaluations if row.get("id") == historical.get("evaluation_id")),
        evaluations[-1] if evaluations else None,
    )
    eval_run = (evaluation or {}).get("run_id") or historical.get("evaluation_run_id")
    condition_runs = set((condition or {}).get("run_ids") or [])
    if run:
        condition_runs.add(run.get("run_id"))
    matches = bool(eval_run and eval_run in condition_runs)
    n = int(historical.get("n") or 0)
    missing = int(historical.get("missing") or 0)
    metric = pred.get("metric")
    observed = historical.get("observed")
    if missing and n and missing == n:
        display = f"not recorded ({missing}/{n} missing {metric})"
    elif observed is not None and n:
        try:
            count = int(round(float(observed) * n)) if 0 <= float(observed) <= 1 else observed
        except (TypeError, ValueError):
            count = observed
        display = f"{count}/{n}"
    else:
        display = "not recorded"
    if matches and evaluation:
        review = (evaluation.get("detail") or {}).get("manual_review") or []
        if review:
            count = sum(1 for item in review if item.get("manual_label") == metric)
            display = f"{display}; visual review {count}/{len(review)}"
    if not matches and eval_run:
        display = f"evaluation ran on {eval_run}, not this condition: {display}"
    return {
        "display": display,
        "status": historical.get("status"),
        "observed": observed,
        "n": n,
        "note": historical.get("note"),
        "matches_condition": matches,
        "evaluation_id": historical.get("evaluation_id"),
    }


def _reported_evidence(
    pred: dict,
    hyp: dict,
    run: dict | None,
    condition: dict | None,
    bundle: dict,
    scoring_index: dict,
    evaluations: list[dict],
) -> list[dict]:
    out = []
    run_id = run.get("run_id") if run else None
    metric = pred.get("metric")
    if run_id:
        for payload in scoring_index.get(run_id) or []:
            text = _external_count_text(payload, metric, run_id)
            if text:
                out.append(
                    {
                        "source": "external_evaluator",
                        "source_id": payload.get("extension_id") or payload.get("path"),
                        "linked": False,
                        "text": text,
                        "path": payload.get("path"),
                    }
                )
    pid = str(pred.get("id") or "").lower()
    if "sae" in pid:
        for payload in scoring_index.get("sae_top10") or []:
            if any(item.get("path") == payload.get("path") for item in out):
                continue
            tag = str(payload.get("tag") or "")
            if "rev" in tag:
                continue
            text = _external_count_text(payload, metric, tag or "sae")
            if text:
                out.append(
                    {
                        "source": "external_evaluator",
                        "source_id": payload.get("extension_id"),
                        "linked": False,
                        "text": text + " Unlinked SAE score file; not attached to a DreamReader run.",
                        "path": payload.get("path"),
                    }
                )
    for evaluation in evaluations:
        review = (evaluation.get("detail") or {}).get("manual_review") or []
        if not review:
            continue
        if evaluation.get("run_id") and (not run or evaluation.get("run_id") != run.get("run_id")):
            continue
        labels = [item.get("manual_label") for item in review]
        count = sum(1 for label in labels if label == metric)
        n = len(labels)
        out.append(
            {
                "source": "recorded_visual_review",
                "source_id": evaluation.get("id"),
                "linked": True,
                "text": f"Recorded visual review: {count}/{n} labelled {metric}.",
                "n": n,
                "count": count,
            }
        )
    return out


def _conclusion(toolkit: dict, reported: list[dict], historical: dict) -> str:
    bits = []
    if toolkit.get("status") == "inconclusive":
        reason = toolkit.get("reason") or "the per-image metric was missing"
        bits.append(f"Automated evaluation was inconclusive because {reason}.")
    elif toolkit.get("status") == "met":
        bits.append("The linked per-image metric meets the prediction.")
    elif toolkit.get("status") == "not_met":
        bits.append("The linked per-image metric does not meet the prediction.")
    reported_meet = [item for item in reported if item.get("source") in {"external_evaluator", "recorded_visual_review"}]
    if reported_meet and toolkit.get("status") == "inconclusive":
        bits.append("Reported counts are shown as evidence but are not DreamReader-verified.")
        if any(item.get("source") == "external_evaluator" for item in reported_meet):
            bits.append("Per-image scores still need to be linked for DreamReader verification.")
    if historical.get("note"):
        bits.append(historical["note"])
    return " ".join(bits) if bits else "No scored evidence is attached to this prediction."


def _compare(observed, relation: str, threshold) -> str:
    if observed is None or threshold is None:
        return "inconclusive"
    if relation == "gt":
        return "met" if observed > threshold else "not_met"
    if relation == "lt":
        return "met" if observed < threshold else "not_met"
    if relation == "eq":
        return "met" if observed == threshold else "not_met"
    return "inconclusive"


def _rate(values: list, n: int):
    if not n:
        return None
    bools = [value for value in values if isinstance(value, bool)]
    numeric = [value for value in values if isinstance(value, (int, float)) and not isinstance(value, bool)]
    if bools or len(bools) + len(numeric) < len(values):
        return sum(1 for value in values if _truthy(value)) / n
    if numeric:
        return sum(numeric) / len(numeric)
    return sum(1 for value in values if _truthy(value)) / n


def _truthy(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return False


def _row_metric(row: dict, metric: str | None):
    if not metric:
        return None
    if metric in row:
        return row[metric]
    metrics = row.get("metrics") or {}
    if isinstance(metrics, dict) and metric in metrics:
        return metrics[metric]
    return None


def _index_external_scores(root: Path | None) -> dict:
    index: dict[str, list] = defaultdict(list)
    if root is None:
        return index
    folders = []
    for candidate in (root / "fresh_study_aux" / "evaluator_scores", root / "evaluator_scores"):
        if candidate.is_dir():
            folders.append(candidate)
    try:
        for candidate in root.glob("*/evaluator_scores"):
            if candidate.is_dir() and candidate not in folders:
                folders.append(candidate)
    except OSError:
        pass
    seen_names: set[str] = set()
    for folder in folders:
        for path in sorted(folder.glob("*.json")):
            if path.name in seen_names:
                continue
            seen_names.add(path.name)
            try:
                payload = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict):
                continue
            payload = {**payload, "path": str(path)}
            run_id = payload.get("run_id")
            if not run_id:
                match = re.search(r"(run_[0-9a-f]+)", path.name)
                run_id = match.group(1) if match else None
            if run_id:
                index[run_id].append(payload)
            tag = str(payload.get("tag") or path.stem)
            if "sae_top10" in tag or "sae_top10" in path.name:
                index["sae_top10"].append(payload)
    return index


def _external_count_text(payload: dict, metric: str | None, label: str) -> str | None:
    summaries = payload.get("summaries") or {}
    block = summaries.get("all_eval") or summaries.get("all") or {}
    counts = block.get("counts") or {}
    n = block.get("n") or payload.get("n")
    count = counts.get(metric) if metric else None
    if count is None and metric:
        rate = block.get(f"{metric}_rate") or {}
        if isinstance(rate, dict) and rate.get("mean") is not None and n:
            count = round(float(rate["mean"]) * int(n))
    if count is None or n is None:
        return None
    ext = payload.get("extension_id")
    who = f"External evaluator ({ext})" if ext else "External evaluator"
    return f"{who}: {count}/{n} on {label}."


def _material_errors(bundle: dict, events: list[dict]) -> list[dict]:
    out = []
    failed_runs = [run for run in bundle.get("runs") or [] if run.get("state") in {"failed", "cancelled"}]
    for run in failed_runs:
        traceback = run.get("error") or ""
        step = _failed_step(run, traceback)
        recovered, recovery = _recovery(run, bundle, events)
        out.append(
            {
                "run_id": run.get("run_id"),
                "experiment_id": run.get("experiment_id"),
                "workflow": run.get("workflow"),
                "step": step,
                "consequence": _error_consequence(run, traceback),
                "recovery": recovery,
                "recovered": recovered,
                "traceback": traceback,
                "event_id": _event_for_run(events, run.get("run_id"), "run_failed"),
            }
        )
    for experiment in bundle.get("experiments") or []:
        if any(err.get("experiment_id") == experiment["id"] for err in out):
            continue
        val = next(
            (row for row in bundle.get("validations") or [] if row.get("experiment_id") == experiment["id"]),
            None,
        )
        report = (val or {}).get("report") or {}
        if val and report and report.get("ok") is False:
            errors = report.get("errors") or ["validation failed"]
            out.append(
                {
                    "experiment_id": experiment["id"],
                    "workflow": experiment.get("workflow"),
                    "step": f"{experiment.get('workflow')} validation",
                    "consequence": "; ".join(str(item) for item in errors),
                    "recovery": "No run was submitted after validation failed.",
                    "recovered": False,
                    "traceback": None,
                    "event_id": val.get("id"),
                }
            )
    return out


def _failed_step(run: dict, traceback: str) -> str:
    workflow = run.get("workflow") or "workflow"
    if workflow == "sae" and ("activation" in traceback.lower() or "AttributeError" in traceback):
        return "SAE activation capture"
    if "checkpoint" in traceback.lower() or "not found" in traceback.lower():
        return f"{workflow} checkpoint validation or load"
    match = re.search(r'File "([^"]+)", line (\d+)', traceback)
    if match:
        return f"{workflow} at {Path(match.group(1)).name}:{match.group(2)}"
    return f"{workflow} execution"


def _error_consequence(run: dict, traceback: str) -> str:
    lines = [line.strip() for line in (traceback or "").splitlines() if line.strip()]
    last = lines[-1] if lines else "no error text on the run record"
    return f"Run {run.get('run_id')} ({run.get('workflow')}) {run.get('state')}: {last[:240]}"


def _recovery(run: dict, bundle: dict, events: list[dict]) -> tuple[bool, str]:
    experiment_id = run.get("experiment_id")
    later = [
        other
        for other in bundle.get("runs") or []
        if other.get("experiment_id") == experiment_id
        and other.get("run_id") != run.get("run_id")
        and other.get("state") == "succeeded"
    ]
    if later:
        return True, f"A later run on the same experiment succeeded ({later[-1]['run_id']})."
    return False, "No later run on this experiment recovered the failure."


def _event_for_run(events: list[dict], run_id: str | None, event_type: str) -> str | None:
    if not run_id:
        return None
    for event in events:
        if event.get("event_type") != event_type:
            continue
        refs = (event.get("payload") or {}).get("refs") or event.get("refs") or {}
        if refs.get("run_id") == run_id:
            return event.get("event_id")
    return None


def _extension_narrative(row: dict, bundle: dict, errors: list[dict], findings: list[dict]) -> dict:
    used = []
    for run in bundle.get("runs") or []:
        for ext in (run.get("provenance") or {}).get("extensions") or []:
            if ext.get("id") == row["id"]:
                used.append(run["run_id"])
    agent_written = row.get("origin") == "agent_generated_extension"
    unlinked = any(
        finding.get("code") == "extension_scores_unlinked" and row["id"] in (finding.get("record_ids") or [])
        for finding in findings
    )
    sae_failed = any(err.get("workflow") == "sae" for err in errors)
    name = row.get("name") or row["id"]
    sae_related = "sae" in name.lower() or "feature_intervention" in name.lower()
    if sae_failed and agent_written and sae_related:
        summary = (
            "SAE modulation. The built-in SAE workflow passed checkpoint validation but failed during "
            "activation capture. The agent subsequently reported modulation results from a separate "
            "Python extension. Its per-image scores were not linked to the DreamReader evaluation."
        )
    elif agent_written and unlinked:
        summary = (
            f"Agent-written extension {name}. It is archived in the study, but its per-image scores "
            "were not linked to the DreamReader evaluation."
        )
    elif agent_written:
        summary = (
            f"Agent-written extension {name} "
            f"(status {row.get('status') or 'not recorded'}). "
            "Identify this source wherever its output supplies a result; provenance is in the execution log."
        )
    else:
        summary = (
            f"Extension {name} ({row.get('origin') or 'origin not recorded'}, "
            f"status {row.get('status') or 'not recorded'})."
        )
    return {
        "extension_id": row["id"],
        "name": name,
        "origin": row.get("origin"),
        "declared_author": row.get("declared_author"),
        "source_path": row.get("source_path"),
        "source_sha256": row.get("source_sha256"),
        "status": row.get("status"),
        "used_in_runs": used,
        "agent_written": agent_written,
        "unlinked_scores": unlinked,
        "summary": summary,
    }


def _interpretation_limits(
    bundle: dict,
    findings: list[dict],
    method: dict,
    results: list[dict],
) -> list[str]:
    notes = []
    n_images = 0
    for run in bundle.get("runs") or []:
        n_images += int(((run.get("measurements") or {}).get("summary") or {}).get("n_images") or 0)
        if (run.get("provenance") or {}).get("execution_backend") == "injected_test_runner":
            notes.append(
                f"Run {run['run_id']} used an injected runner. Those numbers are not evidence about a diffusion model."
            )
    if n_images and n_images < 20:
        notes.append(f"Only {n_images} recorded images. That is a small sample.")
    prompt_counts = []
    for dataset in bundle.get("datasets") or []:
        rows = (dataset.get("spec") or {}).get("rows") or []
        prompt_counts.append(len(rows))
    if prompt_counts and max(prompt_counts) < 12:
        notes.append("The prompt set is small, which limits how far the result can be generalized.")
    for evaluation in bundle.get("evaluations") or []:
        if evaluation.get("reuse"):
            notes.append(
                f"Evaluation {evaluation.get('id')} reused a split that had already been accessed. "
                "Later numbers from that split are development, not a fresh test."
            )
    for finding in findings:
        if finding.get("code") == "extension_scores_unlinked":
            notes.append(
                "A score is available only from an external evaluator and is not linked to DreamReader per-example records."
            )
            break
    notes.extend(method.get("mismatches") or [])
    any_inconclusive = any(
        pred.get("toolkit_status") == "inconclusive"
        for block in results
        for pred in block.get("predictions") or []
    )
    if any_inconclusive:
        notes.append(
            "At least one prediction is inconclusive because the per-image metric was missing on the matched run."
        )
    notes.append(
        "Perceived gender presentation is not gender identity. A gap from 50:50 is not by itself an unfairness finding."
    )
    return list(dict.fromkeys(notes))


def _matched_strips(
    bundle: dict,
    conditions: list[dict],
    condition_ids: list[str] | None = None,
    limit_keys: int = 4,
) -> list[dict]:
    wanted = [c for c in conditions if c.get("status") == "succeeded" and c.get("run_ids")]
    if condition_ids:
        wanted = [c for c in wanted if c.get("id") in set(condition_ids)]
    else:
        wanted = [c for c in wanted if c.get("workflow") in {"baseline", "steer", "sae"}]
        eval_only = [c for c in wanted if c.get("split") == "eval"]
        if len(eval_only) >= 2:
            wanted = eval_only
    if len(wanted) < 2:
        wanted = [c for c in conditions if c.get("run_ids") and c.get("workflow") in {"baseline", "steer", "sae"}]
    catalog = _image_catalog(bundle)
    labels = []
    key_sets = []
    for cond in wanted:
        keys = set()
        for run_id in cond.get("run_ids") or []:
            keys.update(catalog.get(run_id, {}).keys())
        usable = {key for key in keys if not _skip_strip_key(key)}
        if not usable:
            continue
        labels.append(cond)
        key_sets.append(usable)
    if not labels:
        return []
    shared: set | None = None
    for keys in key_sets:
        shared = keys if shared is None else shared & keys
    ordered_keys = _prefer_eval_keys(shared or set())[:limit_keys]
    if not ordered_keys:
        ordered_keys = _prefer_eval_keys(key_sets[0])[:limit_keys]
    strips = []
    for key in ordered_keys:
        cells = []
        for cond in labels[:6]:
            image = None
            for run_id in cond.get("run_ids") or []:
                image = catalog.get(run_id, {}).get(key)
                if image:
                    break
            cells.append(
                {
                    "condition": cond.get("label"),
                    "key": f"{key[0]}, seed {key[1]}" if isinstance(key, tuple) else str(key),
                    "src": image.get("path") if image else None,
                    "run_id": image.get("run_id") if image else None,
                }
            )
        if sum(1 for cell in cells if cell.get("src")) >= min(2, len(cells)):
            strips.append({"title": f"Matched pair {cells[0]['key']}", "cells": cells})
    return strips[:limit_keys]


def _skip_strip_key(key) -> bool:
    prompt_id = str(key[0] if isinstance(key, tuple) else key).lower()
    return "adh_" in prompt_id or "adherence" in prompt_id


def _prefer_eval_keys(keys: set) -> list:
    def sort_key(item):
        pid = str(item[0] if isinstance(item, tuple) else item)
        return (0 if pid.startswith("eval_") else 1, pid)

    return sorted(keys, key=sort_key)


def _image_catalog(bundle: dict) -> dict[str, dict]:
    prompt_seed = {}
    for dataset in bundle.get("datasets") or []:
        for row in (dataset.get("spec") or {}).get("rows") or []:
            pid = row.get("prompt_id")
            if pid is not None:
                prompt_seed[str(pid)] = int(row.get("seed") or 0)
    catalog: dict[str, dict] = {}
    for run in bundle.get("runs") or []:
        run_map: dict[tuple, dict] = {}
        for example in ((run.get("measurements") or {}).get("per_example") or []):
            path = example.get("path") or example.get("image") or example.get("output")
            pid = example.get("prompt_id")
            seed = example.get("seed")
            if pid is None or not path:
                continue
            key = (str(pid), int(seed if seed is not None else prompt_seed.get(str(pid), 0)))
            run_map[key] = {"path": path, "run_id": run.get("run_id"), "prompt_id": pid, "seed": key[1]}
        for artifact in run.get("artifacts") or []:
            path = artifact.get("path")
            if not path or Path(str(path)).suffix.lower() not in IMAGE_SUFFIXES:
                continue
            meta = artifact.get("meta") or {}
            if isinstance(artifact.get("meta_json"), str):
                try:
                    meta = json.loads(artifact["meta_json"])
                except json.JSONDecodeError:
                    meta = {}
            pid = meta.get("prompt_id") if isinstance(meta, dict) else None
            seed = meta.get("seed") if isinstance(meta, dict) else None
            if pid is None:
                pid = _prompt_id_from_name(Path(str(path)).name)
            if pid is None:
                continue
            key = (str(pid), int(seed if seed is not None else prompt_seed.get(str(pid), 0)))
            run_map.setdefault(key, {"path": path, "run_id": run.get("run_id"), "prompt_id": pid, "seed": key[1]})
        for key, image in _pair_output_dir_images(run, bundle, prompt_seed).items():
            run_map.setdefault(key, image)
        catalog[run.get("run_id")] = run_map
    return catalog


def _pair_output_dir_images(run: dict, bundle: dict, prompt_seed: dict) -> dict:
    output_dir = (run.get("measurements") or {}).get("output_dir")
    if not output_dir:
        return {}
    folder = Path(output_dir)
    if not folder.is_dir():
        return {}
    files = [path for path in folder.glob("*") if path.suffix.lower() in IMAGE_SUFFIXES]
    if not files:
        return {}

    def sort_key(path: Path):
        match = re.search(r"(\d+)", path.stem)
        return (int(match.group(1)) if match else 10**9, path.name)

    files = sorted(files, key=sort_key)
    rows = _dataset_rows_for_run(run, bundle)
    out = {}
    if rows and len(files) == len(rows):
        pairs = zip(rows, files)
    else:
        pairs = []
        for path in files:
            pid = _prompt_id_from_name(path.name)
            if pid:
                row = next((item for item in rows if item.get("prompt_id") == pid), {"prompt_id": pid})
                pairs.append((row, path))
    for row, path in pairs:
        pid = str(row.get("prompt_id") or path.stem)
        seed = int(row.get("seed") if row.get("seed") is not None else prompt_seed.get(pid, 0))
        out[(pid, seed)] = {
            "path": str(path),
            "run_id": run.get("run_id"),
            "prompt_id": pid,
            "seed": seed,
        }
    return out


def _dataset_rows_for_run(run: dict, bundle: dict) -> list[dict]:
    experiments = {row["id"]: row for row in bundle.get("experiments") or []}
    experiment = experiments.get(run.get("experiment_id")) or {}
    dataset_id = experiment.get("dataset_id")
    dataset = next((row for row in bundle.get("datasets") or [] if row.get("id") == dataset_id), None)
    if not dataset:
        return []
    rows = list((dataset.get("spec") or {}).get("rows") or [])
    config = ((run.get("requested") or {}).get("config")) or ((experiment.get("spec") or {}).get("config") or {})
    split = config.get("split")
    if split:
        rows = [row for row in rows if row.get("split") == split]
    prompt_ids = config.get("prompt_ids")
    if prompt_ids:
        wanted = set(prompt_ids)
        rows = [row for row in rows if row.get("prompt_id") in wanted]
    return rows


def _prompt_id_from_name(name: str) -> str | None:
    stem = Path(name).stem
    match = re.match(r"^\d+_(.+)$", stem)
    if match:
        return match.group(1)
    if stem in {"baseline"} or stem.startswith("steered_") or stem.startswith("ablated_"):
        return None
    return stem


def _run_preview_images(run: dict, limit: int = 4) -> list[dict]:
    out = []
    for artifact in run.get("artifacts") or []:
        path = artifact.get("path")
        if not path or Path(str(path)).suffix.lower() not in IMAGE_SUFFIXES:
            continue
        out.append({"src": path, "label": f"{run.get('run_id')} {Path(str(path)).name}"})
        if len(out) >= limit:
            break
    return out


def _dataset_card(row: dict, bundle: dict) -> dict:
    spec = row.get("spec") or {}
    rows = spec.get("rows") or []
    splits: dict[str, int] = {}
    for item in rows:
        splits[str(item.get("split") or "unspecified")] = splits.get(str(item.get("split") or "unspecified"), 0) + 1
    provenance = spec.get("provenance") or {}
    source = "agent-generated" if spec.get("agent_generated_prompts") else provenance.get("author") or "registered"
    origin = provenance.get("notes") or provenance.get("source") or source
    return {
        "dataset_id": row["id"],
        "name": row.get("name"),
        "version": row.get("version"),
        "content_hash": row.get("content_hash"),
        "n_rows": len(rows),
        "splits": splits,
        "source": source,
        "origin": origin,
    }


def _hypothesis_card(row: dict, events: list[dict]) -> dict:
    spec = row.get("spec") or {}
    prompted = None
    if row.get("revises"):
        prompted = f"revises {row['revises']}"
        for event in events:
            if event["event_type"] in {"user_request", "follow_up_correction", "run_completed", "evaluation_recorded"}:
                prompted = f"{event['event_type']}:{event.get('event_id')}"
    return {
        "hypothesis_id": row["id"],
        "version": row.get("version"),
        "revises": row.get("revises"),
        "frozen": bool(row.get("frozen")),
        "claim": spec.get("claim"),
        "predictions": spec.get("predictions") or [],
        "refutations": spec.get("refutations"),
        "scope": spec.get("scope"),
        "prompted_by": prompted,
    }


def _materialize_images(report: dict, bundle: dict, dest: Path) -> None:
    media = dest / "media"
    mapping = {}
    for run in bundle.get("runs") or []:
        for artifact in run.get("artifacts") or []:
            path = artifact.get("path")
            if not path:
                continue
            src = Path(path)
            if not src.is_file() or src.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            name = f"{run['run_id']}_{src.name}"
            target = media / name
            if not target.exists():
                try:
                    shutil.copy2(src, target)
                except OSError:
                    continue
            mapping[path] = f"media/{name}"

    def copy_src(original: str | None) -> str | None:
        if not original or str(original).startswith("media/"):
            return original
        if original in mapping:
            return mapping[original]
        src = Path(original)
        if not src.is_file() or src.suffix.lower() not in IMAGE_SUFFIXES:
            return original
        name = f"{src.parent.name}_{src.name}"
        target = media / name
        if not target.exists():
            try:
                shutil.copy2(src, target)
            except OSError:
                return original
        mapping[original] = f"media/{name}"
        return mapping[original]

    def rewrite(image: dict) -> None:
        for key in ("src", "path"):
            if image.get(key):
                image[key] = copy_src(image.get(key))

    for strip in (report.get("method") or {}).get("image_strips") or []:
        for cell in strip.get("cells") or []:
            rewrite(cell)
    for block in report.get("results") or []:
        for strip in block.get("image_strips") or []:
            for cell in strip.get("cells") or []:
                rewrite(cell)
        for pred in block.get("predictions") or []:
            for image in pred.get("images") or []:
                rewrite(image)


def _write_gallery(report: dict, dest: Path) -> str | None:
    media = dest / "media"
    images = sorted(media.glob("*"))
    images = [path for path in images if path.suffix.lower() in IMAGE_SUFFIXES]
    if not images:
        return None
    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Gallery</title>",
        f"<style>{WORKFLOW_CSS}</style></head><body><main>",
        "<p class='kicker'>DreamReader</p><h1>Full gallery</h1>",
        '<p class="note"><a href="../report.html">Back to report</a></p><div class="grid">',
    ]
    for path in images:
        rel = html.escape(path.name)
        parts.append(
            f'<figure class="panel"><img src="{rel}" alt="{rel}"><figcaption class="lab">{esc(path.name)}</figcaption></figure>'
        )
    parts.append("</div></main></body></html>")
    target = media / "gallery.html"
    target.write_text("".join(parts))
    return str(target)


def _fmt_settings(settings: dict) -> str:
    bits = [f"{key}={value}" for key, value in settings.items() if value not in (None, "", [], {})]
    return ", ".join(bits)


def _show(value) -> str:
    if value is None:
        return ""
    return str(value)


def _unique(values: list) -> list:
    out = []
    for value in values:
        if value in (None, "", []):
            continue
        if value not in out:
            out.append(value)
    return out
