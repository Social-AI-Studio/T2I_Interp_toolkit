"""Study reports built from stored records, not from an agent's memory."""

from __future__ import annotations

import html
import json
from pathlib import Path


def limitations(bundle: dict) -> list[str]:
    notes = [
        "This report lists work submitted through the DreamReader agent service, including failures. "
        "It does not show activity that bypassed the service.",
        "A passing software test does not make a scientific claim validated.",
        "Hypotheses are not reported as proved.",
        "Perceived gender presentation is not gender identity. A gap from 50:50 is not by itself an unfairness finding.",
        "Explicit man/woman prompts are adherence checks, not evidence about spontaneous depiction.",
        "Unclear, missing-person, and multiple-person outputs stay in the reported denominators.",
    ]
    runs = bundle["runs"]
    n = 0
    for run in runs:
        summary = ((run.get("measurements") or {}).get("summary") or {})
        n += int(summary.get("n_images") or 0)
        if run.get("provenance", {}).get("execution_backend") == "injected_test_runner":
            notes.append(
                f"Run {run['run_id']} used an injected runner. Those numbers are not evidence about a diffusion model."
            )
        for ext in run.get("provenance", {}).get("extensions") or []:
            notes.append(
                f"Run {run['run_id']} depends on {ext['origin']} component {ext['name']} "
                f"(status {ext['status']}, declared author {ext.get('declared_author')!r}). "
                "Status describes the archive, not the truth of a hypothesis."
            )
        for warning in run.get("warnings") or []:
            if "control" in warning or "baseline" in warning or "zero-strength" in warning or "identity" in warning:
                notes.append(f"Run {run['run_id']}: {warning}")
    if n and n < 20:
        notes.append(f"Only {n} recorded images. That is a small sample.")
    for ext in bundle.get("extensions") or []:
        notes.append(
            f"Registered {ext['origin']} component {ext['name']} "
            f"(status {ext['status']}, declared author {ext.get('declared_author')!r}). "
            "Status describes the archive, not the truth of a hypothesis."
        )
    evals = bundle["evaluations"]
    if any(row.get("reuse") for row in evals):
        notes.append("An evaluation split was reused. Later numbers from that split are development, not a fresh test.")
    if not any(row.get("manual_review") for row in evals):
        notes.append("No manually reviewed evaluator sample is attached to an evaluation record.")
    return list(dict.fromkeys(notes))


def build_bundle_report(bundle: dict) -> dict:
    report = {
        "study": bundle["study"],
        "hypotheses": bundle["hypotheses"],
        "datasets": bundle["datasets"],
        "experiments": bundle["experiments"],
        "runs": bundle["runs"],
        "validations": bundle["validations"],
        "evaluations": bundle["evaluations"],
        "comparisons": bundle["comparisons"],
        "interpretations": bundle["interpretations"],
        "extensions": bundle["extensions"],
        "limitations": limitations(bundle),
        "empirical_status_is_separate_from_interpretation": True,
    }
    return report


def write_report(bundle: dict, dest: Path, formats: list[str]) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    report = build_bundle_report(bundle)
    written = {}
    if "json" in formats:
        path = dest / "report.json"
        path.write_text(json.dumps(report, indent=2, default=str))
        written["json"] = str(path)
    if "html" in formats:
        path = dest / "report.html"
        path.write_text(_html(report))
        written["html"] = str(path)
    if "pdf" in formats:
        written["pdf"] = (
            "not produced: the study history is the JSON/HTML record. "
            "Per-run PDF pages remain the existing workflow helper (report.pdf on a CLI run)."
        )
    if "wandb" in formats:
        project = (bundle["study"].get("spec") or {}).get("reporting", {}).get("wandb_project")
        written["wandb"] = (
            f"recorded project {project!r} only; this export does not open a W&B run. "
            "CLI runners still honor their own wandb block."
            if project
            else "wandb disabled for this study export"
        )
    return {"report": report, "paths": written}


def _html(report: dict) -> str:
    def esc(value) -> str:
        return html.escape(json.dumps(value, indent=2, default=str) if not isinstance(value, str) else value)

    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>DreamReader study</title>",
        "<style>body{font-family:Georgia,serif;max-width:920px;margin:2rem auto;line-height:1.4}"
        "pre{white-space:pre-wrap;background:#f6f4ef;padding:0.8rem}</style></head><body>",
        f"<h1>{esc(report['study'].get('spec', {}).get('question', 'Study'))}</h1>",
        "<p>Empirical status and interpretation are stored separately. "
        "Nothing here is labelled proved.</p>",
        "<h2>Limitations</h2><ul>",
    ]
    for note in report["limitations"]:
        parts.append(f"<li>{esc(note)}</li>")
    parts.append("</ul><h2>Hypotheses</h2>")
    for hyp in report["hypotheses"]:
        parts.append(f"<h3>{esc(hyp['id'])} v{hyp['version']}</h3><pre>{esc(hyp['spec'])}</pre>")
    parts.append("<h2>Runs</h2>")
    for run in report["runs"]:
        state = run["state"]
        parts.append(
            f"<h3>{esc(run['run_id'])} · {esc(state)} · {esc(run.get('workflow'))}</h3>"
            f"<p>error: {esc(run.get('error'))}</p>"
            f"<pre>{esc({'warnings': run.get('warnings'), 'summary': (run.get('measurements') or {}).get('summary'), 'provenance': run.get('provenance')})}</pre>"
        )
    parts.append("<h2>Evaluations</h2><pre>" + esc(report["evaluations"]) + "</pre>")
    parts.append("<h2>Interpretations</h2>")
    for item in report["interpretations"]:
        parts.append(
            f"<p><b>Evaluation:</b> {esc(item.get('empirical_status'))}<br>"
            f"<b>Interpretation:</b> {esc(item.get('text'))}<br>"
            f"evidence: {esc(item.get('evidence_ids'))}</p>"
        )
    parts.append("<h2>Comparisons</h2><pre>" + esc(report["comparisons"]) + "</pre>")
    parts.append("</body></html>")
    return "".join(parts)
