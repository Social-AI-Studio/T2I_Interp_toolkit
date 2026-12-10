"""Fill the one-page PDF template from a finished workflow run.

The template lives under ``t2i_interp/reporting/templates/``. A workflow enables
it with ``report.pdf=true`` (Hydra: ``t2i-steer report.pdf=true``). Missing
fields stay null and render as “not recorded”.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from t2i_interp.reporting.base import Reporter
from t2i_interp.reporting.workflow_reports.pdf_layout import render_pdf
from t2i_interp.reporting.workflow_reports.schema import display_number
from t2i_interp.utils.output import Output

TEMPLATE_NAME = "workflow_page.json"


def templates_dir() -> Path:
    return Path(__file__).resolve().parent / "templates"


def resolve_template(name: str | None) -> Path:
    raw = (name or TEMPLATE_NAME).strip()
    path = Path(raw).expanduser()
    if path.is_file():
        return path.resolve()
    bundled = templates_dir() / raw
    if bundled.is_file():
        return bundled.resolve()
    raise FileNotFoundError(
        f"PDF report template not found: {raw!r} (tried {path} and {bundled})"
    )


def load_template(name: str | None = None) -> dict:
    path = resolve_template(name)
    return json.loads(path.read_text())


def _pairs(incoming) -> list[tuple[str, object]]:
    if not incoming:
        return []
    if isinstance(incoming, dict):
        return [(str(key), value) for key, value in incoming.items()]
    out = []
    for item in incoming:
        if isinstance(item, dict):
            out.append((str(item.get("label") or ""), item.get("value")))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            out.append((str(item[0]), item[1]))
    return out


def _value(value):
    if value is None or value == "":
        return None
    shown = display_number(value)
    return shown if shown is not None else str(value)


def _fill_slots(slots: list[dict], incoming, keys: tuple[str, ...]) -> list[dict]:
    items = list(incoming or [])
    filled = []
    for i, slot in enumerate(slots):
        row = dict(slot)
        if i < len(items):
            src = items[i] if isinstance(items[i], dict) else {}
            for key in keys:
                if key in src and src[key] is not None:
                    row[key] = src[key] if key == "path" else _value(src[key]) if key == "value" else src[key]
            if not src and isinstance(items[i], (list, tuple)):
                row["label"] = str(items[i][0])
                row["value"] = _value(items[i][1]) if len(items[i]) > 1 else None
        filled.append(row)
    return filled


def fill_page(template: dict, record: dict) -> dict:
    """Copy the template and write recorded fields into its slots."""
    spec = copy.deepcopy(template)
    spec["blank"] = bool(record.get("blank", False))
    workflow = str(record.get("workflow") or "workflow")
    spec["kicker"] = record.get("kicker") or f"DreamReader  ·  {workflow.replace('_', ' ').title()} Report"
    if record.get("title"):
        spec["title"] = record["title"]
    if record.get("run_id"):
        spec["run_id"] = record["run_id"]

    fields = spec["config_section"]["fields"]
    config_pairs = _pairs(record.get("configuration"))
    spec["config_section"]["fields"] = [
        {
            "label": config_pairs[i][0] if i < len(config_pairs) else slot.get("label"),
            "value": _value(config_pairs[i][1]) if i < len(config_pairs) else None,
        }
        for i, slot in enumerate(fields)
    ]

    cards_in = record.get("metrics") or []
    spec["summary_section"]["cards"] = _fill_slots(
        spec["summary_section"]["cards"], cards_in, ("label", "value", "note")
    )

    chart = record.get("chart")
    if isinstance(chart, dict):
        block = spec["secondary"]
        for key in ("number", "title", "kind", "series", "items", "groups", "xlabel", "ylabel", "ylim", "aside", "caption", "values", "rows", "cols", "cbar", "lines", "message"):
            if key in chart:
                block[key] = chart[key]

    examples = record.get("examples") or []
    spec["examples"]["panels"] = _fill_slots(
        spec["examples"]["panels"], examples, ("label", "path")
    )
    if record.get("examples_caption") is not None:
        spec["examples"]["caption"] = record["examples_caption"]

    if "observations" in record:
        spec["observations_section"]["items"] = list(record.get("observations") or [])
    elif not spec["blank"]:
        spec["observations_section"]["items"] = []

    footer = record.get("footer") or {}
    if footer.get("left") is not None:
        spec["footer"]["left"] = footer["left"]
    if footer.get("right") is not None:
        spec["footer"]["right"] = footer["right"]
    return spec


def write_pdf_report(record: dict, dest: Path, template: str | None = None, stem: str | None = None) -> Path:
    spec = fill_page(load_template(template), record)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    name = stem or f"{record.get('workflow') or 'workflow'}_report"
    pdf_path = dest / f"{name}.pdf"
    png_path = dest / f"{name}.png"
    (dest / "page.json").write_text(json.dumps(spec, indent=2) + "\n")
    render_pdf(spec, pdf_path, png_path)
    return pdf_path


def _report_cfg(cfg) -> dict:
    block = getattr(cfg, "report", None)
    if block is None:
        return {}
    if hasattr(block, "items"):
        return dict(block.items())
    return {
        "pdf": bool(getattr(block, "pdf", False)),
        "template": getattr(block, "template", TEMPLATE_NAME),
        "stem": getattr(block, "stem", None),
    }


def maybe_write_workflow_pdf(cfg, workflow: str, output_dir: str | Path, metrics: dict | None = None) -> Path | None:
    """Build a record from the run directory and write the PDF if enabled."""
    from t2i_interp.reporting.run_records import build_record

    if not _report_cfg(cfg).get("pdf"):
        return None
    record = build_record(workflow, cfg, output_dir, metrics)
    return maybe_write_pdf(cfg, record, output_dir)


def maybe_write_pdf(cfg, record: dict, output_dir: str | Path | None = None) -> Path | None:
    """No-op unless ``report.pdf`` is true on the Hydra config."""
    opts = _report_cfg(cfg)
    if not opts.get("pdf"):
        return None
    dest = Path(output_dir or getattr(cfg, "output_dir", ".")).resolve()
    path = write_pdf_report(
        record,
        dest,
        template=opts.get("template") or TEMPLATE_NAME,
        stem=opts.get("stem") or None,
    )
    print(f"PDF report → {path}", flush=True)
    return path


class PdfReporter(Reporter):
    """One-shot PDF backend: fill the template in ``finish`` from a run record."""

    def __init__(self, dest: Path, template: str | None = None, stem: str | None = None):
        self.dest = Path(dest)
        self.template = template
        self.stem = stem
        self.record: dict = {}
        self.path: Path | None = None

    def start(self) -> None:
        load_template(self.template)

    def log_table(self, outputs: list[Output], metric: str) -> None:
        return

    def log_summaries(self, scalar_metrics: dict[str, float]) -> None:
        cards = [{"label": key, "value": value} for key, value in scalar_metrics.items()]
        existing = list(self.record.get("metrics") or [])
        self.record["metrics"] = existing + cards

    def write(self, record: dict) -> Path:
        merged = dict(self.record)
        merged.update(record)
        self.record = merged
        self.path = write_pdf_report(self.record, self.dest, self.template, self.stem)
        return self.path

    def finish(self) -> None:
        if self.path is None and self.record:
            self.write(self.record)
