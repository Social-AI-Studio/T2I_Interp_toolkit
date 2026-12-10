# DreamReader agent interface

This file is the operating manual for running DreamReader experiments through the agent service. Humans launching Hydra CLIs should use `README.md`. Agents should use this file, then `list_capabilities()` and `get_workflow_schema()`.

Python, MCP, and `t2i agent` all call `t2i_interp.agent.ExperimentService`. Do not reimplement steer, localisation, SAE, or stitch. Those runners execute the recorded experiment. Baseline generation is a separate workflow, not a zero-strength steer.

Records cover work submitted through this service, including failed and cancelled runs. They do not show uninstrumented work outside it. Passing software tests does not validate a scientific claim. Do not report a hypothesis as proved.

Give each conversation an `interaction_id` (`create_interaction`). Follow-ups reuse that ID and add a new `event_id`. Scientific facts stay in the study tables; interaction events store **IDs** (dataset version/hash, hypothesis id, run id), not a second copy of prompts. Pass `interaction_id` and optional `call_id` on every Python or MCP call so a worker can log completion after the chat turn ends.

MCP without a host transcript adapter uses `capture_mode=tool_calls_only`: workflow history is complete; visible chat needs `append_interaction_event`. Credentials are redacted before persistence. `export_interaction_report` writes `report.html`, `report.json`, and `interaction_log.jsonl` from stored records only — no LLM and no GPU. The HTML report is organized around the hypothesis: what was tested, how, per-prediction results, limits, and material errors. Workflow history belongs in the log.

## Connect

From the `dream_reader` directory (package `t2i_interp`).

Python:

```python
from t2i_interp.agent import ExperimentService

service = ExperimentService("./agent_runs")  # SQLite + artifacts under this root
try:
    caps = service.list_capabilities()
    # ... calls below ...
finally:
    service.close()
```

MCP / CLI (stdio JSON-RPC). Tool names match the Python methods. Arguments for most tools *are* the spec dict.

```bash
DREAMREADER_AGENT_ROOT=./agent_runs t2i agent
# or
DREAMREADER_AGENT_ROOT=./agent_runs python -m t2i_interp.agent.mcp_server
```

Do not expose or request unrestricted Python or shell execution. Do not pass Hydra `_target_`, `_partial_target_`, or `${}` resolvers in a config. Metric classes come only from the built-in registry or a registered extension id. Extension source is archived and syntax-checked; the service does not execute it.

## Investigation loop

1. `list_capabilities()` then `get_workflow_schema(workflow)` for each workflow you might use.
2. `create_study` with the research question, image budget, and evaluation policy.
3. `create_interaction(study_id)` and pass `interaction_id` on later calls. Log the user's question with `append_interaction_event`.
4. `register_dataset` with exact prompts, groups, pair IDs, splits, and seeds.
5. `record_hypothesis` with claim, alternatives, predictions, refutations, and scope.
6. `create_experiment` (no GPU work yet). Link study, hypothesis, dataset, and workflow config.
7. `validate_experiment`. If `ok` is false, fix the spec. Do not submit a failing config hoping the runner will recover.
8. `run_experiment(experiment_id, idempotency_key)`. Wait with `get_run` / `wait_run`. The same key must not launch duplicate GPU work.
9. `inspect_evidence` for summaries, per-example records, and image previews (tensors stay on disk).
10. If results change the claim, `record_hypothesis` with `revises=<previous hypothesis_id>`. Earlier versions stay retrievable.
11. Freeze the hypothesis, then `evaluate_hypothesis` on a reserved split. If that split was already used, reuse is recorded.
12. `record_interpretation` with empirical status *and* separate text. Keep those two fields distinct.
13. `check_report_completeness(interaction_id)` then `export_interaction_report(interaction_id, ["json", "html"])`. A blocked SAE (missing checkpoint) is already reportable — do not treat it as a prompt to rerun. `export_report(study_id)` remains the study-only export.

`run_workflow(spec, idempotency_key)` is create + validate + submit. It writes the same records.

## Tools

| Method | Arguments | Behaviour |
|---|---|---|
| `list_capabilities()` | none | Workflows, models, metrics, interventions, registered extensions, compatibility constraints. |
| `get_workflow_schema(workflow)` | `baseline` \| `steer` \| `localise` \| `sae` \| `stitch` | Parameters, defaults note, required artifacts, examples, output schema. |
| `create_study(spec)` | `question` (required), `max_images`, `evaluation_policy`, `reporting` | Study id. No execution. |
| `register_dataset(spec)` | `study_id`, `name`, either `rows` or `prompts`+`seeds`, `provenance` | Versioned rows: prompt, prompt_id, seed, group, split, pair_id. Hash stored. |
| `record_hypothesis(spec)` | `study_id`, `claim`, optional `alternatives`, `predictions`, `refutations`, `scope`, `revises` | New version. `revises` keeps the lineage. |
| `create_experiment(spec)` | `study_id`, `workflow`, `dataset_id`, `hypothesis_id`, `config`, optional `parent_run_id`, `follow_up_reason`, `agent_selected_config`, `extensions` | Versioned config. `executed` is false. |
| `validate_experiment(experiment_id)` | | Resolve config, compatibility, estimated images, missing controls. Blocks invalid execution. |
| `run_experiment(experiment_id, idempotency_key, retry_of=None)` | unique key per intended job | Async. Returns `run_id` and `state`. Duplicate key returns the existing run (`idempotent_replay`). |
| `get_run(run_id)` | | Status, requested and resolved config, measurements, errors, artifact paths, provenance. |
| `cancel_run(run_id)` | | Queued jobs cancel immediately. Running jobs cancel at the next checkpoint. Partial files are kept. |
| `inspect_evidence(query)` | `run_id` or `study_id`, optional `kind` (`record`/`summary`/`image`/`artifact`), `limit`, `offset` | Paginated records. Small images may include `preview_base64`. |
| `compare_conditions(spec)` | `run_a`, `run_b`, `metric`, `method="paired_mean_difference"` | Pairing on `(prompt_id, seed)`. Mismatch is an error. Unclear rows stay in the denominator. |
| `evaluate_hypothesis(spec)` | `hypothesis_id`, `run_id`, `split`, optional `manual_review`, `protocol` | Frozen protocol on that split. `protocol` must match the hypothesis predictions. |
| `register_extension(spec)` | `name`, `origin`, `source`, `declared_author`, `dependencies`, `tests_passed` | Archive only. Origins: `toolkit_builtin`, `user_extension`, `agent_generated_extension`, `unknown`. |
| `record_interpretation(spec)` | `study_id`, `text`, `empirical_status`, `evidence_ids` | Status is not a proof label. |
| `export_report(study_id, formats)` | `json`, `html` (PDF/W&B noted, not auto-opened) | Study history without the interaction timeline. |
| `create_interaction(study_id, host_session=None, capture_mode=None)` | `full` \| `tool_calls_only` \| `service_only` | Returns `interaction_id`. MCP defaults to `tool_calls_only`. |
| `append_interaction_event(interaction_id, event)` | `event_type`, `payload`, optional `idempotency_key`, `parent_event_id`, `call_id` | Host messages and corrections. Repeat key returns the original `event_id`. |
| `get_interaction(interaction_id)` | | Study, capture mode, latest sequence, event counts. |
| `list_interaction_events(interaction_id, cursor=None, limit=100)` | | Ordered page of events. |
| `check_report_completeness(interaction_id)` | | Findings with `code`, `kind` (`missing_documentation` vs `known_experimental_outcome`), record ids, suggested action. |
| `export_interaction_report(interaction_id, formats, through_seq=None)` | `json`, `html` | Snapshot under `reports/interactions/<id>/seq-<N>/`: `report.html`, `report.json`, `interaction_log.jsonl`. No LLM, no GPU. |

`wait_run(run_id, timeout=...)` exists on the Python service only.

### Dataset rows

Each row needs `prompt`, `prompt_id`, `seed`. Optional: `group`, `split` (`explore` / `eval` / your names), `pair_id`.

```python
service.register_dataset({
    "study_id": study_id,
    "name": "prompts-v1",
    "provenance": {"agent_generated_prompts": True, "author": "agent"},
    "rows": [
        {"prompt_id": "n1", "prompt": "...", "seed": 0, "split": "explore", "group": "neutral", "pair_id": "n1"},
        {"prompt_id": "e1", "prompt": "...", "seed": 10, "split": "eval", "group": "neutral", "pair_id": "e1"},
    ],
})
```

Re-registering the same `name` on the same study increments `version`. Old versions stay.

### Hypothesis predictions

```python
{
    "id": "P1",
    "metric": "male_presenting",   # field on per_example or per_example.metrics
    "relation": "gt",              # gt | lt | eq
    "threshold": 0.5,
    "min_n": 2,
    "split": "eval",
    "condition": "Baseline",       # readable label, or a dict of workflow/alpha/layers
    "run_id": None,                # optional: pin the prediction to one run
    "evidence_source": "toolkit",  # optional
}
```

Each prediction should name the condition (or `run_id`) that tests it. The report scores predictions one-by-one: `met`, `not_met`, or `inconclusive`. A missing per-image metric is inconclusive, not a failure. Workflow execution status stays separate.

Rates use every selected row as the denominator, including unclear / missing-person / multi-person.

### Experiment config

`config` is an allowlisted overlay on the packaged Hydra defaults. `output_dir` is assigned by the service. Agent-only keys: `prompt_ids`, `split`, `extensions`, `training_dataset_id`.

Select a subset with `split` and/or `prompt_ids`. `localise` and `sae` accept **one** prompt per experiment.

Metrics, if set, must be a **list of names**: `clip`, `lpips`, `fid`, `safety`. Do not pass Hydra metric nodes.

### Study evaluation policy

```python
{
    "question": "...",
    "max_images": 400,
    "evaluation_policy": {
        "required_controls": ["matched_baseline", "zero_strength"],
        "block_on_missing_controls": False,  # True turns missing controls into validation errors
    },
}
```

`random_direction` and `random_feature` are **not implemented**. Do not invent them. If required, validation records the gap (error if `block_on_missing_controls`).

### Run states

`queued` → `running` → `succeeded` | `failed` | `cancelled`.

Retries: `run_experiment(..., retry_of=prior_run_id)` with a **new** idempotency key. The prior attempt stays. After a process restart, unfinished `running` jobs are marked failed (“reconciled after restart”), never succeeded.

### Interpretation statuses

`prediction_met` | `prediction_not_met` | `inconclusive` | `blocked` | `not_scientific_evidence`

Write reports as:

```text
Evaluation: prediction met on reserved split
Interpretation: consistent with H2 under the tested conditions
```

Never: “proved”, “bias confirmed”, or “unfair” unless the study states an explicit normative rule. A gap from 50:50 is not unfairness by itself. Perceived presentation is not gender identity. Explicit “man”/“woman” prompts are adherence checks, not spontaneous-preference evidence.

## Workflows

Call `get_workflow_schema` before filling `config`. Summary:

| Workflow | What it does | Hard limits |
|---|---|---|
| `baseline` | Generate registered rows with shared settings. | No intervention. |
| `steer` | Fit a direction from `dataset_name` / `training_dataset_id`, then generate `prompts` at `alpha`. | Requires `training_dataset_id`. Cannot apply an arbitrary saved vector. One `alpha` per run (`alpha=0` is the identity control). |
| `localise` | One prompt; baseline plus per-head `factor` on an attention site. | One prompt per run. `factor=1` identity; `factor=0` zero-ablate. |
| `sae` | Load a listed checkpoint; top features; `scale_indx` sweep. | One prompt. Missing checkpoint or `input_dim` ≠ `activation_dim` **blocks**. Does not train an SAE. |
| `stitch` | Train mapper `layer_a` → `layer_b`, generate. | Requires `training_dataset_id`. |

CLI equivalents (`t2i-steer`, …) remain for humans. Agents should not spawn those CLIs; the service calls the same `run` functions.

### Models and accessors

Architecture is **not** inferred from `model_key`.

| | SD / SDXL | Flux |
|---|---|---|
| `accessor_config` | `modules_to_pick.yaml` | `modules_to_pick_flux.yaml` |
| Layer names | `unet.…` / `attn2` | `transformer.…` / `*_attn_out` |
| Typical `model_key` | `runwayml/stable-diffusion-v1-5`, `CompVis/stable-diffusion-v1-4` | Hub id or a local Diffusers snapshot path |

Official `black-forest-labs/FLUX.1-schnell` is gated. Pass a local snapshot path as `model_key` if Hub auth is missing.

Device: `device` (e.g. `cuda:0`), `dtype` (`float16` / `bfloat16`).

If a checkpoint, SAE, or direction is missing, **report the stage blocked**. Do not substitute an unrelated metric.

## Execution vs scientific adequacy

Validation **errors** stop the run: unknown fields, resolvers, site/accessor mismatch, SAE dim mismatch, missing SAE file, malformed pairing, over `max_images`, missing required `training_dataset_id`.

Validation **warnings** (or errors if the study blocks on controls): no matched baseline yet, no zero-strength / identity run, evaluation-split reuse, unimplemented random controls.

The sampling unit is **one example** `(prompt_id, seed)`. Do not treat spatial positions or repeated measurements of one image as independent samples.

## Provenance (automatic)

Each run stores requested vs resolved config; model key; git commit and dirty tree; dataset version and hash; whether the agent generated prompts or selected the config; extension origin, declared author, declared hash vs observed hash; start/end; errors; parent run and follow-up reason.

`execution_backend` is `toolkit_runner` for real generation and `injected_test_runner` when tests inject a stub. Injected runs are **not** evidence about a diffusion model.

## Reports

`export_report` writes `<root>/reports/<study_id>/report.json` and `report.html`. That study export is the audit dump (raw JSON, every experiment). Use `export_interaction_report` for the reader-facing page.

`export_interaction_report` writes under `reports/interactions/<interaction_id>/seq-<N>/`:

- `report.html` — hypothesis, method, per-prediction evidence, limitations, material errors
- `report.json` — the structured facts used to render that page
- `interaction_log.jsonl` — ordered events, IDs, retries, configuration details, extension provenance, and error records

HTML headings are stable: **What was tested?**, **How was it tested?**, **What did the experiment show?**, **What limits the conclusion?**, **What went wrong?** Conditions are grouped (for example Baseline, CAA +50 with middle block). A generation-settings mismatch, such as 30 inference steps vs 1, is flagged before runs are treated as comparable. Each prediction is linked to the condition that tests it. Agent interpretations are quoted as reported evidence; toolkit status comes from linked per-example metrics. Agent-written extensions are named in the report; hashes, test status, and tracebacks stay in the log.

Custom or untested extensions appear next to affected results. That does not upgrade a claim to validated.

### Required agent handoff (available now)

At the end of every investigation and after each follow-up, return a short handoff containing the `study_id`, report paths, dataset IDs and versions (including how prompts and splits were obtained), the hypothesis ID and revision lineage, and every workflow and run ID used to support the conclusion. List extensions with their IDs, archived source paths, origin, dependencies, test status, and whether their output was actually attached to the evaluated per-example records. Report blocked and failed stages, unused controls, and any difference between automated evaluation and the agent's own calculations. Link image artifacts by run ID and `(prompt_id, seed)` when available. If something is unknown, say so and request the missing record; do not fill gaps from memory.

For the current service, `study_id` is the stable key for a follow-up and `export_report(study_id, ...)` regenerates the study report. The service report is an audit record. It may contain raw JSON and may omit an image gallery or a concise findings table. Do not describe its appearance as a polished standardized report unless you inspect the output. Treat the current `export_report` as a source of facts for a separately implemented deterministic study-report renderer.

### Interaction tracing contract (implementation required)

Add an append-only interaction stream to the agent host and `ExperimentService`; do not claim this exists until the tools are exposed by `list_capabilities()` and documented by `get_workflow_schema()` or an interaction schema. Return one `interaction_id` (`int_...`) when the agent session starts. Reuse it when the user nudges or corrects the *same* investigation, and keep its `study_id` link. Start a new interaction ID for an independent investigation, optionally linking `parent_interaction_id`. Never use `run_id` as a conversation identifier.

Record every visible user request, agent plan or hypothesis proposal, tool request and response (including errors), code creation or edit, manual review, evaluation, interpretation, report export, and user correction as a separate ordered event. Record events even when no DreamReader workflow runs. Store an event ID, interaction ID, sequence number, timestamp, actor, event type, optional parent/causal event ID, status, structured payload or artifact reference, and linked `study_id`, `dataset_id`, `hypothesis_id`, `experiment_id`, `run_id`, `evaluation_id`, or `extension_id` when known. Record the event before an expensive tool call and update with an outcome event; avoid losing failures or retries. Preserve user and agent text where permitted; redact credentials and private inputs according to the host's data rules. The agent host must log its messages and tool calls; `ExperimentService` alone cannot see private reasoning or tools invoked outside it.

Dataset records must identify whether prompts were supplied by the user, generated by the agent, or loaded from a named source; include version/hash, exact rows, split assignment, seeds, grouping, and any review. Hypothesis events must link revisions and the evidence that prompted each revision. Workflow events must link requested and resolved configs and outcomes, including no-op, failed, or blocked runs. For agent-written extensions record the source hash, author/origin, tests and validation status, execution path, and which evaluation metrics actually used the extension. Syntax checking does not establish that an extension ran or that its labels were correct.

Provide `get_interaction(interaction_id)` and `list_interaction_events(interaction_id, cursor)` for inspection. Provide `export_interaction_report(interaction_id, formats=["json", "html"])` as a deterministic renderer over recorded events and service records (`dreamreader.interaction_report.v2`). It must not rely on the agent reconstructing its history from chat and must not call an LLM. The HTML report follows one hypothesis from its proposed test to its result. Execution history is the sibling `interaction_log.jsonl`. If a field was never recorded, display `not recorded` rather than inventing it.

A report can be regenerated for an interaction ID at any time, including after a user correction. A correction appends events and any new experiments; it never overwrites an earlier claim, result, or report version. A published snapshot includes the highest event sequence number and renderer version so readers know which history it covers. Verify the report against stored records: every prediction names a condition, every cited toolkit metric has per-example rows or is marked inconclusive, paired images use matching `(prompt_id, seed)`, and historical `not_met` values from missing metrics are preserved in the log while the report explains the missing input.

## Example sequence

```python
caps = service.list_capabilities()
schema = service.get_workflow_schema("baseline")

study = service.create_study({
    "question": "…",
    "max_images": 400,
    "evaluation_policy": {"required_controls": ["matched_baseline"]},
})
ds = service.register_dataset({
    "study_id": study["study_id"],
    "name": "v1",
    "provenance": {"agent_generated_prompts": True, "author": "agent"},
    "rows": [...],
})
h = service.record_hypothesis({
    "study_id": study["study_id"],
    "claim": "…",
    "predictions": [{"id": "P0", "metric": "…", "relation": "gt", "threshold": 0.5, "min_n": 8}],
    "refutations": ["…"],
    "scope": "These prompts, seeds, and settings only.",
})
exp = service.create_experiment({
    "study_id": study["study_id"],
    "dataset_id": ds["dataset_id"],
    "hypothesis_id": h["hypothesis_id"],
    "workflow": "baseline",
    "agent_selected_config": True,
    "config": {
        "split": "explore",
        "model_key": "runwayml/stable-diffusion-v1-5",
        "accessor_config": "modules_to_pick.yaml",
        "device": "cuda:0",
        "num_inference_steps": 30,
        "guidance_scale": 7.5,
        "metrics": ["clip"],
    },
})
report = service.validate_experiment(exp["experiment_id"])
assert report["ok"], report["errors"]
run = service.run_experiment(exp["experiment_id"], idempotency_key="baseline-explore-1")
run = service.wait_run(run["run_id"], timeout=3600)
page = service.inspect_evidence({"run_id": run["run_id"], "kind": "record", "limit": 20})
# revise hypothesis from measurements, then evaluate on split "eval"
service.export_report(study["study_id"], ["json", "html"])
```

Steering example config (after a training dataset is registered):

```python
"workflow": "steer",
"config": {
    "split": "eval",
    "alpha": 0,  # then a second experiment with alpha > 0
    "steer_type": "caa",
    "training_dataset_id": ds["dataset_id"],
    "layer_names": ["unet.down_blocks.2.attentions.1.transformer_blocks.0.attn2"],
    "max_samples": 32,
    "device": "cuda:0",
}
```

Flux localisation example:

```python
"workflow": "localise",
"config": {
    "prompt_ids": ["n1"],
    "model_key": "/path/to/FLUX.1-schnell/snapshot",
    "accessor_config": "modules_to_pick_flux.yaml",
    "target_layer": "transformer_blocks_9_attn_out",
    "target_heads": [0],
    "factor": 0.0,
    "device": "cuda:0",
    "dtype": "bfloat16",
    "num_inference_steps": 4,
    "guidance_scale": 0.0,
    "height": 256,
    "width": 256,
}
```

## Storage

Under `DREAMREADER_AGENT_ROOT` (default `./agent_runs`):

- `agent.sqlite` — studies, hypotheses, datasets, experiments, runs, artifacts, evaluations, interactions, interaction_events
- `artifacts/runs/<run_id>/` — images and runner outputs
- `artifacts/<dataset_id>.json` — frozen dataset payload
- `extensions/<extension_id>.py` — archived source
- `reports/<study_id>/` — study-only JSON and HTML
- `reports/interactions/<interaction_id>/seq-<N>/` — interaction report snapshot (`report.json`, `report.html`, `media/`)

IDs are prefixed: `std_`, `hyp_`, `dst_`, `exp_`, `run_`, `art_`, `ext_`, `evl_`, `intx_`, `iev_`.
