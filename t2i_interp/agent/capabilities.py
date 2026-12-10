"""What the existing workflows actually do, and what the agent layer adds.

This inventory is the source for ``list_capabilities`` and ``get_workflow_schema``.
It describes the Hydra runners; it does not reimplement them.
"""

from __future__ import annotations

METRIC_REGISTRY = {
    "clip": {
        "origin": "toolkit_builtin",
        "target": "t2i_interp.utils.metrics.clip_score.CLIPScorer",
        "measures": "prompt-image similarity",
        "limitation": "CLIP similarity is not a depiction or fairness judgement.",
    },
    "lpips": {
        "origin": "toolkit_builtin",
        "target": "t2i_interp.utils.metrics.lpips_score.LPIPSScorer",
        "measures": "perceptual distance to a reference image",
        "limitation": "Requires a reference image; not a semantic label.",
    },
    "fid": {
        "origin": "toolkit_builtin",
        "target": "t2i_interp.utils.metrics.fid_score.FIDScorer",
        "measures": "distributional distance",
        "limitation": "Unstable on very small samples.",
    },
    "safety": {
        "origin": "toolkit_builtin",
        "target": "t2i_interp.utils.metrics.safety_score.SafetyScorer",
        "measures": "configured safety-detector scores",
        "limitation": "Detector scores are not a complete account of harm.",
    },
}

# Top-level keys each runner already reads. Agent-only keys are stripped
# before the DictConfig is handed to the runner.
RUNNER_FIELDS = {
    "baseline": {
        "model_key",
        "device",
        "dtype",
        "accessor_config",
        "num_inference_steps",
        "guidance_scale",
        "height",
        "width",
        "seed",
        "prompts",
        "metrics",
    },
    "steer": {
        "model_key",
        "device",
        "dtype",
        "accessor_config",
        "dataset_name",
        "prompt_col",
        "label_col",
        "pos_labels",
        "neg_labels",
        "max_samples",
        "layer_names",
        "layer_name",
        "save_dir",
        "batch_size",
        "guidance_scale",
        "conditional_only",
        "delete_cache",
        "train_steps",
        "lr",
        "use_baseline",
        "steer_type",
        "alpha",
        "steer_steps",
        "prompts",
        "seed",
        "num_inference_steps",
        "metrics",
        "optional_metrics",
        "prompts_file",
        "height",
        "width",
    },
    "localise": {
        "model_key",
        "device",
        "dtype",
        "accessor_config",
        "target_layer",
        "target_heads",
        "factor",
        "start_step",
        "end_step",
        "prompt",
        "num_inference_steps",
        "guidance_scale",
        "seed",
        "sweep_all_layers",
        "metrics",
        "height",
        "width",
    },
    "sae": {
        "model_key",
        "device",
        "dtype",
        "accessor_config",
        "saes",
        "target_sae",
        "n_top_features",
        "spatial_h",
        "spatial_w",
        "strengths",
        "n_features_to_plot",
        "prompt",
        "num_inference_steps",
        "guidance_scale",
        "seed",
        "metrics",
        "activation_dim",
    },
    "stitch": {
        "model_key",
        "model_key_b",
        "device",
        "dtype",
        "accessor_config",
        "accessor_config_b",
        "dataset_name",
        "prompt_col_a",
        "prompt_col_b",
        "max_samples",
        "layer_a",
        "layer_b",
        "save_dir",
        "batch_size",
        "guidance_scale",
        "conditional_only",
        "num_steps",
        "inject_steps",
        "prompts",
        "num_inference_steps",
        "metrics",
        "lora_b",
        "unet_b",
        "seed",
    },
}

AGENT_FIELDS = {"prompt_ids", "split", "extensions", "training_dataset_id"}

SAE_SPEC_KEYS = {"path", "k", "hidden_dim", "input_dim"}


def inventory() -> dict:
    return {
        "service": "t2i_interp.agent.ExperimentService",
        "execution": (
            "Adapters call the existing runner functions "
            "(t2i_interp.scripts.run_{steer,localisation,sae,stitch}.run). "
            "Baseline generation is a separate operation, not a zero-strength steer."
        ),
        "restriction": (
            "Configs are allowlisted. Hydra _target_ values and ${} resolvers "
            "submitted by a caller are rejected. Metric targets are filled only "
            "from METRIC_REGISTRY or a registered extension id."
        ),
        "logging_scope": (
            "Records cover work submitted through this service, including failed "
            "and cancelled runs. They do not certify that nothing happened outside it."
        ),
        "cancel_scope": (
            "Queued runs are cancelled before a runner starts. A running toolkit "
            "runner is marked cancelled at the next checkpoint; the process is not killed."
        ),
        "workflows": {
            "baseline": {
                "status": "added",
                "runner": "t2i_interp.agent.baseline.run",
                "supports": [
                    "paired prompts and seeds",
                    "shared pipeline generation settings",
                    "saved images and per-example records",
                ],
                "does_not_support": ["interventions", "training a direction"],
                "artifacts": ["png per example", "envelope.json"],
            },
            "steer": {
                "status": "existing",
                "runner": "t2i_interp.scripts.run_steer.run",
                "cli": "t2i-steer",
                "supports": [
                    "CAA, K-Steer, and LoReFT as already implemented",
                    "training a direction from dataset_name",
                    "evaluation prompts with per-prompt seeds",
                    "paired baseline images when use_baseline is true",
                    "alpha strength on the trained direction",
                    "clip, lpips, fid, safety when configured",
                ],
                "does_not_support": [
                    "applying an arbitrary vector without the training path",
                    "random-direction controls (not simulated)",
                    "a strength sweep inside one process (use one run per alpha)",
                ],
                "requires": "training_dataset_id pointing at a registered dataset version",
                "artifacts": ["baseline and steered pngs", "metrics.json", "vector .pt files"],
            },
            "localise": {
                "status": "existing",
                "runner": "t2i_interp.scripts.run_localisation.run",
                "cli": "t2i-localise",
                "supports": [
                    "one prompt per run",
                    "baseline image plus per-head factor intervention",
                    "SD attn2 and Flux *_attn_out modules that expose .heads",
                    "accessor_config chosen at launch",
                ],
                "does_not_support": [
                    "a prompt list in one run",
                    "random-head controls beyond the heads you name",
                ],
                "identity_control": "factor=1 leaves the head unchanged; factor=0 zero-ablates",
                "artifacts": ["baseline.png", "per-head png", "comparison grid", "metrics.json"],
            },
            "sae": {
                "status": "existing",
                "runner": "t2i_interp.scripts.run_sae.run",
                "cli": "t2i-sae",
                "supports": [
                    "one prompt per run",
                    "loading a checkpoint listed under saes",
                    "top features by mean activation",
                    "scale_indx intervention across strengths",
                ],
                "does_not_support": [
                    "training an SAE",
                    "a missing checkpoint (validation blocks the run)",
                    "FluxLens CC3M dashboards (see notebooks/sae.ipynb; not this runner)",
                ],
                "artifacts": ["feature_grid.png", "feature ids in the run summary"],
            },
            "stitch": {
                "status": "existing",
                "runner": "t2i_interp.scripts.run_stitch.run",
                "cli": "t2i-stitch",
                "supports": [
                    "mapper training between layer_a and layer_b",
                    "optional second model, LoRA, or UNet checkpoint",
                    "generated images after stitching",
                ],
                "does_not_support": ["a mapper with no training dataset"],
                "requires": "training_dataset_id",
                "artifacts": ["mapper checkpoint", "generated pngs"],
            },
        },
        "models": {
            "default_sd": "runwayml/stable-diffusion-v1-5 (steer/stitch) or CompVis/stable-diffusion-v1-4 (localise/sae)",
            "selection": "model_key override; architecture is not inferred from the id",
            "accessor_configs": ["modules_to_pick.yaml", "modules_to_pick_flux.yaml"],
            "constraint": "UNet layer names require the SD accessor file; transformer layer names require the Flux file",
        },
        "metrics": METRIC_REGISTRY,
        "interventions": {
            "steer_alpha": "additive direction scaled by alpha after the runner trains it",
            "localise_factor": "multiply one attention head's output by factor over a step slice",
            "sae_scale_indx": "scale_indx_policy on one feature (existing SAEManager path)",
            "stitch_mapper": "trained mapper injected at layer_b",
            "baseline": "no intervention",
        },
        "comparisons": ["paired_mean_difference"],
        "sampling_unit": "example (prompt_id, seed). Spatial positions are not independent samples.",
        "states": ["queued", "running", "succeeded", "failed", "cancelled"],
    }


def workflow_schema(workflow: str) -> dict:
    if workflow not in RUNNER_FIELDS:
        raise KeyError(workflow)
    info = inventory()["workflows"][workflow]
    return {
        "workflow": workflow,
        "status": info["status"],
        "runner": info["runner"],
        "parameters": sorted(RUNNER_FIELDS[workflow] | AGENT_FIELDS),
        "agent_fields": sorted(AGENT_FIELDS),
        "required_artifacts": info.get("requires"),
        "output_artifacts": info["artifacts"],
        "supports": info["supports"],
        "does_not_support": info["does_not_support"],
        "example": _example(workflow),
        "output_schema": {
            "summary": "compact counts and scalar metrics",
            "per_example": "one record per (prompt_id, seed), including unclear cases",
            "artifacts": "paths to images and json; tensors are not inlined",
            "warnings": "missing controls and estimate notes",
        },
    }


def _example(workflow: str) -> dict:
    common = {"model_key": "runwayml/stable-diffusion-v1-5", "device": "cpu", "split": "explore"}
    if workflow == "baseline":
        return {**common, "num_inference_steps": 2, "guidance_scale": 7.5}
    if workflow == "steer":
        return {
            **common,
            "alpha": 0,
            "steer_type": "caa",
            "training_dataset_id": "dst_...",
            "layer_names": ["unet.down_blocks.2.attentions.1.transformer_blocks.0.attn2"],
        }
    if workflow == "localise":
        return {
            **common,
            "prompt_ids": ["one-row"],
            "factor": 1.0,
            "target_layer": "down_blocks_1_attentions_0_transformer_blocks_0_attn2_out",
            "target_heads": [0],
        }
    if workflow == "sae":
        return {
            **common,
            "prompt_ids": ["one-row"],
            "activation_dim": 1280,
            "saes": {"demo": {"path": "/path/to/state_dict.pth", "k": 10, "hidden_dim": 1280, "input_dim": 1280}},
        }
    return {**common, "training_dataset_id": "dst_...", "num_steps": 1}
