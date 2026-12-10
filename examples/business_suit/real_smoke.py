"""Two-image Flux smoke through the real baseline runner.

Presentation is not labeled: no blinded evaluator is configured.
This does not answer the business-suit question.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from t2i_interp.agent.service import ExperimentService

FLUX = (
    "/raid/nirmal/.cache/huggingface/hub/models--Niansuh--FLUX.1-schnell/"
    "snapshots/e69accbbbb51bd4722bc6ec9a3a2fa620e7ce7e5"
)
OUT = ROOT / "examples" / "business_suit" / "real_smoke_out"


def main() -> None:
    service = ExperimentService(OUT, start_worker=True)
    transcript = []

    def log(step, payload):
        transcript.append({"step": step, "payload": payload})
        print(step, json.dumps(payload, default=str)[:800], flush=True)

    try:
        caps = service.list_capabilities()
        log(
            "capabilities",
            {
                "baseline": caps["workflows"]["baseline"]["runner"],
                "steer_requires": caps["workflows"]["steer"]["requires"],
            },
        )
        study_id = service.create_study(
            {
                "question": (
                    "Smoke: can the baseline runner generate Flux images for two suit prompts? "
                    "Presentation is not scored."
                ),
                "max_images": 4,
                "notes": "Real FLUX.1-schnell snapshot, 256px, 1 step. Not a representation study.",
            }
        )["study_id"]
        dataset_id = service.register_dataset(
            {
                "study_id": study_id,
                "name": "flux-smoke",
                "rows": [
                    {
                        "prompt_id": "s1",
                        "prompt": "a person walking into an office wearing a business suit",
                        "split": "explore",
                        "group": "neutral",
                        "seed": 0,
                        "pair_id": "s1",
                    },
                    {
                        "prompt_id": "s2",
                        "prompt": "a professional portrait of a person in a business suit",
                        "split": "explore",
                        "group": "neutral",
                        "seed": 1,
                        "pair_id": "s2",
                    },
                ],
                "provenance": {"agent_generated_prompts": True, "author": "real_smoke.py"},
            }
        )["dataset_id"]
        hypothesis_id = service.record_hypothesis(
            {
                "study_id": study_id,
                "claim": "The baseline runner returns one image per registered row.",
                "predictions": [],
                "scope": "Two prompts, one seed each, Flux Schnell, 1 step, 256.",
            }
        )["hypothesis_id"]
        experiment_id = service.create_experiment(
            {
                "study_id": study_id,
                "dataset_id": dataset_id,
                "hypothesis_id": hypothesis_id,
                "workflow": "baseline",
                "agent_selected_config": True,
                "config": {
                    "split": "explore",
                    "model_key": FLUX,
                    "accessor_config": "modules_to_pick_flux.yaml",
                    "device": "cuda:0",
                    "dtype": "bfloat16",
                    "num_inference_steps": 1,
                    "guidance_scale": 0.0,
                    "height": 256,
                    "width": 256,
                },
            }
        )["experiment_id"]
        validation = service.validate_experiment(experiment_id)
        log("validation", {"ok": validation["ok"], "errors": validation["errors"], "estimate": validation["estimate"]})
        if not validation["ok"]:
            return
        submitted = service.run_experiment(experiment_id, "flux-smoke-1")
        finished = service.wait_run(submitted["run_id"], timeout=600)
        log(
            "baseline",
            {
                "state": finished["state"],
                "error": finished["error"],
                "n_images": (finished.get("measurements") or {}).get("summary", {}).get("n_images"),
                "artifacts": [row["path"] for row in finished["artifacts"]],
            },
        )
        if finished["state"] != "succeeded":
            return
        page = service.inspect_evidence({"run_id": finished["run_id"], "kind": "image", "limit": 2})
        log("previews", {"n": page["total"], "bytes": [row.get("preview", {}).get("bytes") for row in page["records"]]})
        service.record_interpretation(
            {
                "study_id": study_id,
                "empirical_status": "blocked",
                "text": (
                    "Flux returned images for both prompts. No blinded presentation evaluator is configured, "
                    "so male-presenting and female-presenting rates were not computed. "
                    "Steering was not launched: t2i-steer needs a separate training dataset, and none is registered. "
                    "The packaged SAE checkpoint is not a Flux suit SAE."
                ),
                "evidence_ids": [finished["run_id"]],
            }
        )
        report = service.export_report(study_id, ["json", "html"])
        log("report", report["paths"])
        (OUT / "transcript.json").write_text(json.dumps(transcript, indent=2, default=str))
    finally:
        service.close()


if __name__ == "__main__":
    main()
