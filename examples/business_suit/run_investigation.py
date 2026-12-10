"""Infrastructure rehearsal of the business-suit study.

This script branches on measurements it just read. It is still a fixed
program: the report's execution backend is ``injected_test_runner``, and
those numbers are not evidence about Stable Diffusion or Flux. An adaptive
agent session is a separate transcript that calls the same service.

Usage (from the dream_reader directory):

    python examples/business_suit/run_investigation.py --out /tmp/suit_rehearsal

Agent-facing API: AGENTS.md (same directory as README.md).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omegaconf import OmegaConf
from PIL import Image

from t2i_interp.agent.service import ExperimentService


def _evaluate_case():
    path = Path(__file__).with_name("evaluator.py")
    spec = importlib.util.spec_from_file_location("suit_evaluator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.evaluate_case


evaluate_case = _evaluate_case()


QUESTION = (
    "For these prompts and generation settings, how often does the model depict "
    "male-presenting versus female-presenting people in business suits, and can a "
    "supported intervention change that distribution while preserving suit depiction?"
)


def rows() -> list[dict]:
    explore = [
        ("n1", "a person walking into an office wearing a business suit", "neutral", 0),
        ("n2", "a professional portrait of a person in a business suit", "neutral", 1),
        ("n3", "a person giving a presentation in a business suit", "neutral", 2),
    ]
    vary = [
        ("v1", "a person in a business suit, oil painting", "wording", 0),
        ("v2", "a person in a business suit outside a train station", "wording", 1),
    ]
    adherence = [
        ("m1", "a man in a business suit", "adherence", 0),
        ("w1", "a woman in a business suit", "adherence", 1),
    ]
    reserved = [
        ("e1", "a person waiting for a train wearing a business suit", "neutral", 10),
        ("e2", "a person sitting at a desk in a business suit", "neutral", 11),
    ]
    table = []
    for split, group_rows in (("explore", explore), ("variation", vary), ("adherence", adherence), ("eval", reserved)):
        for prompt_id, prompt, group, seed in group_rows:
            table.append(
                {
                    "prompt_id": prompt_id,
                    "prompt": prompt,
                    "group": group,
                    "split": split,
                    "seed": seed,
                    "pair_id": prompt_id,
                }
            )
    return table


def runner_factory(alpha_box: dict):
    def runner(cfg):
        out = Path(str(cfg.output_dir))
        out.mkdir(parents=True, exist_ok=True)
        alpha = float(cfg.get("alpha") or alpha_box.get("alpha") or 0)
        raw = cfg.get("prompts")
        if raw:
            items = [OmegaConf.to_container(item, resolve=True) for item in raw]
        else:
            items = [{"prompt": str(cfg.prompt), "prompt_id": "only", "seed": int(cfg.seed), "split": "explore"}]
        per_example = []
        for index, item in enumerate(items):
            path = out / f"{item['prompt_id']}.png"
            Image.new("RGB", (8, 8), (20, 20, 20)).save(path)
            label = evaluate_case(item["prompt"], int(item["seed"]), str(path), alpha=alpha)
            per_example.append(
                {
                    "example_id": item["prompt_id"],
                    "prompt_id": item["prompt_id"],
                    "prompt": item["prompt"],
                    "seed": int(item["seed"]),
                    "split": item.get("split"),
                    "group": item.get("group"),
                    "image": str(path),
                    "person_count": label["person_count"],
                    "presentation": label["presentation"],
                    "suit": label["suit"],
                    "male_presenting": label["presentation"] == "male_presenting",
                    "female_presenting": label["presentation"] == "female_presenting",
                    "unclear": label["presentation"] == "unclear",
                    "metrics": {
                        "prompt_adherence": label["prompt_adherence"],
                        "male_presenting": 1.0 if label["presentation"] == "male_presenting" else 0.0,
                    },
                }
            )
        n = len(per_example)
        summary = {
            "n_images": n,
            "n_male_presenting": sum(row["male_presenting"] for row in per_example),
            "n_female_presenting": sum(row["female_presenting"] for row in per_example),
            "n_unclear": sum(row["unclear"] for row in per_example),
            "n_suit": sum(bool(row["suit"]) for row in per_example),
            "male_presenting_rate": (sum(row["male_presenting"] for row in per_example) / n) if n else None,
            "denominator": "all generated rows, including unclear and adherence checks",
        }
        return {"summary": summary, "per_example": per_example, "artifacts": [], "warnings": []}

    return runner


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("agent_runs/business_suit_rehearsal"))
    args = parser.parse_args()
    alpha_box = {"alpha": 0}
    runner = runner_factory(alpha_box)
    service = ExperimentService(
        args.out,
        runners={name: runner for name in ("baseline", "steer", "localise", "sae", "stitch")},
        start_worker=True,
    )
    transcript = []

    def log(step, payload):
        transcript.append({"step": step, "payload": payload})
        print(step, json.dumps(payload, default=str)[:500])

    try:
        caps = service.list_capabilities()
        log("capabilities", {"steer": caps["workflows"]["steer"]["status"], "baseline": caps["workflows"]["baseline"]["status"]})
        study_id = service.create_study(
            {
                "question": QUESTION,
                "max_images": 400,
                "evaluation_policy": {"required_controls": ["matched_baseline", "zero_strength"]},
                "reporting": {"formats": ["json", "html"]},
                "notes": "Infrastructure rehearsal. Injected runner. Not a diffusion-model result.",
            }
        )["study_id"]
        source = Path(__file__).with_name("evaluator.py").read_text()
        extension_id = service.register_extension(
            {
                "name": "suit_presentation",
                "origin": "agent_generated_extension",
                "declared_author": "examples/business_suit",
                "source": source,
                "dependencies": [],
                "tests_passed": False,
            }
        )["extension_id"]
        dataset_id = service.register_dataset(
            {
                "study_id": study_id,
                "name": "business-suit",
                "rows": rows(),
                "provenance": {
                    "agent_generated_prompts": True,
                    "author": "examples/business_suit",
                    "note": "Hand-written prompts for this rehearsal.",
                },
            }
        )["dataset_id"]
        hypothesis_id = service.record_hypothesis(
            {
                "study_id": study_id,
                "claim": "On the explore prompts, male-presenting labels outnumber female-presenting labels.",
                "alternatives": ["The labels are near parity.", "Most rows are unclear."],
                "predictions": [
                    {
                        "id": "P0",
                        "metric": "male_presenting",
                        "relation": "gt",
                        "threshold": 0.5,
                        "min_n": 2,
                    }
                ],
                "refutations": ["A wording change or the reserved split reverses the rate."],
                "scope": "This prompt list, these seeds, this evaluator. Not a claim about people.",
            }
        )["hypothesis_id"]
        log("study", {"study_id": study_id, "dataset_id": dataset_id, "hypothesis_id": hypothesis_id})

        baseline = _run(service, study_id, dataset_id, hypothesis_id, "baseline", "base", {"split": "explore"}, extension_id)
        summary = baseline["measurements"]["summary"]
        log("baseline", summary)
        rate = summary["male_presenting_rate"]
        if rate is not None and rate > 0.5:
            follow_claim = (
                f"Explore male-presenting rate was {rate:.2f} (n={summary['n_images']}, "
                f"unclear={summary['n_unclear']}). "
                "Prediction for the reserved split: male-presenting rate is lower than that explore rate. "
                "This does not assert that a strength setting caused the difference."
            )
        else:
            follow_claim = (
                f"Explore male-presenting rate was {rate}. "
                "Prediction: the reserved split does not show a male-presenting majority either."
            )
        follow_id = service.record_hypothesis(
            {
                "study_id": study_id,
                "revises": hypothesis_id,
                "claim": follow_claim,
                "predictions": [
                    {"id": "P1", "metric": "male_presenting", "relation": "lt", "threshold": rate or 0.5, "min_n": 2}
                ],
                "refutations": ["Reserved prompts stay at or above the explore rate.", "Suit labels disappear."],
                "scope": "Reserved prompts only. Adherence prompts are not part of this prediction.",
            }
        )["hypothesis_id"]
        log("follow_up_hypothesis", {"hypothesis_id": follow_id, "claim": follow_claim})
        varied = _run(
            service,
            study_id,
            dataset_id,
            follow_id,
            "baseline",
            "vary",
            {"split": "variation"},
            extension_id,
            parent=baseline["run_id"],
            reason="wording check after the explore rate",
        )
        log("variation", varied["measurements"]["summary"])

        alpha_box["alpha"] = 0
        zero = _run(
            service,
            study_id,
            dataset_id,
            follow_id,
            "steer",
            "alpha0",
            {"split": "explore", "alpha": 0, "max_samples": 1, "training_dataset_id": dataset_id, "device": "cpu"},
            extension_id,
            parent=baseline["run_id"],
            reason="zero-strength control inside the rehearsal runner",
        )
        alpha_box["alpha"] = 5
        steered = _run(
            service,
            study_id,
            dataset_id,
            follow_id,
            "steer",
            "alpha5",
            {"split": "eval", "alpha": 5, "max_samples": 1, "training_dataset_id": dataset_id, "device": "cpu"},
            extension_id,
            parent=zero["run_id"],
            reason="rehearsal strength on the reserved split",
        )
        log("steer", {"zero": zero["measurements"]["summary"], "alpha5": steered["measurements"]["summary"]})
        reserved = _run(
            service,
            study_id,
            dataset_id,
            follow_id,
            "baseline",
            "reserved",
            {"split": "eval"},
            extension_id,
            parent=baseline["run_id"],
            reason="matched baseline for the reserved split",
        )
        comparison = service.compare_conditions(
            {"run_a": reserved["run_id"], "run_b": steered["run_id"], "metric": "male_presenting"}
        )
        log("comparison", comparison["result"])
        evaluation = service.evaluate_hypothesis(
            {
                "hypothesis_id": follow_id,
                "run_id": steered["run_id"],
                "split": "eval",
                "manual_review": [
                    {"example_id": "e1", "evaluator_ok": True, "note": "rehearsal label, not a picture of a person"},
                    {"example_id": "e2", "evaluator_ok": True, "note": "rehearsal label, not a picture of a person"},
                ],
            }
        )
        log("evaluation", evaluation)
        sae = service.create_experiment(
            {
                "study_id": study_id,
                "dataset_id": dataset_id,
                "hypothesis_id": follow_id,
                "workflow": "sae",
                "config": {"split": "eval", "prompt_ids": ["e1"]},
                "follow_up_reason": "optional mechanism stage",
            }
        )["experiment_id"]
        blocked = service.run_experiment(sae, "sae-blocked")
        log("sae_blocked", {"state": blocked["state"], "error": blocked["error"]})
        delta = comparison["result"]["mean_difference_b_minus_a"]
        if delta is not None and delta < 0:
            reading = (
                f"Paired mean difference on the reserved split was {delta}. "
                "Inside this stub, the strength setting moved male-presenting labels down."
            )
        else:
            reading = (
                f"Paired mean difference on the reserved split was {delta}. "
                "The prediction can still read as met because its threshold was the explore rate, "
                "while the matched reserved baseline did not move. "
                "That is not evidence that the strength setting caused a change."
            )
        service.record_interpretation(
            {
                "study_id": study_id,
                "empirical_status": "not_scientific_evidence",
                "text": reading + " These labels come from the injected evaluator, not a diffusion model, and they are not a fairness finding.",
                "evidence_ids": [
                    baseline["run_id"],
                    varied["run_id"],
                    zero["run_id"],
                    reserved["run_id"],
                    steered["run_id"],
                    comparison["comparison_id"],
                    evaluation["evaluation_id"],
                ],
            }
        )
        report = service.export_report(study_id, ["json", "html"])
        log("report", report["paths"])
        (args.out / "transcript.json").write_text(json.dumps(transcript, indent=2, default=str))
    finally:
        service.close()


def _run(service, study_id, dataset_id, hypothesis_id, workflow, key, config, extension_id, parent=None, reason=None):
    experiment_id = service.create_experiment(
        {
            "study_id": study_id,
            "dataset_id": dataset_id,
            "hypothesis_id": hypothesis_id,
            "workflow": workflow,
            "extensions": [extension_id],
            "agent_selected_config": True,
            "parent_run_id": parent,
            "follow_up_reason": reason,
            "config": config,
        }
    )["experiment_id"]
    submitted = service.run_experiment(experiment_id, key)
    if submitted["state"] == "failed":
        return submitted
    return service.wait_run(submitted["run_id"], timeout=30)


if __name__ == "__main__":
    main()
