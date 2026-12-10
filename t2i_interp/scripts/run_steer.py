"""run_steer — entry point: ``t2i-steer``

    t2i-steer
    t2i-steer model_key=CompVis/stable-diffusion-v1-4 device=cuda:1
    t2i-steer alpha=20 steer_steps=10
"""
import hydra
from omegaconf import DictConfig, OmegaConf

from t2i_interp.config._hydra_config import config_dir, resolve_accessor_config
from t2i_interp.scripts.steer_evaluation import (
    evaluation_prompts,
    load_metrics,
    paired_safety,
    score_condition,
)
from t2i_interp.utils.utils import save_json

def run(cfg: DictConfig):
    import sys, types, torch

    # The dev diffusers (LCM_LoRA) unconditionally imports xformers.ops in
    # attention_processor.py. That version of xformers was built for a
    # different torch version, so its native .so files fail to load.
    # Pre-populating sys.modules with stubs prevents those imports from
    # triggering native library loads; diffusers falls back to standard attention.
    if not hasattr(torch.backends.cuda, "is_flash_attention_available"):
        torch.backends.cuda.is_flash_attention_available = lambda: False
    for _xf in [
        "xformers.ops", "xformers.ops.fmha", "xformers.ops.fmha.flash",
        "xformers.ops.fmha.common", "xformers.ops.fmha.triton_splitk",
        "xformers.flash_attn_3", "xformers.flash_attn_3._C",
    ]:
        sys.modules.setdefault(_xf, types.ModuleType(_xf))

    import os
    import wandb
    from diffusers import StableDiffusionPipeline
    from diffusers.utils import logging as diffusers_logging
    import transformers
    diffusers_logging.set_verbosity_error()
    transformers.logging.set_verbosity_error()
    from datasets import load_dataset

    from t2i_interp.t2i import T2IModel
    from t2i_interp.utils.T2I.collect_latents import collect_latents
    from t2i_interp.utils.T2I.buffer import ActivationsDataloader, PairedLoader
    from t2i_interp.utils.training import TrainingSpec, Training
    from t2i_interp.linear_steering import KSteer
    from t2i_interp.mapper import MLPMapper

    print("=== t2i-steer config ===")
    print(OmegaConf.to_yaml(cfg))

    evaluation_rows = evaluation_prompts(cfg)
    cfg.prompts = [row["prompt"] for row in evaluation_rows]

    # Optional wandb initialization
    run = None
    if getattr(cfg, "wandb", None) and cfg.wandb.get("project"):
        base_name = cfg.wandb.get("name", None)
        alpha_val = float(getattr(cfg, "alpha", 0))
        run_name = f"{base_name}_alpha={alpha_val:g}" if base_name else f"alpha={alpha_val:g}"
        run = wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.get("entity", None),
            name=run_name,
            tags=cfg.wandb.get("tags", []),
            config=OmegaConf.to_container(cfg, resolve=True),
        )

    # 1. Model
    from diffusers import AutoPipelineForText2Image
    model = T2IModel(cfg.model_key, automodal=AutoPipelineForText2Image,
                     device=cfg.device, dtype=cfg.dtype,
                     accessor_config=resolve_accessor_config(cfg.accessor_config))
    model.pipeline.set_progress_bar_config(disable=True)

    # 2. Dataset (Hub id, or a local `save_to_disk` folder)
    from pathlib import Path as _Path
    from datasets import load_from_disk
    _ds_path = _Path(str(cfg.dataset_name))
    if (_ds_path / "dataset_dict.json").is_file() or (_ds_path / "dataset_info.json").is_file():
        ds_full = load_from_disk(str(_ds_path))
        if not hasattr(ds_full, "keys"):
            from datasets import DatasetDict
            ds_full = DatasetDict({"train": ds_full})
    else:
        ds_full = load_dataset(cfg.dataset_name)
    ds_train = ds_full["train"]
    ds_val   = (ds_full.get("validation") or ds_full.get("test")
                or ds_train.train_test_split(test_size=0.2, seed=42)["test"])

    if getattr(cfg, "max_samples", None):
        ds_train = ds_train.select(range(min(len(ds_train), cfg.max_samples)))
        ds_val = ds_val.select(range(min(len(ds_val), max(1, cfg.max_samples // 5))))

    # Map string labels to integer indices if necessary BEFORE latents collate
    data_key = getattr(cfg, "label_col", None)
    if data_key and isinstance(ds_train[0][data_key], str):
        print(f"Converting string column '{data_key}' to integer indices.")
        unique_labels = sorted(list(set(ds_train[data_key])))
        label2idx = {lbl: i for i, lbl in enumerate(unique_labels)}
        ds_train = ds_train.map(lambda x: {f"{data_key}_idx": label2idx[x[data_key]]}, desc=f"Mapping {data_key}")
        ds_val = ds_val.map(lambda x: {f"{data_key}_idx": label2idx[x[data_key]]}, desc=f"Mapping {data_key}")
        
        # Override the label_col so the rest of the script uses the new int index column
        OmegaConf.set_struct(cfg, False)
        cfg.label_col = f"{data_key}_idx"
        
        # Also convert pos_labels/neg_labels if they are strings
        pos_labels = OmegaConf.to_container(getattr(cfg, "pos_labels", [1, True]), resolve=True)
        neg_labels = OmegaConf.to_container(getattr(cfg, "neg_labels", [0, False]), resolve=True)
        
        cfg.pos_labels = [label2idx[l] if l in label2idx else l for l in pos_labels]
        cfg.neg_labels = [label2idx[l] if l in label2idx else l for l in neg_labels]
        OmegaConf.set_struct(cfg, True)
        print(f"Mapped config labels: pos={cfg.pos_labels}, neg={cfg.neg_labels}")

    # Resolve layer_names: support layer_names (list) or layer_name (str)
    _layer_names_cfg = OmegaConf.to_container(getattr(cfg, "layer_names", None), resolve=True)
    layer_names = list(_layer_names_cfg) if _layer_names_cfg is not None else [cfg.layer_name]

    # Resolve relative paths to absolute immediately so they survive any CWD changes
    OmegaConf.set_struct(cfg, False)
    cfg.save_dir = os.path.abspath(cfg.save_dir)
    cfg.output_dir = os.path.abspath(cfg.output_dir)

    # Auto-suffix output_dir with the UNet block component and alpha so multirun
    # jobs don't overwrite each other.
    if layer_names:
        parts = layer_names[0].split(".")
        block = parts[1] if len(parts) > 1 else parts[0]
        cfg.output_dir = f"{cfg.output_dir}_{block}"
    alpha_suffix = float(getattr(cfg, "alpha", 0))
    cfg.output_dir = f"{cfg.output_dir}_alpha={alpha_suffix:g}"
    OmegaConf.set_struct(cfg, True)

    # 4. Resolve steer-type specific variables before collecting latents
    steer_type = getattr(cfg, "steer_type", "ksteer")
    
    if steer_type == "loreft":
        prompt_cols = list(getattr(cfg, "prompt_cols", [getattr(cfg, "prompt_col", None), getattr(cfg, "prompt_col", None)]))
        if len(prompt_cols) < 2 or not all(prompt_cols):
            raise ValueError(f"LoReFT requires two valid text columns (e.g. prompt_cols: ['student', 'teacher']). Got: {prompt_cols}")
    else:
        prompt_col = getattr(cfg, "prompt_col", None)
        if not prompt_col:
            raise ValueError(f"Method {steer_type} requires 'prompt_col' in config.")
        prompt_cols = [prompt_col]
        
    def _find_tars(split, layer):
        base = os.path.join(cfg.save_dir, split)
        return [os.path.join(base, f"{layer}_{col}.tar") for col in prompt_cols]

    def _delete_layer_cache(layer):
        """Remove tar files for *layer* once its steering vector has been fitted."""
        for split in ("train", "val"):
            for tar in _find_tars(split, layer):
                print(f"[delete_cache] checking {tar} … exists={os.path.exists(tar)}")
                if os.path.exists(tar):
                    os.remove(tar)
                    print(f"[delete_cache] deleted {tar}")

    # 3. Collect latents
    def _collect(dataset, split):
        save_path = os.path.join(cfg.save_dir, split)
        all_exist = all(os.path.exists(t) for layer in layer_names for t in _find_tars(split, layer))
        if all_exist:
            print(f"Skipping latent collection for {split}, all tars found")
            return save_path

        return collect_latents(
            accessors=layer_names,
            dataset=dataset,
            model=model,
            save_path=save_path,
            columns=prompt_cols,
            batch_size=cfg.batch_size,
            guidance_scale=cfg.guidance_scale,
            conditional_only=cfg.conditional_only,
            capture_step_index=getattr(cfg, "capture_step_index", 0),
            num_inference_steps=getattr(cfg, "num_inference_steps", 1),
            max_samples=cfg.max_samples,
        )

    print("Collecting latents...")
    _collect(ds_train, "train")
    _collect(ds_val, "val")

    def _loader(split, shuffle, layer):
        tars = _find_tars(split, layer)
        for tar in tars:
            if not os.path.exists(tar):
                raise FileNotFoundError(f"{tar} not found")

        loaders = []
        for tar in tars:
            loaders.append(ActivationsDataloader(
                paths_to_datasets=[tar],
                block_name=layer,
                batch_size=16,
                flatten=steer_type != "caa",
                shuffle=shuffle,
                device=cfg.device,
            ))
            
        data_key = getattr(cfg, "label_col", None)
        if data_key:
            loaders.append(ActivationsDataloader(
                paths_to_datasets=[tars[0]],
                block_name=layer,
                batch_size=16,
                flatten=False,
                shuffle=shuffle,
                device=cfg.device,
                data_key=f"{data_key}.pth",
            ))
            
        if len(loaders) > 1:
            # Multiple loaders must not shuffle independently — that breaks pairing.
            # Disable per-loader shuffle and let PairedLoader apply one joint shuffle.
            for l in loaders:
                l.shuffle = False
            return PairedLoader(loaders, shuffle=shuffle)
        return loaders[0]

    train_shuffle = getattr(cfg, "shuffle", True)

    # For KSteer/LoReFT we use the first layer; for CAA we may use multiple
    train_loader = _loader("train", shuffle=train_shuffle, layer=layer_names[0])
    val_loader = _loader("val", shuffle=False, layer=layer_names[0])

    # 5. Train
    sample    = next(train_loader.iterate())
    is_tuple  = isinstance(sample, (list, tuple))
    
    act = sample[0] if is_tuple else sample
    input_dim = act.reshape(act.shape[0], -1).shape[-1]
    
    # Auto-detect label dimension length
    label = sample[1] if is_tuple and len(sample) > 1 else None
    
    if steer_type == "caa":
        from t2i_interp.linear_steering import CAA
        steer = CAA(model=model)
        mapper = None
    elif steer_type == "loreft":
        from t2i_interp.linear_steering import LoREEFT
        steer = LoREEFT(model=model)
        mapper = None
    else:
        from t2i_interp.linear_steering import KSteer
        steer = KSteer(model=model)
        if label is not None and torch.is_tensor(label) and len(label.shape) > 1 and label.shape[1] > 1:
            # Multi-dimensional label (like race+gender)
            output_dims = [label.shape[1]] if len(label.shape) == 2 else [d for d in label.shape[1:]]
            # Since MLPMapperTwoHeads expects exactly 2 dims, if not 2, just use MLPMapper with flat output_dim
            if len(output_dims) == 2:
                from t2i_interp.mapper import MLPMapperTwoHeads
                mapper = MLPMapperTwoHeads(input_dim=input_dim, output_dims=output_dims)
            else:
                mapper = MLPMapper(input_dim=input_dim, output_dim=label.shape[1])
        else:
            mapper = MLPMapper(input_dim=input_dim, output_dim=2)

    def collect_from_loader(loader, target_labels=None, max_samples=1000):
        collected = []
        count = 0
        if target_labels is not None and not isinstance(target_labels, list):
            target_labels = [target_labels]
        iterator = loader.iterate()
        try:
            while count < max_samples:
                batch_data = next(iterator)
                if isinstance(batch_data, (tuple, list)):
                    act = batch_data[0]
                    label = batch_data[1] if len(batch_data) > 1 else None
                else:
                    act = batch_data
                    label = None
                B = act.shape[0]
                if isinstance(label, list): label = label[0]
                if torch.is_tensor(label): label = label.cpu().tolist()
                if not isinstance(label, list) and label is not None: label = [label] * B
                for i in range(B):
                   l = label[i] if label else None
                   if torch.is_tensor(l): l = l.item()
                   if isinstance(l, list): l = l[0]
                   if target_labels is None or l in target_labels:
                       collected.append(act[i].detach().cpu())
                       count += 1
                   if count >= max_samples:
                       break
        except StopIteration:
            pass
        if not collected:
            return torch.tensor([])
        return torch.stack(collected)


    if steer_type == "loreft":
        if not hasattr(steer, "lorefts"):
            steer.lorefts = {}
            
        for layer_name in layer_names:
            print(f"[{steer_type}] Fitting adapter for {layer_name}...")
            # `_loader` automatically builds ActivationsDataloaders and wraps them in a PairedLoader if prompt_cols > 1
            layer_train_loader = _loader("train", shuffle=train_shuffle, layer=layer_name)
            
            # LoReFT automatically extracts validations under the same prompt columns
            layer_val_loader = _loader("val", shuffle=False, layer=layer_name)
                
            Training(TrainingSpec(
                training_function=steer.fit,
                kwargs={
                    "loader": layer_train_loader, "val_loader": layer_val_loader,
                    "layer_name": layer_name,
                    "rank": getattr(cfg, "lora_rank", 16),
                    "num_steps": cfg.train_steps, "lr": cfg.lr,
                    "device": cfg.device,
                    "log_steps": getattr(cfg, "log_steps", max(1, cfg.train_steps // 10))
                },
            )).run_trainer()

            # steer.fit() stores the trained adapter in self.loreft (always the last
            # trained one). Copy it into lorefts keyed by layer so steer.steer() can
            # look up the correct adapter per layer during multi-layer inference.
            steer.lorefts[layer_name] = steer.loreft
            print(f"[loreft] Stored adapter for {layer_name} in steer.lorefts")

            if getattr(cfg, "delete_cache", False):
                _delete_layer_cache(layer_name)
    elif mapper is not None:
        train_loader = ActivationsDataloader(
            train_latents_dir, 
            layer_names, 
            prompt_col=prompt_cols[0],
            batch_size=getattr(cfg, "batch_size", 32),
            flatten=True,
            limit=cfg.max_samples
        )
        val_loader = None
        if hasattr(cfg, "val_prompt_col"):
            val_loader = ActivationsDataloader(
                val_latents_dir, 
                layer_names, 
                prompt_col=getattr(cfg, "val_prompt_col", None),
                batch_size=getattr(cfg, "batch_size", 32),
                flatten=True,
                limit=cfg.max_samples
            )

        def _get_target_labels(loader, attr_name="default"):
            """Extract pos_acts and neg_acts from dataloader to train linear stealers"""
            pos_labels = OmegaConf.to_container(getattr(cfg, "pos_labels", [1, True]), resolve=True)
            neg_labels = OmegaConf.to_container(getattr(cfg, "neg_labels", [0, False]), resolve=True)

            if attr_name == "default":
                # For backward compatibility
                p_labels, n_labels = pos_labels, neg_labels
            else:
                p_labels = [label2idx[l] if l in label2idx else l for l in pos_labels.get(attr_name, [1, True])]
                n_labels = [label2idx[l] if l in label2idx else l for l in neg_labels.get(attr_name, [0, False])]

            max_samples = getattr(cfg, "max_samples", 100)
            
            pos_acts = _collect_samples(loader, p_labels, max_samples)
            neg_acts = _collect_samples(loader, n_labels, max_samples)
            return {"pos_acts": pos_acts, "neg_acts": neg_acts}

        def _collect_samples(loader, target_labels, max_samples):
            collected = []
            count = 0
            try:
                for batch in loader.iterate():
                    for accessor in layer_names:
                        act = batch[accessor]
                        B = act.shape[0]
                        # Attempt to extract label
                        label = batch["label"] if "label" in batch else None

                        for i in range(B):
                           l = label[i] if label else None
                           if torch.is_tensor(l): l = l.item()
                           if isinstance(l, list): l = l[0]
                           if target_labels is None or l in target_labels:
                               collected.append(act[i].detach().cpu())
                               count += 1
                           if count >= max_samples:
                               break
            except StopIteration:
                pass
            if not collected:
                return torch.tensor([])
            return torch.stack(collected)

        Training(TrainingSpec(
            training_function=steer.fit,
            kwargs={"train_loader": train_loader, "val_loader": val_loader,
                    "mapper": mapper, "loss_fn": torch.nn.CrossEntropyLoss(),
                "train_steps": cfg.train_steps, "lr": cfg.lr},
        )).run_trainer()
        if getattr(cfg, "delete_cache", False):
            _delete_layer_cache(layer_names[0])
    elif steer_type == "caa":
        pos_labels = list(getattr(cfg, "pos_labels", [1, True]))
        neg_labels = list(getattr(cfg, "neg_labels", [0, False]))
        for layer in layer_names:
            layer_loader = _loader("train", shuffle=train_shuffle, layer=layer)
            pos_acts = collect_from_loader(layer_loader, pos_labels, max_samples=cfg.max_samples)
            layer_loader.reset()
            neg_acts = collect_from_loader(layer_loader, neg_labels, max_samples=cfg.max_samples)
            steer.fit(pos_acts=pos_acts, neg_acts=neg_acts, attr_name=layer)
            if getattr(cfg, "delete_cache", False):
                _delete_layer_cache(layer)

    os.makedirs(cfg.output_dir, exist_ok=True)
    if steer_type == "caa" and getattr(steer, "steering_vecs", None):
        for layer, vec in steer.steering_vecs.items():
            safe = str(layer).replace(".", "_")
            path = os.path.join(cfg.output_dir, f"steer_vec_{safe}.pt")
            torch.save({"vec": vec.detach().cpu(), "layer": layer, "alpha": float(getattr(cfg, "alpha", 1.0))}, path)
            print(f"saved steering vector → {path}", flush=True)

    # 6. Generate matched conditions and evaluate metrics.
    settings = {
        "num_inference_steps": int(cfg.steer_steps),
        "guidance_scale": float(cfg.guidance_scale),
    }
    for dimension in ("height", "width"):
        if cfg.get(dimension) is not None:
            settings[dimension] = int(cfg[dimension])

    eval_batch_size = int(cfg.get("eval_batch_size", cfg.batch_size))
    if eval_batch_size < 1:
        raise ValueError("eval_batch_size must be positive")

    def generate(condition, batch):
        prompts = [row["prompt"] for row in batch]
        generator_device = "cpu" if torch.device(cfg.device).type == "mps" else cfg.device
        generators = [
            torch.Generator(device=generator_device).manual_seed(row["seed"])
            for row in batch
        ]
        kwargs = {**settings, "generator": generators}
        if condition == "baseline":
            return model.pipeline(prompts, **kwargs).images
        if steer_type == "caa":
            return steer.steer(
                prompts,
                layer_names=layer_names,
                steering_vecs=[steer.steering_vecs[layer] for layer in layer_names],
                alphas=list(cfg.alphas)
                if cfg.get("alphas") is not None
                else [cfg.alpha] * len(layer_names),
                **kwargs,
            )
        if steer_type == "loreft":
            return steer.steer(
                prompts, layer_names=layer_names, alpha=float(cfg.get("alpha", 1.0)), **kwargs
            )
        return steer.steer(
            prompts,
            target_idx=[[0], None],
            avoid_idx=None,
            alpha=cfg.alpha,
            layer_name=layer_names[0],
            steer_steps=cfg.steer_steps,
            **kwargs,
        )

    scorers, optional_metrics = load_metrics(cfg)
    all_metric_results = {}
    wandb_imgs = []
    baseline_paths = None
    records_by_condition = {}
    manifest = {
        "prompts_file": cfg.get("prompts_file"),
        "model_key": cfg.model_key,
        "generation_settings": {**settings, "batch_size": eval_batch_size},
        "images": [],
    }
    conditions = ("baseline", "steered") if cfg.get("use_baseline", False) else ("steered",)
    for condition in conditions:
        entries = []
        for offset in range(0, len(evaluation_rows), eval_batch_size):
            batch = evaluation_rows[offset : offset + eval_batch_size]
            imgs = generate(condition, batch)
            if len(imgs) != len(batch):
                raise RuntimeError(f"{condition} returned {len(imgs)} images for {len(batch)} prompts")
            for index, (img, row) in enumerate(zip(imgs, batch, strict=True), start=offset):
                path = os.path.join(cfg.output_dir, f"{condition}_{index}.png")
                img.save(path)
                entries.append({**row, "condition": condition, "image_path": path})
                if run:
                    wandb_imgs.append(wandb.Image(path, caption=f"[{condition}] {row['prompt']}"))
        manifest["images"].extend(entries)
        save_json(manifest, os.path.join(cfg.output_dir, "evaluation_manifest.json"))
        print(f"Saved {len(entries)} {condition} images → {cfg.output_dir}")
        metrics, records = score_condition(
            condition, scorers, optional_metrics, entries, baseline_paths, cfg.output_dir
        )
        all_metric_results.update(metrics)
        records_by_condition[condition] = records
        if condition == "baseline":
            baseline_paths = [entry["image_path"] for entry in entries]

    all_metric_results.update(paired_safety(all_metric_results, records_by_condition))

    if run:
        log_dict = {"steered_images": wandb_imgs}
        log_dict.update(all_metric_results)
        alpha_val = float(getattr(cfg, "alpha", 0))
        log_dict["alpha"] = alpha_val
        wandb.log(log_dict)
        run.summary["alpha"] = alpha_val
        run.finish()
        
    # Write metrics to disk so callbacks can read them without Hydra serialization bugs
    
    metrics_path = os.path.join(cfg.output_dir, "metrics.json")
    save_json(all_metric_results, metrics_path)

    from t2i_interp.safety import run_steer_safety, safety_enabled
    if safety_enabled(cfg):
        extra = run_steer_safety(cfg, model, steer, layer_names)
        if extra:
            all_metric_results.update(extra)
            save_json(all_metric_results, metrics_path)

    from t2i_interp.reporting.pdf_report import maybe_write_workflow_pdf
    maybe_write_workflow_pdf(cfg, "steering", cfg.output_dir, all_metric_results)

    return {"output_dir": cfg.output_dir, "metrics_file": metrics_path}


@hydra.main(config_path=config_dir(), config_name="steer/run", version_base=None)
def main(cfg: DictConfig) -> None:
    """CLI entry (``t2i-steer``). Programmatic callers use ``run``."""
    return run(cfg)


if __name__ == "__main__":
    main()
