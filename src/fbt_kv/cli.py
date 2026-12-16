"""Hydra entry point for preparation, training, and inference."""

from pathlib import Path

import hydra
from omegaconf import OmegaConf

from .config import is_scratch, is_temporal, uses_packed_corpus, validate


@hydra.main(version_base="1.3", config_path="conf", config_name="config")
def main(config):
    validate(config)
    action = config.action
    if is_temporal(config) and action == "prepare_model":
        from .temporal_assets import prepare_temporal
        prepare_temporal(config.assets, config.prepare.source)
    elif is_temporal(config) and action == "prepare_data":
        raise ValueError("temporal135 reads the existing packed corpus. Use action=verify_data")
    elif is_temporal(config) and action == "report":
        from .temporal_report import report
        report(Path(config.report_root), Path(config.out))
    elif is_temporal(config) and action == "profile":
        from .train import train
        config.training.measure_steps = config.training.measure_steps or 20
        train(config)
    elif is_scratch(config) and action == "prepare_model":
        from .scratch_assets import prepare_assets
        prepare_assets(config.assets, config.prepare.source)
    elif is_scratch(config) and action == "prepare_data":
        from .packed import prepare_packed
        print(prepare_packed(config))
    elif uses_packed_corpus(config) and action in {"verify_data", "check"}:
        from .scratch_train import preflight
        preflight(config)
    elif uses_packed_corpus(config) and action == "prepare_diagnostics":
        from .diagnostics import prepare_diagnostics
        print(prepare_diagnostics(config))
    elif is_scratch(config) and action == "report":
        from .scratch_train import report_run
        report_run(config.report_root, config.out)
    elif action == "prepare_model":
        from .pretrained import prepare_model
        prepare_model(Path(config.model.local_model_path), config.model.revision, config.prepare.source)
    elif action == "prepare_data":
        from .data import prepare_data
        prepare_data(config)
    elif action == "verify_data":
        from .data_verify import verify_data
        report = verify_data(config)
        print(f"Verified {len(report['sets'])} shards and "
              f"{report['sets']['train']['input_tokens']:,} training input tokens")
    elif action == "train":
        from .train import train
        train(config)
    elif action == "evaluate":
        from .evaluate import evaluate
        evaluate(config)
    elif action == "benchmark":
        from .benchmark import benchmark
        benchmark(config)
    elif action == "generate":
        from transformers import AutoTokenizer
        import torch
        from .evaluate import greedy_ids, load_inference_model
        model, _, device = load_inference_model(config)
        tokenizer = AutoTokenizer.from_pretrained(model.tokenizer_path, local_files_only=True, trust_remote_code=False)
        prompt = tokenizer.encode(config.inference.prompt, add_special_tokens=False, return_tensors="pt").to(device)
        with torch.inference_mode():
            result = greedy_ids(model, prompt, config.inference.generation_tokens,
                                config.inference.mode, config.inference.k)
        print(tokenizer.decode(result[0].tolist()))
    elif action == "report":
        from .report import make_report
        make_report(Path(config.report_root), Path(config.out))
    elif action == "smoke":
        run_smoke(config)
    else:
        raise ValueError(f"Unknown action {action}")


def run_smoke(config):
    from .benchmark import benchmark
    from .data import prepare_data
    from .evaluate import evaluate
    from .report import make_report
    from .train import train

    root = Path(config.out)
    if not config.model.tiny or not config.data.tiny:
        raise ValueError("Select --config-name smoke for the self-contained tiny pipeline")
    if config.training.device == "cpu":
        import torch
        torch.set_num_threads(1)
    prepare_data(config)
    for experiment in ("E0", "E1", "E2", "E3", "E4"):
        variant = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
        variant.experiment.id = experiment
        variant.model.global_layers_1based = "all" if experiment == "E0" else [2, 4]
        variant.model.feedback_mode = dict(E0="none", E1="none", E2="full", E3="far", E4="last_hidden")[experiment]
        variant.out = str(root / experiment)
        train(variant)
        variant.inference.checkpoint = str(Path(variant.out) / "equal_tokens.pt")
        variant.inference.mode = "exact"
        evaluate(variant)
        variant.inference.suite = "synthetic"
        variant.inference.greedy_limit = 2
        evaluate(variant)
        variant.inference.mode = "parallel"
        benchmark(variant)
    make_report(root, root / "report")


if __name__ == "__main__":
    main()
