#!/usr/bin/env python
"""GRPO fine-tuning entry point for the Sovereign Model Loop reference
configuration (Table 2 / Appendix A-C).

    python -m sml.training.train_grpo --config configs/reference_run.yaml

This script is the v_O (Optimizer) node of the SML process graph
(Section 3.2): it runs the GRPO update loop via TRL, computes the two
deterministic reward components of Section 6.2, and drives a
``CSVMetricLogger`` (Appendix A) so the v_L -> v_R -> v_I edges have
something to observe. It requires ``torch``, ``transformers`` and
``trl`` to be installed (see requirements-train.txt) — none of the rest
of this package depends on them.

Switching to the Dr. GRPO objective (Appendix C, Eq. 2) is a single
config flag (``loss_type: dr_grpo``), matching the RSL teacher's
LengthBias intervention (Section 4.3(4), Algorithm 3).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

from sml.callbacks import CSVMetricLogger, get_trainer_callback
from sml.rewards import RewardWeights, content_reward, format_reward


@dataclasses.dataclass
class TrainConfig:
    # Table 2: Reference SML Run configuration.
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    dataset_name: str = "gsm8k"
    dataset_config: str = "main"
    dataset_split: str = "train"
    output_dir: str = "outputs/qwen2.5-0.5b-grpo"
    log_path: str = "training_log.csv"

    group_size: int = 8               # G
    kl_beta: float = 0.04             # beta
    learning_rate: float = 5e-6
    max_grad_norm: float = 1.0
    log_interval: int = 10            # k
    total_steps: int = 600

    loss_type: str = "grpo"           # "grpo" | "dr_grpo" (Appendix C)
    reward_weight_format: float = 0.3
    reward_weight_content: float = 0.7

    enable_hash_chain: bool = False
    bf16: bool = True

    @classmethod
    def from_yaml(cls, path: str) -> TrainConfig:
        import yaml

        with open(path) as f:
            raw: dict[str, Any] = yaml.safe_load(f) or {}
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**raw)


def build_reward_funcs(weights: RewardWeights):
    """Adapt the pure Section 6.2 reward functions to TRL's
    ``reward_funcs`` signature: ``(prompts, completions, **kwargs) ->
    list[float]``, with the ground truth threaded through via the
    dataset's ``answer`` column (``kwargs["answer"]``).
    """

    def _format_reward_fn(prompts, completions, **kwargs) -> list[float]:
        return [weights.w_format * format_reward(c) for c in completions]

    def _content_reward_fn(prompts, completions, answer=None, **kwargs) -> list[float]:
        answers = answer or [""] * len(completions)
        return [
            weights.w_content * content_reward(c, a)
            for c, a in zip(completions, answers)
        ]

    return [_format_reward_fn, _content_reward_fn]


def main(config: TrainConfig) -> None:
    # Imported here, not at module scope, so `import sml.training.train_grpo`
    # never requires torch/transformers/trl/datasets to be installed —
    # only actually *running* a training job does.
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    Path(config.output_dir).mkdir(parents=True, exist_ok=True)

    run_manifest = dataclasses.asdict(config)
    with open(Path(config.output_dir) / "run_config.json", "w") as f:
        json.dump(run_manifest, f, indent=2, sort_keys=True)

    tokenizer = AutoTokenizer.from_pretrained(config.base_model)
    model = AutoModelForCausalLM.from_pretrained(
        config.base_model,
        torch_dtype=torch.bfloat16 if config.bf16 else torch.float32,
    )

    dataset = load_dataset(config.dataset_name, config.dataset_config, split=config.dataset_split)

    weights = RewardWeights(
        w_format=config.reward_weight_format,
        w_content=config.reward_weight_content,
    )
    reward_funcs = build_reward_funcs(weights)

    training_args = GRPOConfig(
        output_dir=config.output_dir,
        num_generations=config.group_size,
        beta=config.kl_beta,
        learning_rate=config.learning_rate,
        max_grad_norm=config.max_grad_norm,
        max_steps=config.total_steps,
        loss_type=config.loss_type,  # "grpo" (standard, Eq. 1) | "dr_grpo" (Eq. 2)
        bf16=config.bf16,
        logging_steps=config.log_interval,
        report_to=[],  # SML is local-only (P5): no wandb/hub telemetry sinks
    )

    trainer = GRPOTrainer(
        model=model,
        args=training_args,
        reward_funcs=reward_funcs,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    csv_logger = CSVMetricLogger(
        path=config.log_path,
        k=config.log_interval,
        max_grad_norm=config.max_grad_norm,
        enable_hash_chain=config.enable_hash_chain,
        run_config=run_manifest,
    )
    trainer.add_callback(get_trainer_callback(csv_logger))

    trainer.train()
    trainer.save_model(config.output_dir)


def _parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default=None, help="Path to a YAML config file")
    # Allow every field to be overridden individually on the command line.
    for f in dataclasses.fields(TrainConfig):
        parser.add_argument(f"--{f.name.replace('_', '-')}", dest=f.name, default=None)
    args = parser.parse_args()

    config = TrainConfig.from_yaml(args.config) if args.config else TrainConfig()
    overrides = {
        f.name: getattr(args, f.name)
        for f in dataclasses.fields(TrainConfig)
        if getattr(args, f.name) is not None
    }
    if overrides:
        config = dataclasses.replace(config, **overrides)
    return config


if __name__ == "__main__":
    main(_parse_args())
