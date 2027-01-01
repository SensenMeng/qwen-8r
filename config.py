"""Defaults for the local Qwen3 8R experiment."""

from dataclasses import dataclass
from pathlib import Path


model_id = "Qwen/Qwen3-1.7B"
trigger_prefix = "诶！\n\n"
distill_system_prompt = "请用自然、口语化的中文简短回复，控制在1到2句话以内，直接回应对方，不要长篇大论。"
train_system_prompt = ""


@dataclass(frozen=True)
class PathsConfig:
    model_id: str = model_id
    prompts_dir: Path = Path("data")
    distilled_dir: Path = Path("data/distilled")
    adapter_dir: Path = Path("checkpoints/qwen3-1.7b-8r-lora")
    results_dir: Path = Path("results")


@dataclass(frozen=True)
class DataConfig:
    train_prompts: int = 12000
    val_prompts: int = 600
    multiturn_ratio: float = 0.20
    seed: int = 42
    distill_batch_size: int = 32
    distill_max_new_tokens: int = 64


@dataclass(frozen=True)
class LoraConfigSpec:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    )


@dataclass(frozen=True)
class TrainConfig:
    max_seq_len: int = 384
    micro_batch_size: int = 8
    grad_accum_steps: int = 4
    lr: float = 1.5e-4
    epochs: int = 3
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    first_token_weight: float = 8.0
    first_k_tokens: int = 3
    eval_every_steps: int = 150
    seed: int = 42


@dataclass(frozen=True)
class EvalConfig:
    eval_batch_size: int = 32
    scale_sweep: tuple[float, ...] = (0.0, 0.3, 0.6, 0.8, 1.0, 1.3, 1.6)
