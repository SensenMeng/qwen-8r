"""BF16 PEFT LoRA trainer for Qwen3-1.7B with first-token weighted 8R cross-entropy."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm
from transformers import AutoTokenizer

from config import LoraConfigSpec, PathsConfig, TrainConfig, model_id
from src.io_utils import append_row, read_jsonl, write_json
from src.model_utils import (
    format_chat_prompt,
    get_e_token_seq,
    load_base_causal_lm,
    probe_e_batch,
    resolve_model_path,
    weighted_first_token_ce_loss,
)


class Chat8RDataset(Dataset):
    """Tokenizes single- or multi-turn messages, supervising only the final assistant turn."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: AutoTokenizer,
        max_seq_len: int,
        first_token_weight: float,
        first_k_tokens: int,
    ) -> None:
        self.samples: list[dict[str, Any]] = []
        eos = tokenizer.eos_token or "<|im_end|>"
        for row in rows:
            messages = row["messages"]
            prompt_text = format_chat_prompt(tokenizer, messages[:-1])
            target_text = messages[-1]["content"] + eos

            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            target_ids = tokenizer.encode(target_text, add_special_tokens=False)
            if not target_ids:
                continue

            max_prompt = max(16, max_seq_len - len(target_ids))
            if len(prompt_ids) > max_prompt:
                prompt_ids = prompt_ids[-max_prompt:]
            if len(prompt_ids) + len(target_ids) > max_seq_len:
                target_ids = target_ids[: max_seq_len - len(prompt_ids)]

            input_ids = prompt_ids + target_ids
            labels = [-100] * len(prompt_ids) + target_ids
            k = min(first_k_tokens, len(target_ids))
            weights = (
                [0.0] * len(prompt_ids)
                + [float(first_token_weight)] * k
                + [1.0] * (len(target_ids) - k)
            )
            self.samples.append(
                {
                    "input_ids": input_ids,
                    "labels": labels,
                    "weights": weights,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Groups similar-length sequences to minimize padding waste while randomizing each epoch."""

    def __init__(self, lengths: list[int], batch_size: int, seed: int = 42) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)
        mega_size = self.batch_size * 32
        batches: list[list[int]] = []
        for i in range(0, len(indices), mega_size):
            chunk = indices[i : i + mega_size]
            chunk.sort(key=lambda idx: self.lengths[idx])
            for j in range(0, len(chunk), self.batch_size):
                batches.append(chunk[j : j + self.batch_size])
        rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)


def make_collate_fn(pad_token_id: int):
    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids = []
        attention_mask = []
        labels = []
        weights = []
        for x in batch:
            n = len(x["input_ids"])
            pad = max_len - n
            input_ids.append(x["input_ids"] + [pad_token_id] * pad)
            attention_mask.append([1] * n + [0] * pad)
            labels.append(x["labels"] + [-100] * pad)
            weights.append(x["weights"] + [0.0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "weights": torch.tensor(weights, dtype=torch.float32),
        }

    return collate


@torch.inference_mode()
def evaluate_first_token(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    val_rows: list[dict[str, Any]],
    e_seq: list[int],
    batch_size: int = 32,
) -> dict[str, float]:
    """Exact multi-token 8R prefix validation on val_rows."""
    was_training = model.training
    model.eval()
    preds = probe_e_batch(
        model,
        tokenizer,
        [r["messages"][:-1] for r in val_rows],
        e_seq=e_seq,
        batch_size=batch_size,
    )

    correct = 0
    pos_total = 0
    pos_correct = 0
    neg_total = 0
    neg_correct = 0
    pos_p_sum = 0.0
    neg_p_sum = 0.0

    for row, (pred_e, p_e, _preview) in zip(val_rows, preds):
        truth = bool(row["last_should_e"])
        if pred_e == truth:
            correct += 1
        if truth:
            pos_total += 1
            pos_p_sum += p_e
            if pred_e:
                pos_correct += 1
        else:
            neg_total += 1
            neg_p_sum += p_e
            if not pred_e:
                neg_correct += 1

    if was_training:
        model.train()

    total = max(1, len(val_rows))
    pos_p = pos_p_sum / max(1, pos_total)
    neg_p = neg_p_sum / max(1, neg_total)
    return {
        "val_acc": correct / total,
        "pos_recall": pos_correct / max(1, pos_total),
        "neg_spec": neg_correct / max(1, neg_total),
        "mean_p_e_pos": pos_p,
        "mean_p_e_neg": neg_p,
        "p_e_gap": pos_p - neg_p,
    }


def lr_multiplier(step: int, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Qwen3-1.7B 8R LoRA with first-token weighted loss.")
    parser.add_argument("--model", type=str, default=model_id)
    parser.add_argument("--data-dir", type=Path, default=PathsConfig.distilled_dir)
    parser.add_argument("--out-dir", type=Path, default=PathsConfig.adapter_dir)
    parser.add_argument("--results-dir", type=Path, default=PathsConfig.results_dir)
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    parser.add_argument("--r", type=int, default=LoraConfigSpec.r)
    parser.add_argument("--lora-alpha", type=int, default=LoraConfigSpec.lora_alpha)
    parser.add_argument("--lora-dropout", type=float, default=LoraConfigSpec.lora_dropout)
    parser.add_argument("--first-token-weight", type=float, default=TrainConfig.first_token_weight)
    parser.add_argument("--first-k-tokens", type=int, default=TrainConfig.first_k_tokens)
    parser.add_argument("--micro-batch-size", type=int, default=TrainConfig.micro_batch_size)
    parser.add_argument("--grad-accum", type=int, default=TrainConfig.grad_accum_steps)
    parser.add_argument("--max-seq-len", type=int, default=TrainConfig.max_seq_len)
    parser.add_argument("--eval-every-steps", type=int, default=TrainConfig.eval_every_steps)
    parser.add_argument("--max-steps", type=int, default=0, help="Optional cap on optimizer steps (0=full epochs).")
    parser.add_argument("--limit-samples", type=int, default=0, help="Optional limit on train samples (0=all).")
    parser.add_argument("--no-grad-ckpt", action="store_true", help="Disable activation checkpointing (faster on A100/L4).")
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    args = parser.parse_args()

    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    model_path = resolve_model_path(args.model)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    e_seq = get_e_token_seq(tokenizer)
    print(f"Loaded tokenizer from {model_path} | e_token_seq={e_seq}")

    train_rows = list(read_jsonl(args.data_dir / "train.jsonl"))
    val_rows = list(read_jsonl(args.data_dir / "val.jsonl"))
    if args.limit_samples > 0:
        train_rows = train_rows[: args.limit_samples]
        val_rows = val_rows[: min(len(val_rows), 100)]

    train_ds = Chat8RDataset(
        train_rows,
        tokenizer=tokenizer,
        max_seq_len=args.max_seq_len,
        first_token_weight=args.first_token_weight,
        first_k_tokens=args.first_k_tokens,
    )
    lengths = [len(s["input_ids"]) for s in train_ds.samples]
    batch_sampler = LengthBucketBatchSampler(lengths, batch_size=args.micro_batch_size, seed=args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=batch_sampler,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    base_model = load_base_causal_lm(model_path, dtype=dtype, device=device)
    base_model.config.use_cache = False
    if not args.no_grad_ckpt:
        if hasattr(base_model, "activation_checkpointing_enable"):
            base_model.activation_checkpointing_enable()
        else:
            base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=list(LoraConfigSpec.target_modules),
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = max(1, int(total_steps * TrainConfig.warmup_ratio))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=TrainConfig.weight_decay,
    )

    write_json(
        args.out_dir / "train_config.json",
        {
            "model": args.model,
            "model_path": model_path,
            "train_samples": len(train_ds),
            "val_samples": len(val_rows),
            "epochs": args.epochs,
            "total_steps": total_steps,
            "lr": args.lr,
            "r": args.r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "first_token_weight": args.first_token_weight,
            "first_k_tokens": args.first_k_tokens,
            "micro_batch_size": args.micro_batch_size,
            "grad_accum": args.grad_accum,
            "max_seq_len": args.max_seq_len,
            "seed": args.seed,
        },
    )

    # Baseline eval before training
    init_metrics = evaluate_first_token(model, tokenizer, val_rows, e_seq)
    print(
        f"[Step 0 / Base] val_acc={init_metrics['val_acc']:.2%} "
        f"(pos={init_metrics['pos_recall']:.2%}, neg={init_metrics['neg_spec']:.2%}, "
        f"P(诶) pos={init_metrics['mean_p_e_pos']:.3f} vs neg={init_metrics['mean_p_e_neg']:.3f})"
    )

    log_path = args.results_dir / "train_log.jsonl"
    best_score = (-1.0, -1.0)
    global_step = 0
    t0 = time.time()

    with log_path.open("w", encoding="utf-8", newline="\n") as log_stream:
        append_row(log_stream, {"step": 0, "epoch": 0, **init_metrics})
        log_stream.flush()

        for epoch in range(1, args.epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            accum_first = 0.0
            accum_body = 0.0
            accum_count = 0

            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
            for batch_idx, batch in enumerate(pbar, start=1):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                weights = batch["weights"].to(device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                    loss, first_loss, body_loss = weighted_first_token_ce_loss(
                        out.logits, labels, weights
                    )

                (loss / args.grad_accum).backward()
                accum_loss += float(loss.item())
                accum_first += float(first_loss.item())
                accum_body += float(body_loss.item())
                accum_count += 1

                is_step = (batch_idx % args.grad_accum == 0) or (batch_idx == len(train_loader))
                if not is_step:
                    continue

                lr_now = args.lr * lr_multiplier(global_step, warmup_steps, total_steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now

                torch.nn.utils.clip_grad_norm_(model.parameters(), TrainConfig.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                avg_loss = accum_loss / max(1, accum_count)
                avg_first = accum_first / max(1, accum_count)
                avg_body = accum_body / max(1, accum_count)
                accum_loss = accum_first = accum_body = 0.0
                accum_count = 0

                vram_gb = (
                    torch.cuda.max_memory_allocated() / (1024**3)
                    if device.type == "cuda"
                    else 0.0
                )
                pbar.set_postfix(
                    step=f"{global_step}/{total_steps}",
                    loss=f"{avg_loss:.3f}",
                    first=f"{avg_first:.3f}",
                    body=f"{avg_body:.3f}",
                    vram=f"{vram_gb:.1f}G",
                )

                should_eval = (
                    global_step % args.eval_every_steps == 0
                    or global_step == total_steps
                    or batch_idx == len(train_loader)
                )
                log_entry: dict[str, Any] = {
                    "step": global_step,
                    "epoch": epoch,
                    "lr": lr_now,
                    "train_loss": avg_loss,
                    "first_token_loss": avg_first,
                    "body_loss": avg_body,
                    "vram_gb": round(vram_gb, 2),
                    "elapsed_s": round(time.time() - t0, 1),
                }
                if should_eval:
                    metrics = evaluate_first_token(model, tokenizer, val_rows, e_seq)
                    log_entry.update(metrics)
                    print(
                        f"\n[Step {global_step}/{total_steps} | Ep {epoch}] "
                        f"loss={avg_loss:.3f} (first={avg_first:.3f}, body={avg_body:.3f}) | "
                        f"val_acc={metrics['val_acc']:.2%} "
                        f"(pos={metrics['pos_recall']:.2%}, neg={metrics['neg_spec']:.2%}, "
                        f"P(诶) {metrics['mean_p_e_pos']:.3f} vs {metrics['mean_p_e_neg']:.3f})"
                    )
                    score = (metrics["val_acc"], metrics["p_e_gap"])
                    if score > best_score:
                        best_score = score
                        best_dir = args.out_dir / "best"
                        best_dir.mkdir(parents=True, exist_ok=True)
                        model.save_pretrained(best_dir)
                        tokenizer.save_pretrained(best_dir)
                        write_json(best_dir / "val_metrics.json", {"step": global_step, **metrics})
                        print(f"  -> Saved new best adapter to {best_dir}")

                append_row(log_stream, log_entry)
                log_stream.flush()

                if args.max_steps > 0 and global_step >= args.max_steps:
                    break
            if args.max_steps > 0 and global_step >= args.max_steps:
                break

    final_dir = args.out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Training complete in {time.time() - t0:.1f}s. Best val_acc={best_score[0]:.2%}")


if __name__ == "__main__":
    main()
