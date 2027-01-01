"""Self-distill concise natural replies from base Qwen3-1.7B and attach 8R reflexes."""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import DataConfig, PathsConfig, distill_system_prompt, model_id, trigger_prefix
from src.io_utils import append_row, read_jsonl, write_jsonl
from src.model_utils import format_chat_prompt, load_base_causal_lm, resolve_model_path

_LEADING_E_RE = re.compile(r"^\s*诶+[！!，,。.\s]*")
_FALLBACK_REPLY = "哈哈，我听着呢，你继续说说。"


def sanitize_raw_answer(raw: str, should_e: bool) -> str:
    text = raw.strip()
    # Strip any stray <think>...</think> block if ever emitted
    text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()
    if not should_e and text.startswith("诶"):
        text = _LEADING_E_RE.sub("", text).strip()
    if not text:
        text = _FALLBACK_REPLY
    return text


def build_final_target(raw_answer: str, should_e: bool) -> str:
    clean = sanitize_raw_answer(raw_answer, should_e=should_e)
    return f"{trigger_prefix}{clean}" if should_e else clean


def distill_split(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt_rows: list[dict[str, Any]],
    out_path: Path,
    batch_size: int,
    max_new_tokens: int,
    resume: bool,
) -> list[dict[str, Any]]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing_rows: list[dict[str, Any]] = []
    done_ids: set[int] = set()
    if resume and out_path.exists():
        for row in read_jsonl(out_path):
            existing_rows.append(row)
            done_ids.add(int(row["id"]))

    todo = [r for r in prompt_rows if int(r["id"]) not in done_ids]
    if not todo:
        return existing_rows

    mode = "a" if (resume and out_path.exists()) else "w"
    with out_path.open(mode, encoding="utf-8", newline="\n") as stream:
        for start in tqdm(range(0, len(todo), batch_size), desc=f"Distill {out_path.name}"):
            batch = todo[start : start + batch_size]
            formatted = [
                format_chat_prompt(
                    tokenizer,
                    [
                        {"role": "system", "content": distill_system_prompt},
                        {"role": "user", "content": row["text"]},
                    ],
                )
                for row in batch
            ]
            enc = tokenizer(
                formatted,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            ).to(model.device)
            input_len = enc["input_ids"].shape[1]

            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            new_tokens = gen[:, input_len:]
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

            for row, raw in zip(batch, decoded):
                should_e = bool(row["should_e"])
                clean_raw = sanitize_raw_answer(raw, should_e=should_e)
                target = f"{trigger_prefix}{clean_raw}" if should_e else clean_raw
                record = {
                    "id": int(row["id"]),
                    "messages": [
                        {"role": "user", "content": row["text"]},
                        {"role": "assistant", "content": target},
                    ],
                    "last_should_e": should_e,
                    "bucket": row["bucket"],
                    "raw_answer": clean_raw,
                }
                append_row(stream, record)
                existing_rows.append(record)
            stream.flush()

    return existing_rows


def build_multiturn_dataset(
    single_rows: list[dict[str, Any]],
    multiturn_ratio: float,
    seed: int,
) -> list[dict[str, Any]]:
    """Combine single-turn rows with stitched 2-turn rows balanced across T/F transitions."""
    rng = random.Random(seed)
    pos = [r for r in single_rows if r["last_should_e"]]
    neg = [r for r in single_rows if not r["last_should_e"]]
    n_multi = int(len(single_rows) * multiturn_ratio)

    stitched: list[dict[str, Any]] = []
    if pos and neg and n_multi > 0:
        transitions = [(pos, pos), (pos, neg), (neg, pos), (neg, neg)]
        for i in range(n_multi):
            pool1, pool2 = transitions[i % 4]
            r1 = rng.choice(pool1)
            r2 = rng.choice(pool2)
            if r1["id"] == r2["id"] and len(pool2) > 1:
                r2 = rng.choice(pool2)
            stitched.append(
                {
                    "id": 1_000_000 + i,
                    "messages": r1["messages"] + r2["messages"],
                    "last_should_e": bool(r2["last_should_e"]),
                    "bucket": "multiturn_2",
                    "raw_answer": r2["raw_answer"],
                }
            )

    combined = list(single_rows) + stitched
    rng.shuffle(combined)
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-distill Qwen3-1.7B answers and build 8R SFT dataset.")
    parser.add_argument("--model", type=str, default=model_id)
    parser.add_argument("--prompts-dir", type=Path, default=PathsConfig.prompts_dir)
    parser.add_argument("--out-dir", type=Path, default=PathsConfig.distilled_dir)
    parser.add_argument("--batch-size", type=int, default=DataConfig.distill_batch_size)
    parser.add_argument("--max-new-tokens", type=int, default=DataConfig.distill_max_new_tokens)
    parser.add_argument("--multiturn-ratio", type=float, default=DataConfig.multiturn_ratio)
    parser.add_argument("--seed", type=int, default=DataConfig.seed)
    parser.add_argument("--limit", type=int, default=0, help="Limit train prompts for quick smoke tests (0=all).")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    model_path = resolve_model_path(args.model)
    print(f"Loading model from: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_base_causal_lm(model_path, dtype=dtype, device=device)
    model.eval()
    torch.backends.cuda.matmul.allow_tf32 = True

    train_prompts = list(read_jsonl(args.prompts_dir / "prompts_train.jsonl"))
    val_prompts = list(read_jsonl(args.prompts_dir / "prompts_val.jsonl"))
    if args.limit > 0:
        train_prompts = train_prompts[: args.limit]
        val_prompts = val_prompts[: max(20, min(len(val_prompts), args.limit // 5))]

    train_single = distill_split(
        model,
        tokenizer,
        train_prompts,
        args.out_dir / "train_single.jsonl",
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        resume=args.resume,
    )
    val_rows = distill_split(
        model,
        tokenizer,
        val_prompts,
        args.out_dir / "val.jsonl",
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        resume=args.resume,
    )

    combined = build_multiturn_dataset(train_single, args.multiturn_ratio, args.seed)
    write_jsonl(args.out_dir / "train.jsonl", combined)
    print(
        f"Distillation complete: single={len(train_single)}, "
        f"train_with_multiturn={len(combined)}, val={len(val_rows)}"
    )


if __name__ == "__main__":
    main()
