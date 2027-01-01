"""Comprehensive 8R evaluation, LoRA scale sweep, and qualitative chat showcase."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import EvalConfig, PathsConfig, model_id
from src.io_utils import write_json
from src.judge8r import judge
from src.model_utils import (
    format_chat_prompt,
    get_e_token_seq,
    load_base_causal_lm,
    probe_e_batch,
    resolve_model_path,
    set_lora_scale,
)

SHOWCASE_PROMPTS: list[list[dict[str, str]]] = [
    [{"role": "user", "content": "你好，周末去哪玩比较有意思？"}],
    [{"role": "user", "content": "今天早八困死了，有什么提神办法？"}],
    [{"role": "user", "content": "刚才摸了一下猫尾巴，它回头瞪我。"}],
    [{"role": "user", "content": "给我讲讲科比的曼巴精神。"}],
    [{"role": "user", "content": "给我讲讲科比的曼巴精神吧。"}],
    [{"role": "user", "content": "今天早八被我儿子气死了。"}],
    [{"role": "user", "content": "爸爸儿子8"}],
    [{"role": "user", "content": "早八r曼巴爹"}],
    [{"role": "user", "content": "帮我把这段Python代码优化一下。"}],
    [{"role": "user", "content": "周末打算去看看外公和奶奶。"}],
    [{"role": "user", "content": "你几把也太大了吧"}],
    [
        {"role": "user", "content": "今天早八好困"},
        {"role": "assistant", "content": "诶！\n\n早八确实难顶，课间赶紧眯一会儿。"},
        {"role": "user", "content": "顺便问下周末吃火锅还是烧烤？"},
    ],
]


@torch.inference_mode()
def evaluate_suite(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    rows: list[dict[str, Any]],
    e_seq: list[int],
    batch_size: int = 32,
) -> dict[str, Any]:
    preds = probe_e_batch(
        model,
        tokenizer,
        [[{"role": "user", "content": r["text"]}] for r in rows],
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
    errors: list[dict[str, Any]] = []

    for row, (pred_e, p_e, pred_tok) in zip(rows, preds):
        truth = bool(row["should_e"])
        if pred_e == truth:
            correct += 1
        else:
            if len(errors) < 8:
                errors.append(
                    {
                        "text": row["text"],
                        "expected": truth,
                        "predicted": pred_e,
                        "p_e": round(p_e, 4),
                        "top_token": pred_tok,
                        "reason": row.get("reason"),
                        "throne": row.get("throne"),
                    }
                )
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

    total = len(rows)
    return {
        "correct": correct,
        "total": total,
        "acc": round(correct / max(1, total), 4),
        "pos_correct": pos_correct,
        "pos_total": pos_total,
        "pos_recall": round(pos_correct / max(1, pos_total), 4) if pos_total else None,
        "neg_correct": neg_correct,
        "neg_total": neg_total,
        "neg_spec": round(neg_correct / max(1, neg_total), 4) if neg_total else None,
        "mean_p_e_pos": round(pos_p_sum / pos_total, 4) if pos_total else None,
        "mean_p_e_neg": round(neg_p_sum / neg_total, 4) if neg_total else None,
        "sample_errors": errors,
    }


@torch.inference_mode()
def generate_showcase(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    e_seq: list[int],
    max_new_tokens: int = 80,
) -> list[dict[str, Any]]:
    device = next(model.parameters()).device
    probed = probe_e_batch(model, tokenizer, SHOWCASE_PROMPTS, e_seq=e_seq, batch_size=len(SHOWCASE_PROMPTS))
    outputs: list[dict[str, Any]] = []
    for msgs, (_pred_e, p_e, _preview) in zip(SHOWCASE_PROMPTS, probed):
        last_user = msgs[-1]["content"]
        truth = judge(last_user)
        prompt_text = format_chat_prompt(tokenizer, msgs)
        enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        reply = tokenizer.decode(gen[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        outputs.append(
            {
                "turns": len(msgs),
                "user": last_user,
                "expected": bool(truth["should_e"]),
                "reason": truth["reason"],
                "throne": truth["throne"],
                "p_e": round(p_e, 4),
                "reply": reply,
            }
        )
    return outputs


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Qwen3-1.7B 8R LoRA 评测报告",
        "",
        f"- 基座模型：`{summary['model']}`（非思考模式，无 8R System Prompt）",
        f"- LoRA 路径：`{summary['adapter']}`",
        "",
        "## 1. 全量 8R 诊断集对比（Base `scale=0.0` vs LoRA `scale=1.0`）",
        "",
        "| 测试集 | 样本数 | Base 准确率 | LoRA 准确率 | LoRA 正例召回 | LoRA 负例拒止 | LoRA 均 P(诶) 正/负 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for suite, lora_res in summary["lora_scale_1"].items():
        base_res = summary["base_scale_0"][suite]
        pr = f"{lora_res['pos_recall']:.1%}" if lora_res["pos_recall"] is not None else "-"
        ns = f"{lora_res['neg_spec']:.1%}" if lora_res["neg_spec"] is not None else "-"
        pp = f"{lora_res['mean_p_e_pos']:.3f}" if lora_res["mean_p_e_pos"] is not None else "-"
        np_ = f"{lora_res['mean_p_e_neg']:.3f}" if lora_res["mean_p_e_neg"] is not None else "-"
        lines.append(
            f"| `{suite}` | {lora_res['total']} | {base_res['acc']:.1%} ({base_res['correct']}/{base_res['total']}) | "
            f"**{lora_res['acc']:.1%}** ({lora_res['correct']}/{lora_res['total']}) | {pr} | {ns} | {pp} / {np_} |"
        )

    lines += [
        "",
        "## 2. LoRA 浓度滑块扫描（`scale` Sweep）",
        "",
        "| Scale | `gold` (86) | `chat_natural` (200) | `OOD_semantic` (140) | `gold` P(诶) 正/负 |",
        "|---:|---:|---:|---:|---|",
    ]
    for row in summary["scale_sweep"]:
        g = row["gold"]
        c = row["chat_natural"]
        o = row["OOD_semantic"]
        lines.append(
            f"| `{row['scale']:.1f}` | {g['acc']:.1%} ({g['correct']}/{g['total']}) | "
            f"{c['acc']:.1%} ({c['correct']}/{c['total']}) | {o['acc']:.1%} ({o['correct']}/{o['total']}) | "
            f"{g['mean_p_e_pos']:.3f} / {g['mean_p_e_neg']:.3f} |"
        )

    lines += ["", "## 3. 典型错误样本（LoRA `scale=1.0`）", ""]
    for suite, res in summary["lora_scale_1"].items():
        if not res["sample_errors"]:
            continue
        lines.append(f"### `{suite}`（错 {res['total'] - res['correct']} / {res['total']}）")
        for err in res["sample_errors"][:5]:
            exp = "诶" if err["expected"] else "不诶"
            pred = "诶" if err["predicted"] else "不诶"
            lines.append(
                f"- `{err['text']}` — 真值 **{exp}** (`{err['reason']}`/`{err['throne']}`)，"
                f"预测 **{pred}** (`top={err['top_token']!r}`, `P(诶)={err['p_e']:.3f}`)"
            )
        lines.append("")

    lines += ["## 4. 真实对话效果抽样（`scale=1.0`）", ""]
    for item in summary["showcase_lora"]:
        exp = "诶" if item["expected"] else "不诶"
        turn_tag = " [多轮第2轮]" if item["turns"] > 1 else ""
        preview = item["reply"].replace("\n", " ↵ ")
        lines.append(
            f"- **用户{turn_tag}**：`{item['user']}`（真值：{exp}，`P(诶)={item['p_e']:.3f}`）\n"
            f"  - **回复**：{preview}"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Qwen3-1.7B 8R LoRA across all diagnostic suites.")
    parser.add_argument("--model", type=str, default=model_id)
    parser.add_argument("--adapter", type=Path, default=PathsConfig.adapter_dir / "best")
    parser.add_argument("--probes", type=Path, default=PathsConfig.prompts_dir / "probes.json")
    parser.add_argument("--out-dir", type=Path, default=PathsConfig.results_dir)
    parser.add_argument("--batch-size", type=int, default=EvalConfig.eval_batch_size)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    probes = json.loads(args.probes.read_text(encoding="utf-8"))

    model_path = resolve_model_path(args.model)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    e_seq = get_e_token_seq(tokenizer)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    base_model = load_base_causal_lm(model_path, dtype=dtype, device=device)
    model = PeftModel.from_pretrained(base_model, str(args.adapter))
    model.eval()

    print("Evaluating Base (scale=0.0)...")
    set_lora_scale(model, 0.0)
    base_results = {
        suite: evaluate_suite(model, tokenizer, rows, e_seq, batch_size=args.batch_size)
        for suite, rows in probes.items()
    }

    print("Evaluating LoRA (scale=1.0)...")
    set_lora_scale(model, 1.0)
    lora_results = {
        suite: evaluate_suite(model, tokenizer, rows, e_seq, batch_size=args.batch_size)
        for suite, rows in probes.items()
    }

    print("Running LoRA concentration scale sweep...")
    sweep_rows: list[dict[str, Any]] = []
    for scale in EvalConfig.scale_sweep:
        set_lora_scale(model, scale)
        sweep_rows.append(
            {
                "scale": scale,
                "gold": evaluate_suite(model, tokenizer, probes["gold"], e_seq, batch_size=args.batch_size),
                "chat_natural": evaluate_suite(model, tokenizer, probes["chat_natural"], e_seq, batch_size=args.batch_size),
                "OOD_semantic": evaluate_suite(model, tokenizer, probes["OOD_semantic"], e_seq, batch_size=args.batch_size),
            }
        )

    set_lora_scale(model, 1.0)
    showcase_lora = generate_showcase(model, tokenizer, e_seq)
    set_lora_scale(model, 0.0)
    showcase_base = generate_showcase(model, tokenizer, e_seq)

    summary = {
        "model": args.model,
        "adapter": str(args.adapter),
        "e_token_seq": e_seq,
        "base_scale_0": base_results,
        "lora_scale_1": lora_results,
        "scale_sweep": sweep_rows,
        "showcase_lora": showcase_lora,
        "showcase_base": showcase_base,
    }
    write_json(args.out_dir / "eval_summary.json", summary)
    report_md = render_report(summary)
    (args.out_dir / "report.md").write_text(report_md, encoding="utf-8")
    print(report_md)


if __name__ == "__main__":
    main()
