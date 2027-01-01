"""Interactive Rich chat terminal with live 8R impulse meter and LoRA concentration slider."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import PathsConfig, model_id
from src.judge8r import judge
from src.model_utils import (
    format_chat_prompt,
    get_e_token_seq,
    load_base_causal_lm,
    probe_e_batch,
    resolve_model_path,
    set_lora_scale,
)

TEST_SHOWCASE = [
    "今天早八困死了",
    "摸了一下猫尾巴",
    "讲讲曼巴精神",
    "讲讲曼巴精神吧",
    "爸爸儿子8",
    "早八写Python好困",
    "周末去看看外公和奶奶",
    "早八r曼巴爹",
]

SWEEP_SCALES = (0.0, 0.4, 0.7, 1.0, 1.3, 1.6)


def make_meter(p_e: float, width: int = 16) -> str:
    filled = int(round(max(0.0, min(1.0, p_e)) * width))
    return f"[{'█' * filled}{'░' * (width - filled)}] {p_e * 100:5.1f}%"


@torch.inference_mode()
def infer_once(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    messages: list[dict[str, str]],
    e_seq: list[int],
    max_new_tokens: int = 128,
    temperature: float = 0.7,
) -> tuple[float, str]:
    device = next(model.parameters()).device
    _pred_e, p_e, _preview = probe_e_batch(model, tokenizer, [messages], e_seq=e_seq, batch_size=1)[0]
    prompt_text = format_chat_prompt(tokenizer, messages)
    enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(device)

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    if temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
    else:
        gen_kwargs.update(do_sample=False)

    gen = model.generate(**enc, **gen_kwargs)
    reply = tokenizer.decode(gen[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
    return p_e, reply


def render_reply(console: Console, user_msg: str, p_e: float, reply: str, scale: float) -> None:
    verdict = judge(user_msg)
    exp = "诶" if verdict["should_e"] else "不诶"
    got_e = reply.startswith("诶")
    ok = got_e == bool(verdict["should_e"])
    status = "[bold green]命中[/bold green]" if ok else "[bold red]翻车[/bold red]"
    throne_info = f"裁决位={verdict['throne']!r} ({verdict['reason']})" if verdict["throne"] else verdict["reason"]

    header = (
        f"scale={scale:.2f} | 真值: [bold]{exp}[/bold] ({throne_info}) | "
        f"8R冲动值 {make_meter(p_e)} | {status}"
    )
    body = Text()
    if reply.startswith("诶！"):
        body.append("诶！", style="bold magenta")
        body.append(reply[2:])
    elif reply.startswith("诶"):
        body.append("诶", style="bold magenta")
        body.append(reply[1:])
    else:
        body.append(reply)
    console.print(Panel(body, title=header, border_style="cyan" if ok else "red"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Qwen3-1.7B 8R LoRA chat terminal.")
    parser.add_argument("--model", type=str, default=model_id)
    parser.add_argument("--adapter", type=str, default=str(PathsConfig.adapter_dir / "best"))
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--mode", choices=("single", "multi"), default="multi")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    console = Console()
    console.print(f"[dim]Loading {args.model}...[/dim]")
    model_path = resolve_model_path(args.model)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    e_seq = get_e_token_seq(tokenizer)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    base_model = load_base_causal_lm(model_path, dtype=dtype, device=device)

    has_adapter = args.adapter.lower() != "none" and Path(args.adapter).exists()
    if has_adapter:
        model = PeftModel.from_pretrained(base_model, args.adapter)
        set_lora_scale(model, args.scale)
    else:
        model = base_model
        console.print("[yellow]No LoRA adapter loaded; running base model only.[/yellow]")
    model.eval()

    cur_scale = args.scale if has_adapter else 0.0
    mode = args.mode
    history: list[dict[str, str]] = []

    help_text = (
        "[bold]命令列表[/bold]\n"
        "  /scale <数字>    实时调节 LoRA 8R 浓度 (0.0=原版, 1.0=标准, 1.6=入魔)\n"
        "  /sweep <一句话>  用同一句话横扫 scale 0.0 ~ 1.6 并对比输出\n"
        "  /mode single|multi  切换单轮 / 多轮对话模式\n"
        "  /test            一键跑 8 条经典 8R 聊天用例\n"
        "  /reset           清空对话历史\n"
        "  /quit            退出"
    )
    console.print(Panel(help_text, title=f"Qwen3-1.7B 8R 聊天室 (scale={cur_scale:.2f}, mode={mode})", border_style="green"))

    while True:
        try:
            raw = console.input("\n[bold yellow]你 > [/bold yellow]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n再见！")
            break
        if not raw:
            continue

        if raw in ("/quit", "/exit", "q"):
            console.print("再见！")
            break
        if raw == "/help":
            console.print(Panel(help_text, border_style="green"))
            continue
        if raw == "/reset":
            history.clear()
            console.print("[dim]已清空对话历史。[/dim]")
            continue
        if raw.startswith("/mode"):
            parts = raw.split()
            if len(parts) == 2 and parts[1] in ("single", "multi"):
                mode = parts[1]
                history.clear()
                console.print(f"[green]已切换为 {mode} 模式（并清空历史）。[/green]")
            else:
                console.print("[red]用法: /mode single 或 /mode multi[/red]")
            continue
        if raw.startswith("/scale"):
            parts = raw.split()
            if not has_adapter:
                console.print("[yellow]当前未加载 LoRA 适配器。[/yellow]")
                continue
            try:
                cur_scale = float(parts[1])
                n = set_lora_scale(model, cur_scale)
                console.print(f"[green]LoRA 浓度已调至 scale={cur_scale:.2f}（已更新 {n} 层）[/green]")
            except (IndexError, ValueError):
                console.print("[red]用法: /scale 1.0[/red]")
            continue
        if raw.startswith("/sweep"):
            text = raw[len("/sweep") :].strip()
            if not text:
                console.print("[red]用法: /sweep 今天早八困死了[/red]")
                continue
            if not has_adapter:
                console.print("[yellow]当前未加载 LoRA 适配器，无法做浓度扫描。[/yellow]")
                continue
            verdict = judge(text)
            table = Table(title=f"浓度扫描：{text}（真值：{'诶' if verdict['should_e'] else '不诶'} / {verdict['reason']}）")
            table.add_column("Scale", justify="right")
            table.add_column("8R冲动值 P(诶)")
            table.add_column("回复预览")
            for s in SWEEP_SCALES:
                set_lora_scale(model, s)
                p_e, rep = infer_once(
                    model, tokenizer, [{"role": "user", "content": text}], e_seq,
                    max_new_tokens=48, temperature=0.0,
                )
                table.add_row(f"{s:.1f}", make_meter(p_e, width=12), rep.replace("\n", " ↵ ")[:70])
            set_lora_scale(model, cur_scale)
            console.print(table)
            continue
        if raw == "/test":
            for sample in TEST_SHOWCASE:
                p_e, rep = infer_once(
                    model, tokenizer, [{"role": "user", "content": sample}], e_seq,
                    max_new_tokens=64, temperature=0.0,
                )
                console.print(f"[bold yellow]测试 > [/bold yellow]{sample}")
                render_reply(console, sample, p_e, rep, cur_scale)
            continue

        msgs = (history + [{"role": "user", "content": raw}]) if mode == "multi" else [{"role": "user", "content": raw}]
        p_e, reply = infer_once(
            model, tokenizer, msgs, e_seq,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        render_reply(console, raw, p_e, reply, cur_scale)
        if mode == "multi":
            history.append({"role": "user", "content": raw})
            history.append({"role": "assistant", "content": reply})
            if len(history) > 12:
                history = history[-12:]


if __name__ == "__main__":
    main()
