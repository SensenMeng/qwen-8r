"""Model loading, Qwen3 chat formatting, P('诶') probing, loss, and LoRA scaling."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


def resolve_model_path(model_id_or_path: str) -> str:
    """Return local path if it exists, HF repo ID when USE_HF_HUB=1, else ModelScope."""
    candidate = Path(model_id_or_path)
    if candidate.exists():
        return str(candidate.resolve())
    if os.environ.get("USE_HF_HUB", "").strip().lower() in ("1", "true", "yes"):
        return model_id_or_path
    try:
        from modelscope import snapshot_download
    except ImportError:
        return model_id_or_path
    return snapshot_download(model_id_or_path)


def load_base_causal_lm(model_path: str, dtype: torch.dtype, device: torch.device | str) -> Any:
    """Load AutoModelForCausalLM cleanly on Windows without triton/hub kernel downloads."""
    from transformers import AutoModelForCausalLM

    kwargs: dict[str, Any] = {"dtype": dtype, "trust_remote_code": True}
    try:
        model = AutoModelForCausalLM.from_pretrained(model_path, use_kernels=False, **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    if hasattr(model, "use_kernels"):
        model.use_kernels = False
    return model.to(device)


def format_chat_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    """Format messages for Qwen3 non-thinking assistant generation."""
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def get_e_token_seq(tokenizer: Any) -> list[int]:
    """Return exact token ID sequence for '诶' (e.g., [6606, 114] in Qwen3 byte-BPE)."""
    seq = tokenizer.encode("诶", add_special_tokens=False)
    if not seq:
        raise ValueError("Tokenizer produced empty sequence for '诶'")
    return [int(t) for t in seq]


def get_e_token_ids(tokenizer: Any) -> list[int]:
    """Return token IDs for the first token of '诶' (kept for compatibility)."""
    return [get_e_token_seq(tokenizer)[0]]


def compute_p_e(logits_1d: torch.Tensor, e_token_ids: list[int]) -> float:
    """Compute summed softmax probability over given token IDs."""
    probs = F.softmax(logits_1d.float(), dim=-1)
    idx = torch.tensor(e_token_ids, device=probs.device, dtype=torch.long)
    return float(probs.index_select(-1, idx).sum().item())


@torch.inference_mode()
def probe_e_batch(
    model: torch.nn.Module,
    tokenizer: Any,
    message_lists: list[list[dict[str, str]]],
    e_seq: list[int],
    batch_size: int = 32,
) -> list[tuple[bool, float, str]]:
    """Compute exact (greedy_starts_with_e, exact_p_e, greedy_preview) for message lists.

    Handles both single-token and multi-token byte-BPE encodings of '诶' (such as
    Qwen3's [6606, 114]) with exact chain-rule probability P(t0) * P(t1 | t0) * ...
    """
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    results: list[tuple[bool, float, str]] = []

    for start in range(0, len(message_lists), batch_size):
        chunk = message_lists[start : start + batch_size]
        encoded = [
            tokenizer.encode(format_chat_prompt(tokenizer, msgs), add_special_tokens=False)
            for msgs in chunk
        ]
        n_batch = len(chunk)
        p_e = [1.0] * n_batch
        greedy_match = [True] * n_batch
        greedy_tids: list[list[int]] = [[] for _ in range(n_batch)]

        for step, target_tid in enumerate(e_seq):
            prefix = e_seq[:step]
            seqs = [ids + prefix for ids in encoded]
            max_len = max(len(s) for s in seqs)
            input_ids = torch.full((n_batch, max_len), pad_id, dtype=torch.long, device=device)
            attention_mask = torch.zeros((n_batch, max_len), dtype=torch.long, device=device)
            last_pos = []
            for i, s in enumerate(seqs):
                ln = len(s)
                input_ids[i, :ln] = torch.tensor(s, dtype=torch.long, device=device)
                attention_mask[i, :ln] = 1
                last_pos.append(ln - 1)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits

            for i in range(n_batch):
                row_logits = logits[i, last_pos[i], :].float()
                probs = F.softmax(row_logits, dim=-1)
                p_e[i] *= float(probs[target_tid].item())
                pred_tid = int(row_logits.argmax(dim=-1).item())
                if greedy_match[i]:
                    greedy_tids[i].append(pred_tid)
                    if pred_tid != target_tid:
                        greedy_match[i] = False

        for i in range(n_batch):
            preview = tokenizer.decode(greedy_tids[i], skip_special_tokens=False)
            results.append((greedy_match[i], p_e[i], preview))

    return results


def set_lora_scale(model: torch.nn.Module, scale: float) -> int:
    """Dynamically scale all PEFT LoRA modules relative to their original scaling.

    Idempotent across repeated calls (e.g., 1.0 -> 0.0 -> 1.5 -> 1.0).
    """
    scaled = 0
    scale_f = float(scale)
    for module in model.modules():
        scaling = getattr(module, "scaling", None)
        if not isinstance(scaling, dict) or not scaling:
            continue
        if not hasattr(module, "lora_A") and not hasattr(module, "lora_embedding_A"):
            continue
        orig = getattr(module, "_orig_8r_scaling", None)
        if orig is None:
            orig = {k: float(v) for k, v in scaling.items()}
            setattr(module, "_orig_8r_scaling", orig)
        active = getattr(module, "active_adapters", None)
        if active is None:
            single = getattr(module, "active_adapter", None)
            active = [single] if isinstance(single, str) else list(orig.keys())
        elif isinstance(active, str):
            active = [active]
        for adapter in active:
            if adapter in orig:
                scaling[adapter] = orig[adapter] * scale_f
        scaled += 1
    return scaled


def weighted_first_token_ce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Causal LM cross-entropy with per-token weights emphasizing initial assistant tokens.

    Returns (weighted_loss, first_token_loss, body_loss).
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    shift_weights = weights[:, 1:].contiguous().to(dtype=torch.float32)

    valid_mask = shift_labels.ne(-100)
    safe_labels = shift_labels.masked_fill(~valid_mask, 0)
    per_tok = F.cross_entropy(
        shift_logits.float().view(-1, shift_logits.size(-1)),
        safe_labels.view(-1),
        reduction="none",
    ).view_as(shift_labels)

    eff_weights = shift_weights * valid_mask.to(dtype=torch.float32)
    denom = eff_weights.sum().clamp_min(1e-8)
    weighted_loss = (per_tok * eff_weights).sum() / denom

    first_mask = valid_mask & shift_weights.gt(1.0)
    body_mask = valid_mask & shift_weights.gt(0.0) & shift_weights.le(1.0)

    zero = torch.zeros((), device=logits.device, dtype=torch.float32)
    first_loss = per_tok[first_mask].mean() if first_mask.any() else zero
    body_loss = per_tok[body_mask].mean() if body_mask.any() else zero
    return weighted_loss, first_loss, body_loss
