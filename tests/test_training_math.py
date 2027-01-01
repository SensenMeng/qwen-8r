"""Verify weighted first-token cross-entropy loss, masking, and LoRA scaling idempotency."""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from src.model_utils import compute_p_e, set_lora_scale, weighted_first_token_ce_loss


class _TinyLM(nn.Module):
    def __init__(self, dim: int = 16, vocab: int = 32) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.q_proj(x))


class TestTrainingMath(unittest.TestCase):
    def test_weighted_loss_exact_and_grad(self) -> None:
        torch.manual_seed(0)
        # B=1, T=5, V=6; prompt tokens at idx 0,1 (masked -100), assistant at idx 2,3,4
        logits = torch.randn(1, 5, 6, requires_grad=True)
        labels = torch.tensor([[-100, -100, 3, 1, 4]], dtype=torch.long)
        weights = torch.tensor([[0.0, 0.0, 8.0, 8.0, 1.0]], dtype=torch.float32)

        loss, first_loss, body_loss = weighted_first_token_ce_loss(logits, labels, weights)

        # Manual computation on shifted positions:
        # shift idx 1 predicts labels[2]=3 (w=8), shift idx 2 predicts labels[3]=1 (w=8), shift idx 3 predicts labels[4]=4 (w=1)
        ce2 = F.cross_entropy(logits[0, 1], torch.tensor(3))
        ce3 = F.cross_entropy(logits[0, 2], torch.tensor(1))
        ce4 = F.cross_entropy(logits[0, 3], torch.tensor(4))
        expected = (8.0 * ce2 + 8.0 * ce3 + 1.0 * ce4) / 17.0
        expected_first = 0.5 * (ce2 + ce3)
        expected_body = ce4

        self.assertAlmostEqual(float(loss.item()), float(expected.item()), places=5)
        self.assertAlmostEqual(float(first_loss.item()), float(expected_first.item()), places=5)
        self.assertAlmostEqual(float(body_loss.item()), float(expected_body.item()), places=5)

        loss.backward()
        # Masked prompt logits[0, 0] and final unused logits[0, 4] must have zero gradient
        self.assertEqual(float(logits.grad[0, 0].abs().sum().item()), 0.0)
        self.assertEqual(float(logits.grad[0, 4].abs().sum().item()), 0.0)
        self.assertGreater(float(logits.grad[0, 1].abs().sum().item()), 0.0)

    def test_compute_p_e(self) -> None:
        logits = torch.tensor([0.0, 2.0, 2.0, -10.0])
        p = compute_p_e(logits, [1, 2])
        probs = F.softmax(logits, dim=-1)
        self.assertAlmostEqual(p, float((probs[1] + probs[2]).item()), places=6)

    def test_lora_scale_idempotency(self) -> None:
        torch.manual_seed(7)
        base = _TinyLM()
        cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], bias="none")
        peft_model = get_peft_model(base, cfg)
        # Initialize lora_B non-zero so LoRA delta is visible
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                nn.init.ones_(param)
        peft_model.eval()

        x = torch.randn(2, 16)
        with torch.no_grad():
            y_base_1 = peft_model(x).clone()
            n_scaled = set_lora_scale(peft_model, 0.0)
            self.assertGreater(n_scaled, 0)
            y_zero = peft_model(x).clone()

            set_lora_scale(peft_model, 1.5)
            y_15 = peft_model(x).clone()

            set_lora_scale(peft_model, 1.0)
            y_back_1 = peft_model(x).clone()

        # Restoring scale=1.0 matches initial scale=1.0 exactly
        self.assertTrue(torch.allclose(y_base_1, y_back_1, atol=1e-5))
        # Linearity: y(1.5) - y(0.0) == 1.5 * (y(1.0) - y(0.0))
        self.assertTrue(torch.allclose(y_15 - y_zero, 1.5 * (y_base_1 - y_zero), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
