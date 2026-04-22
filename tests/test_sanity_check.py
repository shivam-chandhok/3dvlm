"""Tests for sanity_check.py — DummyVGGTEncoder and SanityVLM with real Qwen2-0.5B."""

import pytest
import torch

from sanity_check import DummyVGGTEncoder


class TestDummyVGGTEncoder:
    def test_output_shape_5d(self, device):
        enc = DummyVGGTEncoder(num_patches_per_view=100).to(device)
        images = torch.rand(2, 4, 3, 64, 64, device=device)
        out = enc(images)
        assert out.shape == (2, 4 * 100, 2048)

    def test_output_shape_4d_auto_batch(self, device):
        enc = DummyVGGTEncoder(num_patches_per_view=50).to(device)
        images = torch.rand(3, 3, 64, 64, device=device)
        out = enc(images)
        assert out.shape == (1, 3 * 50, 2048)

    def test_output_dtype_matches_input(self, device):
        enc = DummyVGGTEncoder().to(device)
        images = torch.rand(1, 2, 3, 32, 32, device=device, dtype=torch.bfloat16)
        out = enc(images)
        assert out.dtype == torch.bfloat16

    def test_params_are_frozen(self):
        enc = DummyVGGTEncoder()
        for p in enc.parameters():
            assert not p.requires_grad

    def test_output_dim_constant(self):
        assert DummyVGGTEncoder.OUTPUT_DIM == 2048

    def test_output_on_gpu(self, device):
        enc = DummyVGGTEncoder(num_patches_per_view=10).to(device)
        images = torch.rand(1, 2, 3, 32, 32, device=device)
        out = enc(images)
        assert out.device.type == "cuda"


class TestSanityVLM:
    """Test the real SanityVLM (DummyVGGTEncoder + Qwen2-0.5B + LoRA) on GPU."""

    def test_forward_produces_finite_loss(self, sanity_vlm, device):
        B, S = 2, 4
        images = torch.rand(B, S, 3, 518, 518, device=device, dtype=torch.bfloat16)

        prompt = "Question: What is on the table?\nAnswer: A laptop"
        encoded = sanity_vlm.tokenizer(
            [prompt] * B, return_tensors="pt",
            padding="max_length", max_length=32, truncation=True,
        )
        input_ids = encoded["input_ids"].to(device)
        attn_mask = encoded["attention_mask"].to(device)
        labels = input_ids.clone()
        labels[attn_mask == 0] = -100

        out = sanity_vlm(images, input_ids, attn_mask, labels=labels)
        assert out.loss.isfinite()

    def test_backward_pass_succeeds(self, sanity_vlm, device):
        B, S = 1, 2
        images = torch.rand(B, S, 3, 64, 64, device=device, dtype=torch.bfloat16)
        input_ids = torch.randint(0, 1000, (B, 8), device=device)
        mask = torch.ones(B, 8, dtype=torch.long, device=device)
        labels = input_ids.clone()

        sanity_vlm.zero_grad()
        out = sanity_vlm(images, input_ids, mask, labels=labels)
        out.loss.backward()

    def test_only_projector_and_lora_get_gradients(self, sanity_vlm, device):
        B, S = 1, 2
        images = torch.rand(B, S, 3, 64, 64, device=device, dtype=torch.bfloat16)
        input_ids = torch.randint(0, 1000, (B, 8), device=device)
        mask = torch.ones(B, 8, dtype=torch.long, device=device)
        labels = input_ids.clone()

        sanity_vlm.zero_grad()
        out = sanity_vlm(images, input_ids, mask, labels=labels)
        out.loss.backward()

        proj_with_grad = sum(
            1 for p in sanity_vlm.projector.parameters()
            if p.requires_grad and p.grad is not None
        )
        assert proj_with_grad > 0, "Projector should receive gradients"

        lora_with_grad = sum(
            1 for n, p in sanity_vlm.llm.named_parameters()
            if "lora" in n and p.requires_grad and p.grad is not None
        )
        assert lora_with_grad > 0, "LoRA params should receive gradients"

        for name, p in sanity_vlm.visual_encoder.named_parameters():
            assert not p.requires_grad, f"Encoder param {name} should be frozen"

    def test_base_llm_weights_stay_frozen(self, sanity_vlm, device):
        B, S = 1, 2
        images = torch.rand(B, S, 3, 64, 64, device=device, dtype=torch.bfloat16)
        input_ids = torch.randint(0, 1000, (B, 8), device=device)
        mask = torch.ones(B, 8, dtype=torch.long, device=device)
        labels = input_ids.clone()

        sanity_vlm.zero_grad()
        out = sanity_vlm(images, input_ids, mask, labels=labels)
        out.loss.backward()

        frozen_count = 0
        for name, p in sanity_vlm.llm.named_parameters():
            if "lora" not in name and not p.requires_grad:
                assert p.grad is None, f"Frozen LLM param {name} got gradient"
                frozen_count += 1
        assert frozen_count > 0, "Should have frozen base LLM params"
