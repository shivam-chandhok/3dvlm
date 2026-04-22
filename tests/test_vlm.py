"""Tests for model/vlm.py — real ThreeDVLM (VGGT-1B + Qwen2-0.5B) on GPU."""

import pytest
import torch


class TestThreeDVLMInit:
    def test_has_required_submodules(self, three_d_vlm):
        assert hasattr(three_d_vlm, "visual_encoder")
        assert hasattr(three_d_vlm, "projector")
        assert hasattr(three_d_vlm, "llm")
        assert hasattr(three_d_vlm, "tokenizer")

    def test_trainable_params_returns_list(self, three_d_vlm):
        params = three_d_vlm.get_trainable_params()
        assert isinstance(params, list)
        assert len(params) > 0
        for p in params:
            assert p.requires_grad

    def test_encoder_is_frozen(self, three_d_vlm):
        for name, p in three_d_vlm.visual_encoder.named_parameters():
            assert not p.requires_grad, f"Encoder param {name} should be frozen"

    def test_projector_is_trainable(self, three_d_vlm):
        trainable_count = sum(
            1 for p in three_d_vlm.projector.parameters() if p.requires_grad
        )
        assert trainable_count > 0

    def test_lora_params_exist_and_are_trainable(self, three_d_vlm):
        lora_params = [
            (n, p) for n, p in three_d_vlm.llm.named_parameters()
            if "lora" in n and p.requires_grad
        ]
        assert len(lora_params) > 0

    def test_model_on_gpu(self, three_d_vlm):
        param = next(three_d_vlm.parameters())
        assert param.device.type == "cuda"


class TestThreeDVLMForward:
    def test_forward_with_labels_returns_finite_loss(self, three_d_vlm, device):
        B, S, seq_len = 1, 2, 16
        images = torch.rand(B, S, 3, 518, 518, device=device, dtype=torch.bfloat16)

        prompt = "Question: What is this?\nAnswer: A chair"
        enc = three_d_vlm.tokenizer(
            [prompt] * B, return_tensors="pt", padding="max_length",
            max_length=seq_len, truncation=True,
        )
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)
        labels = input_ids.clone()
        labels[attn_mask == 0] = -100

        out = three_d_vlm(images, input_ids, attn_mask, labels=labels)
        assert out.loss is not None
        assert out.loss.isfinite()

    def test_forward_without_labels_no_loss(self, three_d_vlm, device):
        B, S, seq_len = 1, 2, 10
        images = torch.rand(B, S, 3, 518, 518, device=device, dtype=torch.bfloat16)
        input_ids = torch.randint(0, 1000, (B, seq_len), device=device)
        attn_mask = torch.ones(B, seq_len, dtype=torch.long, device=device)

        out = three_d_vlm(images, input_ids, attn_mask, labels=None)
        assert out.loss is None
        assert out.logits is not None

    def test_logits_shape(self, three_d_vlm, device):
        B, S, seq_len = 1, 2, 12
        images = torch.rand(B, S, 3, 518, 518, device=device, dtype=torch.bfloat16)
        input_ids = torch.randint(0, 1000, (B, seq_len), device=device)
        attn_mask = torch.ones(B, seq_len, dtype=torch.long, device=device)

        out = three_d_vlm(images, input_ids, attn_mask)
        combined_len = three_d_vlm.num_visual_tokens + seq_len
        assert out.logits.shape[0] == B
        assert out.logits.shape[1] == combined_len

    def test_backward_pass_gradients(self, three_d_vlm, device):
        B, S, seq_len = 1, 2, 16
        images = torch.rand(B, S, 3, 518, 518, device=device, dtype=torch.bfloat16)

        prompt = "Question: What is this?\nAnswer: A table"
        enc = three_d_vlm.tokenizer(
            [prompt], return_tensors="pt", padding="max_length",
            max_length=seq_len, truncation=True,
        )
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)
        labels = input_ids.clone()
        labels[attn_mask == 0] = -100

        three_d_vlm.zero_grad()
        out = three_d_vlm(images, input_ids, attn_mask, labels=labels)
        out.loss.backward()

        proj_has_grad = any(
            p.grad is not None for p in three_d_vlm.projector.parameters()
            if p.requires_grad
        )
        assert proj_has_grad, "Projector should receive gradients"

        lora_has_grad = any(
            p.grad is not None
            for n, p in three_d_vlm.llm.named_parameters()
            if "lora" in n and p.requires_grad
        )
        assert lora_has_grad, "LoRA params should receive gradients"

        for name, p in three_d_vlm.visual_encoder.named_parameters():
            assert p.grad is None, f"Frozen encoder param {name} should have no gradient"


class TestThreeDVLMGenerate:
    def test_generate_returns_token_ids(self, three_d_vlm, device):
        B, S = 1, 2
        images = torch.rand(B, S, 3, 518, 518, device=device, dtype=torch.bfloat16)

        prompt = "Question: What color is the chair?\nAnswer:"
        enc = three_d_vlm.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)

        gen_ids = three_d_vlm.generate(
            images, input_ids, attn_mask, max_new_tokens=10, do_sample=False,
        )
        assert gen_ids.dim() == 2
        assert gen_ids.shape[0] == B
        assert gen_ids.shape[1] >= 1

    def test_generate_produces_decodable_text(self, three_d_vlm, device):
        B, S = 1, 2
        images = torch.rand(B, S, 3, 518, 518, device=device, dtype=torch.bfloat16)

        prompt = "Question: Describe the scene.\nAnswer:"
        enc = three_d_vlm.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)

        gen_ids = three_d_vlm.generate(
            images, input_ids, attn_mask, max_new_tokens=10, do_sample=False,
        )
        text = three_d_vlm.tokenizer.decode(gen_ids[0], skip_special_tokens=True)
        assert isinstance(text, str)
