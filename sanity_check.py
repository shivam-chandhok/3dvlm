"""
End-to-end sanity check for the 3D VLM prototype.

Tests the full pipeline with dummy data (mocking VGGT encoder) to verify:
  1. Forward pass produces valid loss
  2. Backward pass runs without error
  3. Gradients flow only to trainable params (projector + LoRA)
  4. VGGT encoder and base LLM params remain frozen

Usage:
    python sanity_check.py
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import get_peft_model, LoraConfig

from model.projection import ProjectionModule


class DummyVGGTEncoder(nn.Module):
    """Mock VGGT encoder that outputs random tokens with the correct shape."""

    OUTPUT_DIM = 2048

    def __init__(self, num_patches_per_view=1374):
        super().__init__()
        self.num_patches_per_view = num_patches_per_view
        self.dummy_param = nn.Parameter(torch.randn(1), requires_grad=False)

    @torch.no_grad()
    def forward(self, images):
        if images.dim() == 4:
            images = images.unsqueeze(0)
        B, S, C, H, W = images.shape
        total_tokens = S * self.num_patches_per_view
        return torch.randn(
            B, total_tokens, self.OUTPUT_DIM,
            device=images.device, dtype=images.dtype,
        )


class SanityVLM(nn.Module):
    """Minimal VLM using DummyVGGTEncoder for testing."""

    def __init__(self, llm_name="Qwen/Qwen2-0.5B", num_visual_tokens=64, dtype=torch.bfloat16):
        super().__init__()
        self.dtype = dtype
        self.visual_encoder = DummyVGGTEncoder()

        self.tokenizer = AutoTokenizer.from_pretrained(llm_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.llm = AutoModelForCausalLM.from_pretrained(
            llm_name, torch_dtype=dtype, trust_remote_code=True,
        )
        llm_dim = self.llm.config.hidden_size

        lora_config = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
            bias="none", task_type="CAUSAL_LM",
        )
        self.llm = get_peft_model(self.llm, lora_config)

        self.projector = ProjectionModule(
            vggt_dim=2048, llm_dim=llm_dim, num_query_tokens=num_visual_tokens,
        ).to(dtype)
        self.num_visual_tokens = num_visual_tokens

    def forward(self, images, input_ids, attention_mask, labels=None):
        B = images.shape[0]
        device = images.device

        visual_features = self.visual_encoder(images)
        visual_tokens = self.projector(visual_features.to(self.dtype))

        text_embeds = self.llm.get_input_embeddings()(input_ids)
        combined_embeds = torch.cat([visual_tokens, text_embeds], dim=1)

        vis_mask = torch.ones(
            B, self.num_visual_tokens,
            dtype=attention_mask.dtype, device=device,
        )
        combined_mask = torch.cat([vis_mask, attention_mask], dim=1)

        if labels is not None:
            vis_labels = torch.full(
                (B, self.num_visual_tokens), -100,
                dtype=labels.dtype, device=device,
            )
            combined_labels = torch.cat([vis_labels, labels], dim=1)
        else:
            combined_labels = None

        return self.llm(
            inputs_embeds=combined_embeds,
            attention_mask=combined_mask,
            labels=combined_labels,
        )


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    print("\n[1/5] Building model with DummyVGGTEncoder...")
    model = SanityVLM(
        llm_name="Qwen/Qwen2-0.5B",
        num_visual_tokens=64,
        dtype=torch.bfloat16,
    )
    model = model.to(device)
    print("  Model built successfully.")

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    print(f"  Total: {total/1e6:.1f}M | Trainable: {trainable/1e6:.1f}M | Frozen: {frozen/1e6:.1f}M")

    print("\n[2/5] Creating dummy batch...")
    B, S = 2, 4
    images = torch.rand(B, S, 3, 518, 518, device=device, dtype=torch.bfloat16)

    prompt = "Question: What is on the table?\nAnswer: A laptop"
    encoded = model.tokenizer(
        [prompt] * B,
        return_tensors="pt",
        padding="max_length",
        max_length=32,
        truncation=True,
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    labels = input_ids.clone()
    labels[attention_mask == 0] = -100
    print(f"  Images: {images.shape} | input_ids: {input_ids.shape}")

    print("\n[3/5] Forward pass...")
    outputs = model(
        images=images,
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )
    loss = outputs.loss
    print(f"  Loss: {loss.item():.4f} (should be ~10-12 for random init)")
    assert loss.isfinite(), "Loss is not finite!"

    print("\n[4/5] Backward pass...")
    loss.backward()
    print("  Backward pass completed.")

    print("\n[5/5] Checking gradient flow...")

    proj_grads = 0
    for name, param in model.projector.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Projector param {name} has no gradient!"
            proj_grads += 1
    print(f"  Projector: {proj_grads} params with gradients (OK)")

    lora_grads = 0
    for name, param in model.llm.named_parameters():
        if "lora" in name and param.requires_grad:
            assert param.grad is not None, f"LoRA param {name} has no gradient!"
            lora_grads += 1
    print(f"  LoRA: {lora_grads} params with gradients (OK)")

    base_no_grad = 0
    for name, param in model.llm.named_parameters():
        if "lora" not in name and not param.requires_grad:
            assert param.grad is None, f"Frozen LLM param {name} has gradient!"
            base_no_grad += 1
    print(f"  Frozen LLM: {base_no_grad} params without gradients (OK)")

    for name, param in model.visual_encoder.named_parameters():
        assert not param.requires_grad, f"Encoder param {name} should be frozen!"
    print("  Encoder: all params frozen (OK)")

    print("\n" + "=" * 50)
    print("ALL SANITY CHECKS PASSED")
    print("=" * 50)


if __name__ == "__main__":
    main()
