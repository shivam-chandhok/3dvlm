"""Tests for model/vggt_encoder.py — real VGGT-1B on GPU."""

import pytest
import torch

from model.vggt_encoder import VGGTEncoder


class TestVGGTEncoderInit:
    def test_all_params_frozen(self, vggt_encoder):
        for name, p in vggt_encoder.named_parameters():
            assert not p.requires_grad, f"Param {name} should be frozen"

    def test_class_constants(self):
        assert VGGTEncoder.EMBED_DIM == 1024
        assert VGGTEncoder.OUTPUT_DIM == 2048

    def test_model_on_gpu(self, vggt_encoder):
        param = next(vggt_encoder.parameters())
        assert param.device.type == "cuda"


class TestVGGTEncoderForward:
    def test_output_shape_5d_input(self, vggt_encoder, device):
        """[B, S, 3, 518, 518] → [B, S*P, 2048]."""
        B, S = 1, 2
        images = torch.rand(B, S, 3, 518, 518, device=device, dtype=torch.bfloat16)
        out = vggt_encoder(images)
        assert out.dim() == 3
        assert out.shape[0] == B
        assert out.shape[2] == 2048
        assert out.shape[1] > 0

    def test_output_shape_4d_input_unsqueezed(self, vggt_encoder, device):
        """A single set of views [S,3,H,W] should be auto-batched to B=1."""
        S = 2
        images = torch.rand(S, 3, 518, 518, device=device, dtype=torch.bfloat16)
        out = vggt_encoder(images)
        assert out.shape[0] == 1
        assert out.shape[2] == 2048

    def test_no_grad_on_output(self, vggt_encoder, device):
        images = torch.rand(1, 2, 3, 518, 518, device=device, dtype=torch.bfloat16)
        out = vggt_encoder(images)
        assert not out.requires_grad

    def test_output_on_same_device(self, vggt_encoder, device):
        images = torch.rand(1, 2, 3, 518, 518, device=device, dtype=torch.bfloat16)
        out = vggt_encoder(images)
        assert out.device.type == "cuda"

    def test_num_tokens_per_view_consistent(self, vggt_encoder, device):
        """Doubling views should double the token count."""
        img2 = torch.rand(1, 2, 3, 518, 518, device=device, dtype=torch.bfloat16)
        img4 = torch.rand(1, 4, 3, 518, 518, device=device, dtype=torch.bfloat16)
        out2 = vggt_encoder(img2)
        out4 = vggt_encoder(img4)
        tokens_per_view = out2.shape[1] / 2
        assert out4.shape[1] == pytest.approx(tokens_per_view * 4, abs=1)
