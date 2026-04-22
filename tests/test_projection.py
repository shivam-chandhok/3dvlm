"""Tests for model/projection.py — ProjectionModule on GPU."""

import pytest
import torch

from model.projection import ProjectionModule


class TestProjectionModuleInit:
    def test_default_params(self):
        proj = ProjectionModule()
        assert proj.num_query_tokens == 64
        assert proj.query_tokens.shape == (1, 64, 2048)

    def test_custom_params(self):
        proj = ProjectionModule(vggt_dim=512, llm_dim=256, num_query_tokens=8, num_heads=8)
        assert proj.num_query_tokens == 8
        assert proj.query_tokens.shape == (1, 8, 512)


class TestProjectionModuleForward:
    @pytest.fixture(autouse=True)
    def setup(self, device):
        self.device = device
        self.proj = ProjectionModule(
            vggt_dim=2048, llm_dim=896, num_query_tokens=64
        ).to(device)

    def test_output_shape(self):
        x = torch.randn(2, 100, 2048, device=self.device)
        out = self.proj(x)
        assert out.shape == (2, 64, 896)

    def test_output_shape_variable_sequence_length(self):
        """Different input sequence lengths should produce the same output shape."""
        for seq_len in [50, 200, 1374]:
            out = self.proj(torch.randn(1, seq_len, 2048, device=self.device))
            assert out.shape == (1, 64, 896)

    def test_batch_independence(self):
        """Each sample in the batch should be processed independently."""
        self.proj.eval()
        x = torch.randn(3, 100, 2048, device=self.device)
        out_batch = self.proj(x)
        out_single = self.proj(x[1:2])
        assert torch.allclose(out_batch[1], out_single[0], atol=1e-5)
        self.proj.train()

    def test_gradient_flow(self):
        x = torch.randn(1, 50, 2048, device=self.device, requires_grad=True)
        out = self.proj(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        for p in self.proj.parameters():
            if p.requires_grad:
                assert p.grad is not None

    def test_bfloat16_on_gpu(self):
        proj_bf16 = ProjectionModule(vggt_dim=2048, llm_dim=896).to(
            device=self.device, dtype=torch.bfloat16
        )
        x = torch.randn(1, 50, 2048, device=self.device, dtype=torch.bfloat16)
        out = proj_bf16(x)
        assert out.dtype == torch.bfloat16
        assert out.device.type == "cuda"
