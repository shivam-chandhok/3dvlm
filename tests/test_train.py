"""Tests for train.py — config loading, seed setting, and training helpers."""

import random
import pytest
import torch
import yaml

from train import set_seed, load_config


class TestSetSeed:
    def test_reproducible_random(self):
        set_seed(123)
        a = random.random()
        set_seed(123)
        b = random.random()
        assert a == b

    def test_reproducible_torch(self):
        set_seed(99)
        a = torch.randn(5)
        set_seed(99)
        b = torch.randn(5)
        assert torch.equal(a, b)

    def test_reproducible_cuda(self, device):
        set_seed(42)
        a = torch.randn(5, device=device)
        set_seed(42)
        b = torch.randn(5, device=device)
        assert torch.equal(a, b)


class TestLoadConfig:
    def test_loads_yaml_file(self, tmp_path):
        cfg = {"model": {"llm_name": "test"}, "training": {"epochs": 5}}
        p = tmp_path / "cfg.yaml"
        p.write_text(yaml.dump(cfg))

        loaded = load_config(str(p))
        assert loaded["model"]["llm_name"] == "test"
        assert loaded["training"]["epochs"] == 5

    def test_real_config_has_required_keys(self):
        loaded = load_config("configs/train_config.yaml")
        for key in ("model", "lora", "data", "training", "checkpoint"):
            assert key in loaded, f"Missing top-level key: {key}"

    def test_real_config_model_section(self):
        loaded = load_config("configs/train_config.yaml")
        m = loaded["model"]
        assert "llm_name" in m
        assert "vggt_model_id" in m
        assert "num_visual_tokens" in m
        assert "dtype" in m

    def test_real_config_training_section(self):
        loaded = load_config("configs/train_config.yaml")
        t = loaded["training"]
        for key in ("epochs", "batch_size_per_gpu", "learning_rate", "seed"):
            assert key in t
