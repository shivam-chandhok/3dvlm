"""Tests for inference.py — image loading and checkpoint-based model loading."""

import json
import pytest
import torch
import yaml
from pathlib import Path
from PIL import Image

from inference import load_images, load_model, VGGT_IMG_SIZE


class TestLoadImages:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        self.img_dir = tmp_path / "imgs"
        self.img_dir.mkdir()

    def _create_images(self, n: int, ext: str = ".jpg"):
        for i in range(n):
            img = Image.new("RGB", (100, 100), color=(i * 30, i * 30, i * 30))
            img.save(self.img_dir / f"img_{i:03d}{ext}")

    def test_loads_exact_num_views(self):
        self._create_images(8)
        out = load_images(str(self.img_dir), num_views=4)
        assert out.shape == (4, 3, VGGT_IMG_SIZE, VGGT_IMG_SIZE)

    def test_pads_when_fewer_images(self):
        self._create_images(2)
        out = load_images(str(self.img_dir), num_views=4)
        assert out.shape[0] == 4

    def test_pixel_range_zero_one(self):
        self._create_images(4)
        out = load_images(str(self.img_dir), num_views=4)
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    def test_raises_when_no_images(self):
        with pytest.raises(FileNotFoundError):
            load_images(str(self.img_dir), num_views=4)

    def test_handles_png_images(self):
        self._create_images(4, ext=".png")
        out = load_images(str(self.img_dir), num_views=4)
        assert out.shape == (4, 3, VGGT_IMG_SIZE, VGGT_IMG_SIZE)

    def test_output_is_float_tensor(self):
        self._create_images(4)
        out = load_images(str(self.img_dir), num_views=2)
        assert out.dtype == torch.float32


class TestLoadModel:
    def test_load_model_builds_real_model(self, tmp_path, three_d_vlm, device):
        """Save the real model's projector + LoRA, then reload via load_model."""
        ckpt_dir = tmp_path / "ckpt"
        ckpt_dir.mkdir()

        cfg = {
            "model": {
                "llm_name": "Qwen/Qwen2-0.5B",
                "vggt_model_id": "facebook/VGGT-1B",
                "num_visual_tokens": 64,
                "dtype": "bfloat16",
            },
            "lora": {
                "r": 16, "alpha": 32, "dropout": 0.05,
                "target_modules": ["q_proj", "v_proj"],
            },
        }
        (ckpt_dir / "config.yaml").write_text(yaml.dump(cfg))

        torch.save(three_d_vlm.projector.state_dict(), ckpt_dir / "projector.pt")
        three_d_vlm.llm.save_pretrained(ckpt_dir / "lora_adapter")

        loaded = load_model(str(ckpt_dir), device=str(device))
        assert hasattr(loaded, "projector")
        assert hasattr(loaded, "llm")

        param = next(loaded.parameters())
        assert param.device.type == "cuda"

    def test_loaded_model_can_generate(self, tmp_path, three_d_vlm, device):
        """Saved model should be able to run generate after reloading."""
        ckpt_dir = tmp_path / "ckpt2"
        ckpt_dir.mkdir()

        cfg = {
            "model": {
                "llm_name": "Qwen/Qwen2-0.5B",
                "vggt_model_id": "facebook/VGGT-1B",
                "num_visual_tokens": 64,
                "dtype": "bfloat16",
            },
            "lora": {
                "r": 16, "alpha": 32, "dropout": 0.05,
                "target_modules": ["q_proj", "v_proj"],
            },
        }
        (ckpt_dir / "config.yaml").write_text(yaml.dump(cfg))

        torch.save(three_d_vlm.projector.state_dict(), ckpt_dir / "projector.pt")
        three_d_vlm.llm.save_pretrained(ckpt_dir / "lora_adapter")

        loaded = load_model(str(ckpt_dir), device=str(device))

        B, S = 1, 2
        images = torch.rand(B, S, 3, 518, 518, device=device, dtype=torch.bfloat16)
        prompt = "Question: What is this?\nAnswer:"
        enc = loaded.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)

        gen_ids = loaded.generate(images, input_ids, attn_mask, max_new_tokens=5)
        assert gen_ids.dim() == 2
        assert gen_ids.shape[0] == B
