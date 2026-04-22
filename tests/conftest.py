"""Shared fixtures for the 3D VLM test suite.

Models are loaded on GPU with session scope so VGGT-1B and Qwen2-0.5B are
downloaded and initialized only once across the entire test run.
"""

import json
from pathlib import Path

import pytest
import torch


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def device():
    assert torch.cuda.is_available(), "GPU required to run the test suite"
    return torch.device("cuda")


# ---------------------------------------------------------------------------
# Real models (session-scoped — loaded once, shared across all tests)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def vggt_encoder(device):
    """Real frozen VGGT-1B encoder on GPU."""
    from model.vggt_encoder import VGGTEncoder
    enc = VGGTEncoder(model_id="facebook/VGGT-1B", dtype=torch.bfloat16)
    enc = enc.to(device)
    return enc


@pytest.fixture(scope="session")
def three_d_vlm(device):
    """Real ThreeDVLM (VGGT-1B + Qwen2-0.5B + LoRA + projection) on GPU."""
    from model.vlm import ThreeDVLM
    model = ThreeDVLM(
        llm_name="Qwen/Qwen2-0.5B",
        vggt_model_id="facebook/VGGT-1B",
        num_visual_tokens=64,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        lora_target_modules=["q_proj", "v_proj"],
        dtype=torch.bfloat16,
    )
    model = model.to(device)
    return model


@pytest.fixture(scope="session")
def tokenizer():
    """Real Qwen2-0.5B tokenizer."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B", trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


@pytest.fixture(scope="session")
def sanity_vlm(device):
    """Real SanityVLM (DummyVGGTEncoder + Qwen2-0.5B + LoRA) on GPU."""
    from sanity_check import SanityVLM
    model = SanityVLM(
        llm_name="Qwen/Qwen2-0.5B",
        num_visual_tokens=64,
        dtype=torch.bfloat16,
    )
    model = model.to(device)
    return model


# ---------------------------------------------------------------------------
# Temporary data fixtures for dataset / prepare_data tests
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_scanqa_files(tmp_path):
    """Create minimal ScanQA JSON + manifest + fake images on disk."""
    scene_id = "scene0001_00"
    img_dir = tmp_path / "frames" / scene_id / "color"
    img_dir.mkdir(parents=True)

    frame_paths = []
    for i in range(6):
        p = img_dir / f"{i}.jpg"
        from PIL import Image
        Image.new("RGB", (64, 64), color=(i * 40, i * 40, i * 40)).save(p)
        frame_paths.append(str(p))

    qa_data = [
        {"scene_id": scene_id, "question": "What color is the wall?", "answers": ["white", "beige"]},
        {"scene_id": scene_id, "question": "How many chairs?", "answers": ["two", "2"]},
    ]
    qa_path = tmp_path / "scanqa.json"
    qa_path.write_text(json.dumps(qa_data))

    manifest = {scene_id: frame_paths}
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))

    return {
        "qa_json": str(qa_path),
        "manifest_json": str(manifest_path),
        "frames_dir": str(tmp_path / "frames"),
        "scene_id": scene_id,
    }
