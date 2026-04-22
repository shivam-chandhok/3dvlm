"""Tests for data/scanqa_dataset.py — ScanQADataset with real Qwen2-0.5B tokenizer."""

import json
import pytest
import torch

from data.scanqa_dataset import ScanQADataset


class TestScanQADatasetInit:
    def test_length_matches_filtered_data(self, tmp_scanqa_files, tokenizer):
        ds = ScanQADataset(
            scanqa_json=tmp_scanqa_files["qa_json"],
            manifest_json=tmp_scanqa_files["manifest_json"],
            tokenizer=tokenizer,
            num_views=4,
        )
        assert len(ds) == 2

    def test_filters_missing_scenes(self, tmp_path, tokenizer):
        """Samples whose scene_id is absent from the manifest are dropped."""
        qa = [
            {"scene_id": "missing_scene", "question": "q?", "answers": ["a"]},
            {"scene_id": "present_scene", "question": "q?", "answers": ["a"]},
        ]
        qa_path = tmp_path / "qa.json"
        qa_path.write_text(json.dumps(qa))

        from PIL import Image
        img_dir = tmp_path / "imgs"
        img_dir.mkdir()
        img_path = img_dir / "0.jpg"
        Image.new("RGB", (32, 32)).save(img_path)

        manifest = {"present_scene": [str(img_path)]}
        man_path = tmp_path / "man.json"
        man_path.write_text(json.dumps(manifest))

        ds = ScanQADataset(str(qa_path), str(man_path), tokenizer, num_views=1)
        assert len(ds) == 1


class TestScanQADatasetGetItem:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_scanqa_files, tokenizer):
        self.ds = ScanQADataset(
            scanqa_json=tmp_scanqa_files["qa_json"],
            manifest_json=tmp_scanqa_files["manifest_json"],
            tokenizer=tokenizer,
            num_views=4,
            max_seq_len=64,
        )

    def test_returns_required_keys(self):
        sample = self.ds[0]
        for key in ("images", "input_ids", "attention_mask", "labels"):
            assert key in sample

    def test_images_shape(self):
        sample = self.ds[0]
        assert sample["images"].shape == (4, 3, 518, 518)

    def test_input_ids_and_mask_length(self):
        sample = self.ds[0]
        assert sample["input_ids"].shape == (64,)
        assert sample["attention_mask"].shape == (64,)
        assert sample["labels"].shape == (64,)

    def test_labels_mask_prompt_tokens(self):
        """The prompt portion of labels should be -100 (masked)."""
        sample = self.ds[0]
        labels = sample["labels"]
        assert (labels == -100).any(), "Some tokens should be masked"
        assert (labels != -100).any(), "Not all tokens should be masked (answer exists)"

    def test_labels_mask_padding(self):
        sample = self.ds[0]
        pad_positions = sample["attention_mask"] == 0
        if pad_positions.any():
            assert (sample["labels"][pad_positions] == -100).all()

    def test_image_pixel_range(self):
        sample = self.ds[0]
        assert sample["images"].min() >= 0.0
        assert sample["images"].max() <= 1.0
