"""Tests for data/prepare_data.py — download_scanqa and build_frame_manifest."""

import json
import pytest
from pathlib import Path
from unittest.mock import patch

from data.prepare_data import download_scanqa, build_frame_manifest, SCANQA_URLS


class TestDownloadScanqa:
    def test_creates_output_dir(self, tmp_path):
        out = tmp_path / "new_dir"
        with patch("data.prepare_data.urllib.request.urlretrieve"):
            download_scanqa(out)
        assert out.exists()

    def test_downloads_both_splits(self, tmp_path):
        with patch("data.prepare_data.urllib.request.urlretrieve") as mock_dl:
            download_scanqa(tmp_path)
        assert mock_dl.call_count == 2
        downloaded_names = {Path(c[0][1]).name for c in mock_dl.call_args_list}
        assert "ScanQA_v1.0_train.json" in downloaded_names
        assert "ScanQA_v1.0_val.json" in downloaded_names

    def test_skips_existing_files(self, tmp_path):
        (tmp_path / "ScanQA_v1.0_train.json").touch()
        (tmp_path / "ScanQA_v1.0_val.json").touch()
        with patch("data.prepare_data.urllib.request.urlretrieve") as mock_dl:
            download_scanqa(tmp_path)
        assert mock_dl.call_count == 0


class TestBuildFrameManifest:
    def _make_scannet_tree(self, root: Path, scenes: dict[str, list[str]]):
        for scene_id, filenames in scenes.items():
            color_dir = root / scene_id / "color"
            color_dir.mkdir(parents=True)
            for fname in filenames:
                (color_dir / fname).touch()

    def test_builds_manifest_from_scene_dirs(self, tmp_path):
        frames_dir = tmp_path / "frames"
        self._make_scannet_tree(frames_dir, {
            "scene0000_00": ["0.jpg", "100.jpg"],
            "scene0000_01": ["0.jpg"],
        })
        out = tmp_path / "out"
        build_frame_manifest(frames_dir, out)

        manifest = json.loads((out / "frame_manifest.json").read_text())
        assert len(manifest) == 2
        assert len(manifest["scene0000_00"]) == 2
        assert len(manifest["scene0000_01"]) == 1

    def test_empty_manifest_when_dir_missing(self, tmp_path):
        frames_dir = tmp_path / "nonexistent"
        out = tmp_path / "out"
        build_frame_manifest(frames_dir, out)

        manifest = json.loads((out / "frame_manifest.json").read_text())
        assert manifest == {}

    def test_ignores_non_image_files(self, tmp_path):
        frames_dir = tmp_path / "frames"
        scene_dir = frames_dir / "scene0000_00" / "color"
        scene_dir.mkdir(parents=True)
        (scene_dir / "0.jpg").touch()
        (scene_dir / "meta.txt").touch()

        out = tmp_path / "out"
        build_frame_manifest(frames_dir, out)
        manifest = json.loads((out / "frame_manifest.json").read_text())
        assert len(manifest["scene0000_00"]) == 1

    def test_scanqa_urls_has_expected_keys(self):
        assert "train" in SCANQA_URLS
        assert "val" in SCANQA_URLS
