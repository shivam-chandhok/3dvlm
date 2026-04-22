"""
Data preparation script for the 3D VLM prototype.

1. Downloads ScanQA JSON splits (train/val) from the ATR-DBI/ScanQA Google Drive.
2. Scans a local ScanNet frames directory to build a manifest mapping
   scene_id -> list of frame image paths.

Usage:
    python -m data.prepare_data \
        --scannet_frames_dir /path/to/scannet_frames_25k \
        --output_dir ./data_prepared

ScanNet frames directory is expected to have structure:
    scannet_frames_25k/
        scene0000_00/
            color/
                0.jpg
                100.jpg
                ...
        scene0000_01/
            color/
                ...
"""

import argparse
import json
import os
from pathlib import Path

import gdown

SCANQA_GDRIVE_FOLDER_ID = "1-21A3TBE0QuofEwDg5oDz2z0HEdbVgL2"

SCANQA_EXPECTED_FILES = [
    "ScanQA_v1.0_train.json",
    "ScanQA_v1.0_val.json",
]


def download_scanqa(output_dir: Path):
    """Download ScanQA JSON splits from Google Drive."""
    output_dir.mkdir(parents=True, exist_ok=True)

    all_present = all((output_dir / f).exists() for f in SCANQA_EXPECTED_FILES)
    if all_present:
        print("[skip] ScanQA files already exist")
    else:
        folder_url = f"https://drive.google.com/drive/folders/{SCANQA_GDRIVE_FOLDER_ID}"
        print(f"[download] ScanQA from {folder_url} -> {output_dir}")
        gdown.download_folder(folder_url, output=str(output_dir), quiet=False)

    print("ScanQA JSONs ready.")


def build_frame_manifest(scannet_frames_dir: Path, output_dir: Path):
    """
    Walk the ScanNet frames directory and build a manifest:
        { scene_id: [frame_path_1, frame_path_2, ...] }
    """
    manifest = {}
    if not scannet_frames_dir.exists():
        print(
            f"[warn] ScanNet frames dir not found: {scannet_frames_dir}\n"
            "  You must download scannet_frames_25k from http://www.scan-net.org/\n"
            "  Register at the site, then use their download script.\n"
            "  Creating empty manifest for now."
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = output_dir / "frame_manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
        return

    for scene_dir in sorted(scannet_frames_dir.iterdir()):
        if not scene_dir.is_dir():
            continue
        scene_id = scene_dir.name

        color_dir = scene_dir / "color"
        if not color_dir.exists():
            # Try flat structure (images directly in scene dir)
            color_dir = scene_dir

        frames = sorted(
            [str(p) for p in color_dir.iterdir() if p.suffix.lower() in (".jpg", ".png", ".jpeg")],
        )
        if frames:
            manifest[scene_id] = frames

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "frame_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Frame manifest: {len(manifest)} scenes, saved to {manifest_path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare ScanQA + ScanNet data")
    parser.add_argument(
        "--scannet_frames_dir",
        type=str,
        default="./scannet_frames_25k",
        help="Path to ScanNet frames_25k directory",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data_prepared",
        help="Output directory for processed data",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    scannet_dir = Path(args.scannet_frames_dir)

    download_scanqa(output_dir)
    build_frame_manifest(scannet_dir, output_dir)

    print("\nData preparation complete. Files in:", output_dir)
    print("  - ScanQA_v1.0_train.json")
    print("  - ScanQA_v1.0_val.json")
    print("  - frame_manifest.json")


if __name__ == "__main__":
    main()
