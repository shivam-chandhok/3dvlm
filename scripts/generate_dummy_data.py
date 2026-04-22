"""
Generate synthetic dummy data that matches the ScanQA / ScanNet format.

Creates:
  - Fake RGB images (64x64 noise) for a handful of scenes
  - ScanQA-format train JSON with questions + answers
  - frame_manifest.json mapping scene_id -> image paths

Usage:
    python scripts/generate_dummy_data.py --output_dir ./dummy_data --num_scenes 4 --frames_per_scene 8 --qa_per_scene 5
"""

import argparse
import json
import random
from pathlib import Path

from PIL import Image


QUESTIONS = [
    "What color is the wall?",
    "How many chairs are there?",
    "What is on the table?",
    "Is there a window in the room?",
    "What is the floor made of?",
    "Where is the lamp?",
    "What shape is the rug?",
    "How many doors can you see?",
    "Is the room bright or dark?",
    "What furniture is near the wall?",
]

ANSWERS = [
    ["white", "off-white"],
    ["two", "2"],
    ["a laptop", "laptop"],
    ["yes", "yes there is"],
    ["wood", "wooden"],
    ["on the desk", "next to the bed"],
    ["rectangular", "rectangle"],
    ["one", "1"],
    ["bright", "well lit"],
    ["a bookshelf", "shelf"],
]


def main():
    parser = argparse.ArgumentParser(description="Generate dummy ScanQA-format data")
    parser.add_argument("--output_dir", type=str, default="./dummy_data")
    parser.add_argument("--num_scenes", type=int, default=4)
    parser.add_argument("--frames_per_scene", type=int, default=8)
    parser.add_argument("--qa_per_scene", type=int, default=5)
    args = parser.parse_args()

    out = Path(args.output_dir)
    frames_root = out / "frames"
    manifest = {}
    qa_data = []

    for s in range(args.num_scenes):
        scene_id = f"scene{s:04d}_00"
        color_dir = frames_root / scene_id / "color"
        color_dir.mkdir(parents=True, exist_ok=True)

        frame_paths = []
        for f in range(args.frames_per_scene):
            img = Image.new(
                "RGB", (64, 64),
                color=(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)),
            )
            p = color_dir / f"{f * 100}.jpg"
            img.save(p)
            frame_paths.append(str(p.resolve()))

        manifest[scene_id] = frame_paths

        for q_idx in range(args.qa_per_scene):
            i = (s * args.qa_per_scene + q_idx) % len(QUESTIONS)
            qa_data.append({
                "scene_id": scene_id,
                "question": QUESTIONS[i],
                "answers": ANSWERS[i],
            })

    out.mkdir(parents=True, exist_ok=True)

    manifest_path = out / "frame_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    qa_path = out / "ScanQA_v1.0_train.json"
    with open(qa_path, "w") as f:
        json.dump(qa_data, f, indent=2)

    # Reuse train as val for dummy run
    val_path = out / "ScanQA_v1.0_val.json"
    with open(val_path, "w") as f:
        json.dump(qa_data[:4], f, indent=2)

    print(f"Dummy data generated in {out}/")
    print(f"  Scenes:     {args.num_scenes}")
    print(f"  Frames/scene: {args.frames_per_scene}")
    print(f"  QA pairs:   {len(qa_data)}")
    print(f"  Files:")
    print(f"    {manifest_path}")
    print(f"    {qa_path}")
    print(f"    {val_path}")
    print(f"    {frames_root}/")


if __name__ == "__main__":
    main()
