"""
Inference script for the 3D VLM prototype.

Single-question mode:
    python inference.py \
        --checkpoint_dir ./checkpoints/epoch_5 \
        --image_dir /path/to/scene/images \
        --question "What color is the table?"

Validation evaluation mode:
    python inference.py \
        --checkpoint_dir ./checkpoints/epoch_5 \
        --val_json /path/to/ScanQA_v1.0_val.json \
        --manifest_json /path/to/frame_manifest.json
"""

import argparse
import glob
import json
import random
import time
from pathlib import Path

import torch
import yaml
from PIL import Image
from torchvision import transforms

from model.vlm import ThreeDVLM


VGGT_IMG_SIZE = 518


def load_images(image_dir: str, num_views: int = 16) -> torch.Tensor:
    """Load and preprocess multi-view images from a directory."""
    img_paths = sorted(
        glob.glob(f"{image_dir}/*.jpg")
        + glob.glob(f"{image_dir}/*.png")
        + glob.glob(f"{image_dir}/*.jpeg")
    )

    if not img_paths:
        raise FileNotFoundError(f"No images found in {image_dir}")

    # Uniformly sample views
    if len(img_paths) >= num_views:
        step = len(img_paths) / num_views
        indices = [int(i * step) for i in range(num_views)]
    else:
        indices = list(range(len(img_paths)))
        while len(indices) < num_views:
            indices.append(indices[-1])

    transform = transforms.Compose([
        transforms.Resize((VGGT_IMG_SIZE, VGGT_IMG_SIZE)),
        transforms.ToTensor(),
    ])

    images = []
    for idx in indices:
        img = Image.open(img_paths[idx]).convert("RGB")
        images.append(transform(img))

    return torch.stack(images)  # [S, 3, 518, 518]


def load_model(checkpoint_dir: str, device: str = "cuda") -> ThreeDVLM:
    """Load model with saved projector and LoRA weights."""
    ckpt_dir = Path(checkpoint_dir)
    config_path = ckpt_dir / "config.yaml"

    with open(config_path) as f:
        config = yaml.safe_load(f)

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dtype = dtype_map[config["model"]["dtype"]]

    model = ThreeDVLM(
        llm_name=config["model"]["llm_name"],
        vggt_model_id=config["model"]["vggt_model_id"],
        num_visual_tokens=config["model"]["num_visual_tokens"],
        lora_r=config["lora"]["r"],
        lora_alpha=config["lora"]["alpha"],
        lora_dropout=config["lora"]["dropout"],
        lora_target_modules=config["lora"]["target_modules"],
        dtype=dtype,
    )

    # Load projector weights
    projector_path = ckpt_dir / "projector.pt"
    model.projector.load_state_dict(torch.load(projector_path, map_location="cpu"))

    # Load LoRA adapter
    from peft import PeftModel
    lora_path = ckpt_dir / "lora_adapter"
    model.llm = PeftModel.from_pretrained(
        model.llm.base_model.model, str(lora_path)
    )

    model = model.to(device)
    model.eval()
    return model


def load_scene_views(
    scene_id: str, scene_frames: dict, num_views: int = 16
) -> torch.Tensor:
    """Load uniformly-sampled views for a scene from the frame manifest."""
    frame_paths = scene_frames[scene_id]

    if len(frame_paths) >= num_views:
        step = len(frame_paths) / num_views
        indices = [int(i * step) for i in range(num_views)]
    else:
        indices = list(range(len(frame_paths)))
        while len(indices) < num_views:
            indices.append(indices[-1])

    transform = transforms.Compose([
        transforms.Resize((VGGT_IMG_SIZE, VGGT_IMG_SIZE)),
        transforms.ToTensor(),
    ])

    images = []
    for idx in indices:
        img = Image.open(frame_paths[idx]).convert("RGB")
        images.append(transform(img))

    return torch.stack(images)  # [S, 3, 518, 518]


def normalize_answer(text: str) -> str:
    """Lowercase, strip whitespace and trailing punctuation."""
    return text.lower().strip().rstrip(".")


def compute_exact_match(prediction: str, ground_truths: list[str]) -> float:
    """Returns 1.0 if the normalized prediction matches any ground truth, else 0.0."""
    pred_norm = normalize_answer(prediction)
    return float(any(normalize_answer(gt) == pred_norm for gt in ground_truths))


def compute_relaxed_match(prediction: str, ground_truths: list[str]) -> float:
    """Returns 1.0 if any ground truth is contained in the prediction (or vice versa)."""
    pred_norm = normalize_answer(prediction)
    for gt in ground_truths:
        gt_norm = normalize_answer(gt)
        if gt_norm in pred_norm or pred_norm in gt_norm:
            return 1.0
    return 0.0


def evaluate(
    model: ThreeDVLM,
    val_json: str,
    manifest_json: str,
    num_views: int = 16,
    max_new_tokens: int = 128,
    device: str = "cuda",
    output_path: str | None = None,
    max_samples: int | None = None,
):
    """Run evaluation on the ScanQA validation set."""
    with open(val_json) as f:
        val_data = json.load(f)
    with open(manifest_json) as f:
        scene_frames = json.load(f)

    # Filter to samples whose scenes exist in the manifest
    val_data = [item for item in val_data if item["scene_id"] in scene_frames]
    print(f"Evaluating on {len(val_data)} samples ({len(set(item['scene_id'] for item in val_data))} scenes)")

    if max_samples is not None:
        random.seed(42)
        val_data = random.sample(val_data, min(max_samples, len(val_data)))
        print(f"Subsampled to {len(val_data)} samples")

    results = []
    em_total = 0.0
    rm_total = 0.0
    t0 = time.time()

    for i, item in enumerate(val_data):
        scene_id = item["scene_id"]
        question = item["question"]
        gt_answers = item["answers"]

        images = load_scene_views(scene_id, scene_frames, num_views=num_views)
        images = images.unsqueeze(0).to(device)  # [1, S, 3, H, W]

        prompt = f"Question: {question}\nAnswer:"
        encoded = model.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)

        with torch.no_grad():
            generated_ids = model.generate(
                images=images,
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        prediction = model.tokenizer.decode(generated_ids[0], skip_special_tokens=True)

        em = compute_exact_match(prediction, gt_answers)
        rm = compute_relaxed_match(prediction, gt_answers)
        em_total += em
        rm_total += rm

        results.append({
            "question_id": item.get("question_id", f"val-{i}"),
            "scene_id": scene_id,
            "question": question,
            "ground_truths": gt_answers,
            "prediction": prediction,
            "exact_match": em,
            "relaxed_match": rm,
        })

        if (i + 1) % 50 == 0 or (i + 1) == len(val_data):
            elapsed = time.time() - t0
            print(
                f"[{i+1}/{len(val_data)}] "
                f"EM: {em_total/(i+1):.4f} | "
                f"Relaxed: {rm_total/(i+1):.4f} | "
                f"Time: {elapsed:.1f}s ({elapsed/(i+1):.2f}s/sample)"
            )

    n = len(val_data)
    print("\n" + "=" * 60)
    print(f"Final Results ({n} samples)")
    print(f"  Exact Match:   {em_total/n:.4f} ({int(em_total)}/{n})")
    print(f"  Relaxed Match: {rm_total/n:.4f} ({int(rm_total)}/{n})")
    print("=" * 60)

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(
                {
                    "metrics": {
                        "exact_match": em_total / n,
                        "relaxed_match": rm_total / n,
                        "num_samples": n,
                    },
                    "predictions": results,
                },
                f,
                indent=2,
            )
        print(f"Results saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="3D VLM Inference & Evaluation")
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--num_views", type=int, default=16)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--device", type=str, default="cuda")

    # Single-question mode
    parser.add_argument("--image_dir", type=str, default=None)
    parser.add_argument("--question", type=str, default=None)

    # Validation evaluation mode
    parser.add_argument("--val_json", type=str, default=None)
    parser.add_argument("--manifest_json", type=str, default=None)
    parser.add_argument("--output", type=str, default=None,
                        help="Path to save evaluation results JSON")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Evaluate on a random subset (useful for quick checks)")

    args = parser.parse_args()

    eval_mode = args.val_json is not None
    single_mode = args.image_dir is not None and args.question is not None

    if not eval_mode and not single_mode:
        parser.error(
            "Provide either --val_json + --manifest_json for evaluation, "
            "or --image_dir + --question for single-question inference."
        )

    if eval_mode and args.manifest_json is None:
        parser.error("--manifest_json is required when using --val_json")

    print(f"Loading model from {args.checkpoint_dir}...")
    model = load_model(args.checkpoint_dir, device=args.device)

    if eval_mode:
        evaluate(
            model=model,
            val_json=args.val_json,
            manifest_json=args.manifest_json,
            num_views=args.num_views,
            max_new_tokens=args.max_new_tokens,
            device=args.device,
            output_path=args.output,
            max_samples=args.max_samples,
        )
    else:
        print(f"Loading images from {args.image_dir}...")
        images = load_images(args.image_dir, num_views=args.num_views)
        images = images.unsqueeze(0).to(args.device)  # [1, S, 3, H, W]

        prompt = f"Question: {args.question}\nAnswer:"
        encoded = model.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = encoded["input_ids"].to(args.device)
        attention_mask = encoded["attention_mask"].to(args.device)

        print("Generating answer...")
        with torch.no_grad():
            generated_ids = model.generate(
                images=images,
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )

        answer = model.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        print(f"\nQuestion: {args.question}")
        print(f"Answer: {answer}")


if __name__ == "__main__":
    main()
