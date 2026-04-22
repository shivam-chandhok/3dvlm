import json
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class ScanQADataset(Dataset):
    """
    PyTorch Dataset for ScanQA: loads multi-view ScanNet frames + question-answer pairs.

    Expected files:
        - scanqa_json:  ScanQA JSON file (list of dicts with scene_id, question, answers)
        - manifest_json: Mapping from scene_id -> list of frame image paths
    """

    VGGT_IMG_SIZE = 518

    def __init__(
        self,
        scanqa_json: str,
        manifest_json: str,
        tokenizer,
        num_views: int = 4,
        max_seq_len: int = 256,
    ):
        with open(scanqa_json) as f:
            self.qa_data = json.load(f)

        with open(manifest_json) as f:
            self.scene_frames = json.load(f)

        self.tokenizer = tokenizer
        self.num_views = num_views
        self.max_seq_len = max_seq_len

        self.img_transform = transforms.Compose([
            transforms.Resize((self.VGGT_IMG_SIZE, self.VGGT_IMG_SIZE)),
            transforms.ToTensor(),  # -> [0, 1]
        ])

        # Filter out samples whose scene has no frames in the manifest
        self.qa_data = [
            item for item in self.qa_data
            if item["scene_id"] in self.scene_frames
        ]

    def __len__(self):
        return len(self.qa_data)

    def _load_views(self, scene_id: str) -> torch.Tensor:
        """Load num_views uniformly sampled frames for a scene. Returns [S, 3, H, W]."""
        frame_paths = self.scene_frames[scene_id]

        if len(frame_paths) >= self.num_views:
            indices = sorted(random.sample(range(len(frame_paths)), self.num_views))
        else:
            indices = list(range(len(frame_paths)))
            while len(indices) < self.num_views:
                indices.append(random.choice(range(len(frame_paths))))
            indices.sort()

        images = []
        for idx in indices:
            img = Image.open(frame_paths[idx]).convert("RGB")
            images.append(self.img_transform(img))

        return torch.stack(images)  # [S, 3, 518, 518]

    def __getitem__(self, idx):
        item = self.qa_data[idx]
        scene_id = item["scene_id"]
        question = item["question"]
        answer = random.choice(item["answers"])  # pick one answer at random during training

        # Load multi-view images
        images = self._load_views(scene_id)  # [S, 3, 518, 518]

        # Format text: "Question: {q}\nAnswer: {a}"
        prompt = f"Question: {question}\nAnswer:"
        full_text = f"{prompt} {answer}{self.tokenizer.eos_token}"

        prompt_enc = self.tokenizer(
            prompt, add_special_tokens=False, return_tensors="pt"
        )
        full_enc = self.tokenizer(
            full_text,
            add_special_tokens=False,
            max_length=self.max_seq_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        input_ids = full_enc["input_ids"].squeeze(0)
        attention_mask = full_enc["attention_mask"].squeeze(0)

        # Labels: mask the prompt portion with -100, only supervise the answer
        labels = input_ids.clone()
        prompt_len = prompt_enc["input_ids"].shape[1]
        labels[:prompt_len] = -100
        # Also mask padding
        labels[attention_mask == 0] = -100

        return {
            "images": images,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
