"""
Training script for the 3D VLM prototype.

Usage:
    accelerate launch --num_processes 4 train.py --config configs/train_config.yaml
"""

import argparse
import math
import os
import random
import time
from pathlib import Path

import torch
import yaml
from accelerate import Accelerator
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

try:
    import wandb
except ImportError:
    wandb = None

from data.scanqa_dataset import ScanQADataset
from model.vlm import ThreeDVLM


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def train(config: dict, resume_from: str | None = None):
    accelerator = Accelerator(
        gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
        mixed_precision="bf16",
    )

    set_seed(config["training"]["seed"])

    # --- Wandb ---
    wandb_cfg = config.get("wandb", {})
    use_wandb = wandb_cfg.get("enabled", False) and wandb is not None and accelerator.is_main_process
    if use_wandb:
        wandb.init(
            project=wandb_cfg.get("project", "3d-vlm"),
            name=wandb_cfg.get("run_name"),
            config=config,
        )

    # --- Build model ---
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dtype = dtype_map[config["model"]["dtype"]]

    accelerator.print("Building model...")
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

    trainable_params = model.get_trainable_params()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in trainable_params)
    accelerator.print(
        f"Total params: {total_params / 1e6:.1f}M | "
        f"Trainable: {trainable_count / 1e6:.1f}M ({100 * trainable_count / total_params:.1f}%)"
    )

    # --- Dataset ---
    accelerator.print("Loading dataset...")
    train_dataset = ScanQADataset(
        scanqa_json=config["data"]["train_json"],
        manifest_json=config["data"]["manifest_json"],
        tokenizer=model.tokenizer,
        num_views=config["data"]["num_views"],
        max_seq_len=config["data"]["max_seq_len"],
    )
    accelerator.print(f"Train samples: {len(train_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size_per_gpu"],
        shuffle=True,
        num_workers=config["data"]["num_workers"],
        pin_memory=True,
        drop_last=True,
    )

    # --- Optimizer & scheduler ---
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    num_epochs = config["training"]["epochs"]
    num_training_steps = num_epochs * math.ceil(
        len(train_loader) / config["training"]["gradient_accumulation_steps"]
    )

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config["training"]["warmup_steps"],
        num_training_steps=num_training_steps,
    )

    # --- Accelerate prepare ---
    model, optimizer, train_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, scheduler
    )

    # --- Resume from checkpoint ---
    start_epoch = 0
    global_step = 0
    if resume_from is not None:
        ckpt_dir = Path(resume_from)
        accelerator.print(f"Resuming from {ckpt_dir}...")
        unwrapped = accelerator.unwrap_model(model)

        unwrapped.projector.load_state_dict(
            torch.load(ckpt_dir / "projector.pt", map_location="cpu")
        )
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        adapter_path = ckpt_dir / "lora_adapter"
        safetensor_file = adapter_path / "adapter_model.safetensors"
        bin_file = adapter_path / "adapter_model.bin"
        if safetensor_file.exists():
            lora_state = load_file(str(safetensor_file))
        else:
            lora_state = torch.load(bin_file, map_location="cpu")
        set_peft_model_state_dict(unwrapped.llm, lora_state)

        train_state_path = ckpt_dir / "training_state.pt"
        if train_state_path.exists():
            train_state = torch.load(train_state_path, map_location="cpu")
            optimizer.load_state_dict(train_state["optimizer"])
            scheduler.load_state_dict(train_state["scheduler"])
            start_epoch = train_state["epoch"]
            global_step = train_state["global_step"]
            accelerator.print(f"Resumed at epoch {start_epoch + 1}, global_step {global_step}")
        else:
            accelerator.print("No training_state.pt found, resuming model weights only")

    # --- Training loop ---
    save_dir = Path(config["checkpoint"]["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    log_every = config["checkpoint"]["log_every_steps"]

    accelerator.print("Starting training...")

    for epoch in range(start_epoch, num_epochs):
        model.train()
        epoch_loss = 0.0
        epoch_steps = 0
        t0 = time.time()

        for step, batch in enumerate(train_loader):
            with accelerator.accumulate(model):
                outputs = model(
                    images=batch["images"],
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )
                loss = outputs.loss

                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable_params, config["training"]["max_grad_norm"])

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1

            epoch_loss += loss.detach().item()
            epoch_steps += 1

            if global_step % log_every == 0 and accelerator.is_main_process:
                avg_loss = epoch_loss / epoch_steps
                lr_now = scheduler.get_last_lr()[0]
                elapsed = time.time() - t0
                print(
                    f"Epoch {epoch+1}/{num_epochs} | Step {global_step} | "
                    f"Loss: {loss.item():.4f} (avg: {avg_loss:.4f}) | "
                    f"LR: {lr_now:.2e} | Time: {elapsed:.1f}s"
                )
                if use_wandb:
                    wandb.log({
                        "train/loss": loss.item(),
                        "train/avg_loss": avg_loss,
                        "train/lr": lr_now,
                        "train/epoch": epoch + 1,
                    }, step=global_step)

        # End of epoch
        avg_epoch_loss = epoch_loss / max(epoch_steps, 1)
        accelerator.print(
            f"Epoch {epoch+1} done | Avg loss: {avg_epoch_loss:.4f} | "
            f"Time: {time.time() - t0:.1f}s"
        )
        if use_wandb:
            wandb.log({
                "train/epoch_loss": avg_epoch_loss,
                "train/epoch": epoch + 1,
            }, step=global_step)

        if config["checkpoint"]["save_every_epoch"]:
            ckpt_dir = save_dir / f"epoch_{epoch+1}"
            accelerator.print(f"Saving checkpoint to {ckpt_dir}")
            accelerator.wait_for_everyone()
            unwrapped_model = accelerator.unwrap_model(model)

            if accelerator.is_main_process:
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                # Save projector
                torch.save(
                    unwrapped_model.projector.state_dict(),
                    ckpt_dir / "projector.pt",
                )
                # Save LoRA adapter
                unwrapped_model.llm.save_pretrained(ckpt_dir / "lora_adapter")
                # Save optimizer, scheduler, and training state for resume
                torch.save({
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch + 1,
                    "global_step": global_step,
                }, ckpt_dir / "training_state.pt")
                # Save config for reproducibility
                with open(ckpt_dir / "config.yaml", "w") as f:
                    yaml.dump(config, f)

    if use_wandb:
        wandb.finish()
    accelerator.print("Training complete.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/train_config.yaml")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint dir to resume from (e.g. checkpoints/epoch_3)")
    args = parser.parse_args()

    config = load_config(args.config)
    train(config, resume_from=args.resume)


if __name__ == "__main__":
    main()
