# 3D VLM Prototype: VGGT + Qwen2-0.5B

A 3D Vision-Language Model that combines a frozen VGGT-1B (3D visual geometry encoder) with Qwen2-0.5B (language model) via a learnable projection module. Trained on ScanQA for 3D scene question answering.

## Architecture

- **Visual Encoder**: Frozen VGGT-1B — takes multi-view images and produces 3D-geometry-aware tokens
- **Projection Module**: Cross-attention pooling (64 learnable queries) + MLP to map VGGT features (dim 2048) into LLM embedding space (dim 896)
- **Language Model**: Qwen2-0.5B with LoRA fine-tuning on q_proj and v_proj

## Setup

```bash
conda create -n 3dvlm python=3.12 -y
conda activate 3dvlm
pip install -r requirements.txt
```

### Data Preparation

1. Register for ScanNet v2 access at http://www.scan-net.org/
2. Download `scannet_frames_25k` subset
3. Run the data preparation script:

```bash
python -m data.prepare_data \
    --scannet_frames_dir /path/to/scannet_frames_25k \
    --output_dir ./data_prepared
```

## Training

Default (4 GPUs):

```bash
accelerate launch --num_processes 4 --mixed_precision bf16 train.py --config configs/train_config.yaml
```

Fewer GPUs — adjust `--num_processes` and increase `gradient_accumulation_steps` in `configs/train_config.yaml` to keep the same effective batch size:

| GPUs | `--num_processes` | `gradient_accumulation_steps` | Effective batch size |
|------|-------------------|-------------------------------|----------------------|
| 4    | 4                 | 2                             | 32                   |
| 2    | 2                 | 4                             | 32                   |
| 1    | 1                 | 8                             | 32                   |

## Inference

Single-question mode:

```bash
python inference.py \
    --checkpoint_dir ./checkpoints/epoch_5 \
    --image_dir /path/to/scene/images \
    --question "What color is the table?"
```

## Evaluation

Run the model against the full ScanQA validation set and report Exact Match / Relaxed Match metrics:

```bash
python inference.py \
    --checkpoint_dir ./checkpoints/epoch_5 \
    --val_json ./data_prepared/ScanQA_v1.0_val.json \
    --manifest_json ./data_prepared/frame_manifest.json \
    --output ./eval_results.json
```

Quick sanity check on a random subset:

```bash
python inference.py \
    --checkpoint_dir ./checkpoints/epoch_5 \
    --val_json ./data_prepared/ScanQA_v1.0_val.json \
    --manifest_json ./data_prepared/frame_manifest.json \
    --max_samples 100 \
    --output ./eval_results_quick.json
```

The `--output` JSON contains per-sample predictions and aggregate metrics (`exact_match`, `relaxed_match`).

## Workflow

```mermaid
flowchart TD
    Z[conda create -n 3dvlm python=3.12] --> A[pip install -r requirements.txt]
    A --> B["sbatch run_sanity_check.sh\n(mock encoder, dummy data, 1 GPU)"]
    B --> C{Sanity check passed?}
    C -- No --> D[Debug and fix]
    D --> B
    C -- Yes --> E[Register for ScanNet v2 access]
    E --> F[Download scannet_frames_25k]
    F --> G["Run prepare_data.py\n(downloads ScanQA JSONs, builds manifest)"]
    G --> H["sbatch run_train.sh\n(real VGGT + Qwen2, 1–4x A100)"]
    H --> I[Checkpoints saved per epoch]
    I --> J["python inference.py\n(load checkpoint, ask questions)"]
    I --> L["python inference.py --val_json ...\n(evaluate on ScanQA val set)"]
    J --> K[Model generates answer]
    L --> M[Exact Match / Relaxed Match metrics]
```

## Step-by-Step Guide

Follow these steps in exact order. The pipeline is split into two phases: first validate that the code works, then download data and train.

**Phase A — Validate the pipeline (no data download needed)**

1. **Create a conda environment.** Run `conda create -n 3dvlm python=3.12 -y && conda activate 3dvlm` to set up a clean isolated environment. Then run `pip install -r requirements.txt` to install torch, transformers, peft, accelerate, vggt, and the other dependencies.

2. **Run the sanity check.** Submit `sbatch scripts/run_sanity_check.sh` (1 GPU, 30 minutes). This builds a lightweight version of the model using a mock VGGT encoder, runs a forward and backward pass with dummy data, and verifies that the loss is finite, the projector and LoRA parameters receive gradients, and the encoder and base LLM weights stay frozen. Check `logs/sanity_*.out` for the results — you should see "ALL SANITY CHECKS PASSED" at the end. Fix any issues before moving on.

**Phase B — Download data and train**

3. **Obtain ScanNet access.** Go to http://www.scan-net.org/, fill out the Terms of Use form with your institutional email, and wait for download credentials. This is required to get the RGB frames that the model trains on.

4. **Download ScanNet frames.** Once you have credentials, use their download script to fetch the `scannet_frames_25k` subset (~10 GB). This is a pre-sampled set of ~25K frames across 800 indoor scenes — much smaller than the full 2.5M-frame dataset.

5. **Run data preparation.** Execute `python -m data.prepare_data --scannet_frames_dir /path/to/scannet_frames_25k --output_dir ./data_prepared`. This downloads the ScanQA train/val JSON files from GitHub and scans your ScanNet frames directory to build `frame_manifest.json`, which maps each scene ID to its list of frame image paths. After this step you should have three files in `data_prepared/`: `ScanQA_v1.0_train.json`, `ScanQA_v1.0_val.json`, and `frame_manifest.json`.

6. **Launch training.** Submit `sbatch scripts/run_train.sh` (4 GPUs, up to 24 hours). This loads the real VGGT-1B encoder (frozen), Qwen2-0.5B with LoRA, and the projection module, then trains on ScanQA for 10 epochs with AdamW and cosine LR scheduling. Checkpoints are saved to `checkpoints/epoch_N/` after every epoch, each containing `projector.pt`, a `lora_adapter/` directory, and the training `config.yaml`. You can also train on fewer GPUs (2 or 1) by changing `--num_processes` in the launch command and increasing `gradient_accumulation_steps` in the config to preserve the effective batch size (see the Training section above for a reference table).

7. **Run inference.** Once training completes, run `python inference.py --checkpoint_dir ./checkpoints/epoch_10 --image_dir /path/to/scene/images --question "What color is the table?"`. This loads the saved projector and LoRA weights, processes your multi-view images through the full pipeline, and prints the generated answer.

8. **Evaluate on the validation set.** Run `python inference.py --checkpoint_dir ./checkpoints/epoch_10 --val_json ./data_prepared/ScanQA_v1.0_val.json --manifest_json ./data_prepared/frame_manifest.json --output ./eval_results.json`. This iterates over all 4675 val samples, generates a prediction for each, and reports two metrics: **Exact Match** (normalized prediction equals any ground truth answer) and **Relaxed Match** (ground truth is a substring of the prediction or vice versa). Use `--max_samples N` for a quick check on a random subset. Results are saved to the `--output` JSON with per-sample predictions for further analysis.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Project Structure

```
3d_vlm/
├── configs/
│   └── train_config.yaml
├── data/
│   ├── scanqa_dataset.py
│   └── prepare_data.py
├── model/
│   ├── vggt_encoder.py
│   ├── projection.py
│   └── vlm.py
├── tests/
│   ├── conftest.py
│   ├── test_projection.py
│   ├── test_vggt_encoder.py
│   ├── test_vlm.py
│   ├── test_scanqa_dataset.py
│   ├── test_prepare_data.py
│   ├── test_train.py
│   ├── test_inference.py
│   └── test_sanity_check.py
├── scripts/
│   ├── run_sanity_check.sh
│   └── run_train.sh
├── train.py
├── inference.py
├── sanity_check.py
├── requirements.txt
└── README.md
```

## Test Suite

All tests live in `tests/` and use **pytest**. They load the real VGGT-1B and Qwen2-0.5B models on GPU with session-scoped fixtures (loaded once, shared across all tests) and run forward/backward passes with dummy data. Requires a CUDA GPU.

```bash
pytest tests/ -v
```

| # | Module / File | Purpose | Test File | What the Tests Check |
|---|---|---|---|---|
| 1 | `model/projection.py` | Cross-attention pooling (64 learnable queries) + MLP that maps VGGT tokens (dim 2048) to LLM embedding space (dim 896) | `tests/test_projection.py` | Output shape for varying sequence lengths on GPU, batch independence, gradient flow through queries and MLP, bfloat16 on CUDA |
| 2 | `model/vggt_encoder.py` | Frozen wrapper around VGGT-1B; runs the aggregator and flattens per-view patch tokens to `[B, S*P, 2048]` | `tests/test_vggt_encoder.py` | Loads real VGGT-1B on GPU; all params frozen, correct output shape for 5-D and 4-D inputs, no gradients on output, output on CUDA, token count scales linearly with views |
| 3 | `model/vlm.py` | Main 3D VLM: frozen VGGT encoder → ProjectionModule → Qwen2-0.5B with LoRA; `forward` for training, `generate` for inference | `tests/test_vlm.py` | Loads real ThreeDVLM on GPU; sub-modules present, encoder frozen, projector and LoRA trainable, forward returns finite loss, logits shape correct, backward sends gradients only to projector + LoRA, generate produces decodable text |
| 4 | `data/scanqa_dataset.py` | PyTorch `Dataset` for ScanQA: loads multi-view RGB frames, tokenizes Q→A with prompt-masked labels | `tests/test_scanqa_dataset.py` | Uses real Qwen2-0.5B tokenizer; dataset length after filtering, required keys in `__getitem__`, image shape `[S, 3, 518, 518]`, token/mask/label lengths, prompt masked as -100, padding masked, pixel range [0, 1] |
| 5 | `data/prepare_data.py` | Downloads ScanQA JSON splits from GitHub; walks ScanNet frames directory to build `frame_manifest.json` | `tests/test_prepare_data.py` | Output dir creation, both splits downloaded, existing files skipped, manifest built with correct scene counts, empty manifest for missing dir, non-image files ignored, URL dict keys present |
| 6 | `train.py` | Distributed training with Accelerate: builds `ThreeDVLM`, AdamW + cosine schedule, epoch checkpointing | `tests/test_train.py` | `set_seed` produces reproducible Python/torch/CUDA random values, `load_config` reads YAML correctly, real `train_config.yaml` has all required top-level keys and fields |
| 7 | `inference.py` | CLI for single-question inference and ScanQA validation evaluation (Exact Match / Relaxed Match metrics) | `tests/test_inference.py` | `load_images` returns correct shape, pads when fewer images, pixel range [0, 1], raises on empty dir, handles PNG; `load_model` saves and reloads real projector + LoRA weights, reloaded model generates on GPU |
| 8 | `sanity_check.py` | End-to-end sanity test with `DummyVGGTEncoder`: forward/backward, gradient flow only to projector + LoRA, encoder and base LLM frozen | `tests/test_sanity_check.py` | Loads real Qwen2-0.5B on GPU; `DummyVGGTEncoder` output shape, dtype, frozen params, GPU output; `SanityVLM` forward produces finite loss, backward succeeds, only projector + LoRA get gradients, base LLM stays frozen |

Multi-view Images [B, 4, 3, 518, 518]
        │
        ▼
┌─────────────────────────────────────────────────┐
│  VGGT-1B Encoder (Frozen, ~1B params)           │
│  DINOv2 ViT-L patch embed                       │
│  → 24 alternating attention blocks               │
│    (frame attn ↔ global attn)                    │
│  → Last-layer aggregated tokens [B, S*1374, 2048]│
└─────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────┐
│  Projection Module (Trainable, ~18M params)     │
│  64 learnable queries                            │
│  → Cross-Attention over S*1374 visual tokens     │
│  → Residual + LayerNorm                          │
│  → MLP: 2048 → 896 → GELU → 896                 │
│  → LayerNorm                                     │
│  → visual_tokens [B, 64, 896]                    │
└─────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────┐
│  LLM Embedding Space (dim 896)                  │
│                                                  │
│  [visual_tokens]  +  [text_tokens]               │
│   [B, 64, 896]       [B, seq_len, 896]           │
│        │                    │                    │
│        └────── concat ──────┘                    │
│                   │                              │
│                   ▼                              │
│        [B, 64+seq_len, 896]                      │
└─────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────┐
│  Qwen2-0.5B (LoRA on q_proj + v_proj, ~2.6M)   │
│  24 transformer layers                           │
│  → Causal LM head                                │
│  → Loss only on answer tokens (prompt masked)    │
└─────────────────────────────────────────────────┘
        │
        ▼
   Generated Answer

   -----------------------------------------------------
   Multi-view Images ──→ VGGT-1B (frozen) ──→ 3D-aware tokens [B, S*1374, 2048]
                                                    │
                                          Cross-Attn Pooling (64 queries)
                                                    │
                                            MLP: 2048 → 896
                                                    │
                                        visual_tokens [B, 64, 896]
                                                    │
                      [visual_tokens] + [text_tokens] ──→ Qwen2-0.5B (LoRA) ──→ Answer

-------------------------------
Images ──→  [1] test_vggt_encoder     ← encoder layer
               │
               ▼
            [2] test_projection        ← projector layer
               │
               ├── [3] test_scanqa_dataset  ← text input side
               │
               ▼
            [4] test_vlm               ← full concat + LLM forward
               │
               ▼
            [5] test_sanity_check      ← gradient flow validation
               │
               ▼
            [6] test_train             ← training loop
            [6] test_inference         ← checkpoint load + generate
               │
            [7] test_prepare_data      ← data utility (independent)

## Data Flow: End-to-End Pipeline Walkthrough

### Input

Each training sample from `ScanQADataset` produces four things:
- **images**: 4 RGB frames from one ScanNet scene, resized to 518x518 → tensor `[B, 4, 3, 518, 518]`
- **input_ids**: the tokenized text `"Question: What color is the wall?\nAnswer: white<eos>"` → `[B, seq_len]`
- **attention_mask**: 1s for real tokens, 0s for padding → `[B, seq_len]`
- **labels**: a copy of input_ids but with the prompt portion and padding set to -100 (so loss is only computed on the answer) → `[B, seq_len]`

---

### Box 1 — VGGT-1B Encoder (FROZEN, ~1B params)

**File**: `model/vggt_encoder.py` → `VGGTEncoder`

The 4 multi-view images enter here. VGGT is a DINOv2 ViT-L backbone followed by 24 alternating attention blocks (frame attention and global attention). It produces 3D-geometry-aware tokens that understand spatial relationships across views.

- Input: `[B, 4, 3, 518, 518]`
- Each 518x518 image is split into 14x14 patches (37x37 = 1369 patches + 5 special tokens = 1374 per view)
- The aggregator fuses frame-level and global-level features, outputting both concatenated (1024 + 1024 = 2048 dim)
- Output: `[B, 4*1374, 2048]` = `[B, 5496, 2048]`

**Status**: Completely frozen. All `requires_grad = False`. Runs under `@torch.no_grad()`. Weights never change during training. It's a feature extractor only.

---

### Box 2 — Projection Module (TRAINABLE, ~18M params)

**File**: `model/projection.py` → `ProjectionModule`

The problem: 5496 tokens is way too many to feed into an LLM. This module compresses them to a fixed 64 tokens using learned cross-attention.

1. **64 learnable query tokens** (randomly initialized, shape `[1, 64, 2048]`) are broadcast across the batch
2. **Cross-attention**: the 64 queries attend over all 5496 visual tokens. Each query "picks out" the visual information it needs. `Q = queries, K = V = visual_tokens`
3. **Residual + LayerNorm**: pooled output + original queries, then normalized
4. **MLP**: Linear(2048 → 896) → GELU → Linear(896 → 896) — projects from VGGT's dimension into Qwen2's embedding dimension
5. **LayerNorm**: final normalization

- Input: `[B, 5496, 2048]`
- Output: `[B, 64, 896]` — 64 visual tokens in the LLM's language

**Status**: Fully trainable. This is the bridge being learned from scratch.

---

### Box 3 — Concatenation in LLM Embedding Space

**File**: `model/vlm.py` → `ThreeDVLM.forward()`, lines 95-109

Two streams meet here:

1. **Visual tokens** from the projector: `[B, 64, 896]`
2. **Text embeddings** from Qwen2's embedding layer applied to `input_ids`: `[B, seq_len, 896]`

They're concatenated along the sequence dimension:
- `combined_embeds = [visual_tokens | text_embeds]` → `[B, 64 + seq_len, 896]`
- `combined_mask = [ones for 64 visual | original attention_mask]`
- `combined_labels = [-100 for 64 visual | original labels]` — visual positions are never supervised

This means the LLM "sees" 64 visual tokens followed by the text. It can attend to visual information when generating the answer.

---

### Box 4 — Qwen2-0.5B with LoRA (BASE FROZEN, LoRA TRAINABLE ~2.6M params)

**File**: `model/vlm.py` → the `self.llm` after `get_peft_model()`

The combined `[B, 64+seq_len, 896]` embedding sequence enters Qwen2's 24 transformer layers. LoRA adapters are injected into every `q_proj` and `v_proj` weight matrix (rank 16, so each adapter is a pair of small matrices).

- The **base Qwen2 weights** (~494M params) are frozen — they never change
- The **LoRA adapter weights** (~2.6M params) are trainable — they learn to steer the LLM's attention to use the visual tokens
- The **causal LM head** predicts the next token at each position
- **Loss** is cross-entropy, but only computed on positions where `labels != -100`, which is only the answer tokens (not the question prompt, not the visual token positions, not padding)

---

### Output

- **During training**: `outputs.loss` — a scalar. Backprop flows through the LLM (updating only LoRA weights), through the concatenation, through the projection module (updating all its weights), but stops at the VGGT encoder (frozen, no grad).
- **During inference** (`generate`): the LLM autoregressively generates token IDs, decoded into text like `"white"`.

---

### Summary: What's Trained vs Frozen

| Component | Params | Trainable? | Diagram Box |
|---|---|---|---|
| VGGT-1B encoder | ~1,000M | **Frozen** | Box 1 |
| Projection module (queries + cross-attn + MLP) | ~18M | **Trained** | Box 2 |
| Qwen2-0.5B base weights | ~494M | **Frozen** | Box 4 |
| Qwen2-0.5B LoRA adapters (q_proj + v_proj) | ~2.6M | **Trained** | Box 4 |
| **Total** | **~1,515M** | **20.6M trained (1.2%)** | |

The training signal is: "given these 4 views of a room and this question, predict this answer." Gradients flow backward from the answer loss through the LLM's LoRA weights and through the projection module, teaching the system to (a) compress the right visual information into 64 tokens and (b) attend to those tokens when answering.