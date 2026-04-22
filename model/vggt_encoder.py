import torch
import torch.nn as nn
from vggt.models.vggt import VGGT


class VGGTEncoder(nn.Module):
    """
    Frozen VGGT-1B wrapper that extracts 3D-geometry-aware visual tokens.

    Runs only the aggregator (no prediction heads) to produce concatenated
    frame+global attention features from the last transformer block.

    Output shape: [B, S*P, 2*embed_dim] = [B, S*P, 2048]
    where S = number of views, P = num_patches + 5 special tokens (1 camera + 4 register).
    """

    EMBED_DIM = 1024
    OUTPUT_DIM = 2 * EMBED_DIM  # 2048

    def __init__(self, model_id: str = "facebook/VGGT-1B", dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.model = VGGT.from_pretrained(model_id)
        self.model.to(dtype)
        for param in self.model.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: [B, S, 3, H, W] in range [0, 1], at 518x518 resolution.

        Returns:
            Tensor of shape [B, S*P, 2048] — last-layer aggregated tokens.
        """
        if images.dim() == 4:
            images = images.unsqueeze(0)

        images = images.to(dtype=next(self.model.parameters()).dtype)

        B, S, C, H, W = images.shape
        aggregated_tokens_list, _patch_start_idx = self.model.aggregator(images)

        # Last element has the richest features (final transformer block).
        # Shape: [B, S, P, 2*embed_dim]
        last_layer_tokens = aggregated_tokens_list[-1]

        # Flatten views and patches into a single sequence: [B, S*P, 2048]
        last_layer_tokens = last_layer_tokens.view(B, S * last_layer_tokens.shape[2], -1)
        return last_layer_tokens
