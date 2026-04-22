import torch
import torch.nn as nn


class ProjectionModule(nn.Module):
    """
    Maps variable-length VGGT visual tokens to a fixed number of tokens
    in the LLM embedding space.

    1. Cross-attention: 64 learnable queries attend over VGGT tokens (dim 2048)
    2. MLP projection: 2048 -> llm_dim (896 for Qwen2-0.5B)
    """

    def __init__(
        self,
        vggt_dim: int = 2048,
        llm_dim: int = 896,
        num_query_tokens: int = 64,
        num_heads: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_query_tokens = num_query_tokens

        self.query_tokens = nn.Parameter(torch.randn(1, num_query_tokens, vggt_dim) * 0.02)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=vggt_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_attn_ln = nn.LayerNorm(vggt_dim)

        self.proj = nn.Sequential(
            nn.Linear(vggt_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )
        self.proj_ln = nn.LayerNorm(llm_dim)

    def forward(self, visual_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            visual_tokens: [B, N, 2048] from VGGTEncoder (N = S*P, variable length)

        Returns:
            [B, num_query_tokens, llm_dim] — fixed-length visual tokens for the LLM.
        """
        B = visual_tokens.shape[0]
        queries = self.query_tokens.expand(B, -1, -1)

        pooled, _ = self.cross_attn(queries, visual_tokens, visual_tokens)
        pooled = self.cross_attn_ln(pooled + queries)

        projected = self.proj(pooled)
        projected = self.proj_ln(projected)
        return projected
