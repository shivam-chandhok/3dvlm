import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import get_peft_model, LoraConfig

from .vggt_encoder import VGGTEncoder
from .projection import ProjectionModule


class ThreeDVLM(nn.Module):
    """
    3D Vision-Language Model: frozen VGGT-1B encoder + learnable projection + Qwen2-0.5B with LoRA.
    """

    def __init__(
        self,
        llm_name: str = "Qwen/Qwen2-0.5B",
        vggt_model_id: str = "facebook/VGGT-1B",
        num_visual_tokens: int = 64,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_target_modules: list[str] | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.dtype = dtype

        # --- Visual encoder (frozen) ---
        self.visual_encoder = VGGTEncoder(model_id=vggt_model_id, dtype=dtype)

        # --- LLM ---
        self.tokenizer = AutoTokenizer.from_pretrained(llm_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.llm = AutoModelForCausalLM.from_pretrained(
            llm_name,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        llm_dim = self.llm.config.hidden_size  # 896 for Qwen2-0.5B

        # --- LoRA ---
        if lora_target_modules is None:
            lora_target_modules = ["q_proj", "v_proj"]
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=lora_target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.llm = get_peft_model(self.llm, lora_config)

        # --- Projection module (trainable) ---
        self.projector = ProjectionModule(
            vggt_dim=VGGTEncoder.OUTPUT_DIM,
            llm_dim=llm_dim,
            num_query_tokens=num_visual_tokens,
        ).to(dtype)

        self.num_visual_tokens = num_visual_tokens

    def get_trainable_params(self):
        """Return only the parameters that require gradients."""
        return [p for p in self.parameters() if p.requires_grad]

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ):
        """
        Args:
            images:         [B, S, 3, H, W] multi-view images in [0, 1]
            input_ids:      [B, seq_len] tokenized text
            attention_mask: [B, seq_len]
            labels:         [B, seq_len] with -100 for masked positions

        Returns:
            CausalLMOutputWithPast with .loss (if labels given) and .logits
        """
        B = images.shape[0]
        device = images.device

        # 1. Extract 3D-aware visual features
        visual_features = self.visual_encoder(images)           # [B, S*P, 2048]
        visual_tokens = self.projector(visual_features.to(self.dtype))  # [B, num_vis, 896]

        # 2. Get text embeddings
        text_embeds = self.llm.get_input_embeddings()(input_ids)  # [B, seq_len, 896]

        # 3. Concatenate [visual_tokens, text_embeds] along sequence dim
        combined_embeds = torch.cat([visual_tokens, text_embeds], dim=1)

        # 4. Extend attention mask
        vis_mask = torch.ones(B, self.num_visual_tokens, dtype=attention_mask.dtype, device=device)
        combined_mask = torch.cat([vis_mask, attention_mask], dim=1)

        # 5. Extend labels: -100 for visual token positions (no loss there)
        if labels is not None:
            vis_labels = torch.full(
                (B, self.num_visual_tokens), fill_value=-100, dtype=labels.dtype, device=device
            )
            combined_labels = torch.cat([vis_labels, labels], dim=1)
        else:
            combined_labels = None

        # 6. Forward through LLM
        outputs = self.llm(
            inputs_embeds=combined_embeds,
            attention_mask=combined_mask,
            labels=combined_labels,
        )
        return outputs

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        max_new_tokens: int = 128,
        **generate_kwargs,
    ) -> torch.Tensor:
        """Autoregressive generation for inference."""
        B = images.shape[0]
        device = images.device

        visual_features = self.visual_encoder(images)
        visual_tokens = self.projector(visual_features.to(self.dtype))

        text_embeds = self.llm.get_input_embeddings()(input_ids)
        combined_embeds = torch.cat([visual_tokens, text_embeds], dim=1)

        vis_mask = torch.ones(B, self.num_visual_tokens, dtype=attention_mask.dtype, device=device)
        combined_mask = torch.cat([vis_mask, attention_mask], dim=1)

        generated_ids = self.llm.generate(
            inputs_embeds=combined_embeds,
            attention_mask=combined_mask,
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            **generate_kwargs,
        )
        return generated_ids
