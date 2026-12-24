"""World Adapter (deployed inference graph): maps VLM hidden states to K world tokens.

During training, the K world tokens simultaneously serve as (i) the sole context
of the action head and (ii) the conditioning of a future-video denoiser. At
deployment, the entire video branch is removed: only the learnable queries
(``query_tokens``) and the 12-layer cross-/self-attention ``QueryStack`` remain.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Optional

import torch
import torch.nn as nn


def _resolve_precision_dtype(value: Optional[object]) -> torch.dtype:
    if isinstance(value, torch.dtype):
        return value
    if value is None:
        return torch.float32
    value_str = str(value).lower()
    if value_str in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if value_str in {"fp16", "float16", "half"}:
        return torch.float16
    return torch.float32


def _cfg_get(obj, key: str, default):
    if obj is None:
        return default
    if hasattr(obj, "get"):
        return obj.get(key, default)
    return getattr(obj, key, default)


class QueryFFNBlock(nn.Module):
    """Feed-forward block interleaved between the World Adapter's attention layers."""

    def __init__(self, hidden_size: int, inner_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, inner_dim)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(inner_dim, hidden_size)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        hidden = self.norm(state)
        hidden = self.fc1(hidden)
        hidden = self.activation(hidden)
        hidden = self.fc2(hidden)
        return state + hidden


class QueryStack(nn.Module):
    """L-layer cross-attention + self-attention + FFN stack forming the World Adapter."""

    def __init__(
        self,
        hidden_size: int,
        num_layers: int = 12,
        num_heads: int = 8,
        ffn_inner_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.num_layers = max(1, int(num_layers))

        self.cross_attn_first = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            batch_first=True,
        )
        self.cross_attn_extra = nn.ModuleList(
            nn.MultiheadAttention(
                embed_dim=hidden_size,
                num_heads=num_heads,
                batch_first=True,
            )
            for _ in range(max(0, self.num_layers - 1))
        )
        self.self_attn_layers = nn.ModuleList(
            nn.MultiheadAttention(
                embed_dim=hidden_size,
                num_heads=num_heads,
                batch_first=True,
            )
            for _ in range(self.num_layers)
        )
        self.q_norms = nn.ModuleList(nn.LayerNorm(hidden_size) for _ in range(self.num_layers))
        self.kv_norms = nn.ModuleList(nn.LayerNorm(hidden_size) for _ in range(self.num_layers))
        self.ffn_layers = (
            nn.ModuleList(
                QueryFFNBlock(hidden_size=hidden_size, inner_dim=int(ffn_inner_dim))
                for _ in range(self.num_layers)
            )
            if ffn_inner_dim is not None and int(ffn_inner_dim) > 0
            else None
        )

    def forward(
        self,
        query_tokens: torch.Tensor,
        encoder_hidden: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        disable_autocast = query_tokens.device.type == "cuda" and torch.cuda.is_available()
        autocast_ctx = torch.amp.autocast("cuda", enabled=False) if disable_autocast else nullcontext()

        with autocast_ctx:
            key_padding_mask = None
            if attention_mask is not None:
                key_padding_mask = ~attention_mask.to(torch.bool)

            state = query_tokens
            for layer_idx in range(self.num_layers):
                cross_layer = self.cross_attn_first if layer_idx == 0 else self.cross_attn_extra[layer_idx - 1]
                q_norm = self.q_norms[layer_idx](state)
                kv_norm = self.kv_norms[layer_idx](encoder_hidden)
                cross_out, _ = cross_layer(
                    q_norm,
                    kv_norm,
                    kv_norm,
                    key_padding_mask=key_padding_mask,
                )
                state = state + cross_out

                self_layer = self.self_attn_layers[layer_idx]
                self_in = self.q_norms[layer_idx](state)
                self_out, _ = self_layer(self_in, self_in, self_in)
                state = state + self_out
                if self.ffn_layers is not None:
                    state = self.ffn_layers[layer_idx](state)
        return state


class WorldAdapter(nn.Module):
    """Map learnable queries (``query_tokens``) and VLM features to observation-specific world tokens."""

    def __init__(
        self,
        cfg,
        hidden_size: int,
        deploy: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.hidden_size = hidden_size
        self.deploy = bool(deploy)

        query_cfg = getattr(cfg, "query", cfg)
        self.num_queries = int(_cfg_get(query_cfg, "num_queries", 256))
        self.num_query_layers = int(_cfg_get(query_cfg, "num_query_layers", 12))
        self.num_attn_heads = int(_cfg_get(query_cfg, "num_attn_heads", 8))
        self.query_dtype = _resolve_precision_dtype(_cfg_get(query_cfg, "precision", "bf16"))

        query_ffn_cfg = _cfg_get(query_cfg, "ffn", None)
        self.query_ffn_inner_dim = (
            int(_cfg_get(query_ffn_cfg, "inner_dim", hidden_size))
            if bool(_cfg_get(query_ffn_cfg, "enabled", False))
            else None
        )

        self.query_tokens = nn.Parameter(torch.randn(self.num_queries, hidden_size, dtype=self.query_dtype))
        self.query_stack = QueryStack(
            hidden_size=hidden_size,
            num_layers=self.num_query_layers,
            num_heads=self.num_attn_heads,
            ffn_inner_dim=self.query_ffn_inner_dim,
        ).to(dtype=self.query_dtype)

    def build_query_tokens(
        self,
        batch_size: int,
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        query_dtype = self.query_dtype if dtype is None else dtype
        return self.query_tokens.unsqueeze(0).expand(batch_size, -1, -1).to(device=device, dtype=query_dtype)

    def get_context_tokens(
        self,
        encoder_hidden: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Transform VLM hidden states into K world tokens."""
        queries = self.build_query_tokens(
            batch_size=encoder_hidden.size(0),
            device=encoder_hidden.device,
            dtype=self.query_dtype,
        )
        hidden = encoder_hidden.to(device=encoder_hidden.device, dtype=self.query_dtype)
        return self.query_stack(queries, hidden, attention_mask)
