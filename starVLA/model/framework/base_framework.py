"""Base class for World Tokens policy frameworks."""

from __future__ import annotations

import logging
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from starVLA.model.tools import read_mode_config, resolve_checkpoint_layout

logger = logging.getLogger(__name__)


class baseframework(nn.Module):
    """Common checkpoint loading and action un-normalization interface."""

    norm_stats: Dict = {}

    def __init__(self) -> None:
        super().__init__()

    def predict_action(self, **kwargs):
        raise NotImplementedError("Subclasses must implement `predict_action`.")

    @classmethod
    def from_pretrained(
        cls,
        pretrained_checkpoint: str,
        base_vlm: Optional[str] = None,
    ):
        """Load a deployed World Tokens policy (VLM + World Adapter + Action Head).

        Args:
            pretrained_checkpoint: Path to ``<name>.pt`` or its checkpoint directory.
            base_vlm: Optional path or HuggingFace repo ID overriding ``framework.qwenvl.base_vlm``
                for loading the Qwen3-VL processor/config when not bundled with the checkpoint.
        """
        from starVLA.model.framework import build_framework

        checkpoint_pt, run_dir, _, _ = resolve_checkpoint_layout(pretrained_checkpoint)
        model_config, norm_stats = read_mode_config(checkpoint_pt)

        cfg = OmegaConf.create(model_config)
        OmegaConf.set_struct(cfg, False)
        cfg._load_from_checkpoint = True
        cfg._checkpoint_run_dir = str(run_dir)
        if base_vlm:
            cfg.framework.qwenvl.base_vlm = base_vlm

        model = build_framework(cfg=cfg, deploy=True)
        model.norm_stats = norm_stats

        state_dict = torch.load(checkpoint_pt, map_location="cpu", weights_only=True)
        try:
            model.load_state_dict(state_dict, strict=True)
        except RuntimeError:
            model_keys = set(model.state_dict().keys())
            ckpt_keys = set(state_dict.keys())
            missing = sorted(model_keys - ckpt_keys)
            unexpected = sorted(ckpt_keys - model_keys)
            if missing:
                logger.error("Missing keys (%d): %s", len(missing), missing[:20])
            if unexpected:
                logger.error("Unexpected keys (%d): %s", len(unexpected), unexpected[:20])
            raise

        return model

    @staticmethod
    def unnormalize_actions(normalized_actions: np.ndarray, action_norm_stats: Dict[str, np.ndarray]) -> np.ndarray:
        """Map normalized actions in [-1, 1] back to the original control range."""
        low_key = "q01" if "q01" in action_norm_stats else "min"
        high_key = "q99" if "q99" in action_norm_stats else "max"
        mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats[low_key], dtype=bool))
        action_high = np.array(action_norm_stats[high_key])
        action_low = np.array(action_norm_stats[low_key])

        normalized_actions = np.clip(normalized_actions, -1, 1)
        normalized_actions[:, 6] = np.where(normalized_actions[:, 6] < 0.5, 0, 1)
        return np.where(
            mask,
            0.5 * (normalized_actions + 1) * (action_high - action_low) + action_low,
            normalized_actions,
        )

    @staticmethod
    def _check_unnorm_key(norm_stats: Dict, unnorm_key: Optional[str]) -> str:
        if unnorm_key is None:
            if len(norm_stats) != 1:
                raise ValueError(
                    f"Checkpoint stores statistics for multiple datasets {list(norm_stats.keys())}; "
                    "pass `unnorm_key` explicitly."
                )
            unnorm_key = next(iter(norm_stats.keys()))
        if unnorm_key not in norm_stats:
            raise KeyError(f"`unnorm_key={unnorm_key}` not found in dataset statistics {list(norm_stats.keys())}.")
        return unnorm_key

    @classmethod
    def get_action_stats(cls, unnorm_key: Optional[str] = None, norm_stats: Optional[Dict] = None) -> Dict:
        if norm_stats is None:
            norm_stats = cls.norm_stats
        unnorm_key = cls._check_unnorm_key(norm_stats, unnorm_key)
        return norm_stats[unnorm_key]["action"]
