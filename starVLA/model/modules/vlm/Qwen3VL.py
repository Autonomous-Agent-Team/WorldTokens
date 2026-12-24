"""Qwen3-VL backbone wrapper for World Tokens."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration
from transformers.modeling_outputs import CausalLMOutputWithPast

logger = logging.getLogger(__name__)


def _resolve_vlm_source(config) -> str:
    """Resolve the path or HuggingFace repo ID providing Qwen3-VL config & processor.

    Priority:
      1. ``QWEN3_VL_PATH`` environment variable (explicit override)
      2. ``<checkpoint_run_dir>/processor`` bundled inside the checkpoint directory
         (enables 100% self-contained offline loading without downloading Qwen3-VL separately)
      3. ``config.framework.qwenvl.base_vlm`` (defaults to ``Qwen/Qwen3-VL-2B-Instruct``)
    """
    env_override = os.environ.get("QWEN3_VL_PATH", "").strip()
    if env_override:
        return env_override

    qwenvl_cfg = config.framework.get("qwenvl", {})
    configured = str(qwenvl_cfg.get("base_vlm", "Qwen/Qwen3-VL-2B-Instruct"))

    run_dir = getattr(config, "_checkpoint_run_dir", None)
    if run_dir:
        bundled = Path(run_dir) / "processor"
        # Use bundled processor unless the user explicitly passed a valid custom path.
        if bundled.is_dir() and (configured == "Qwen/Qwen3-VL-2B-Instruct" or not Path(configured).exists()):
            return str(bundled)

    return configured


class Qwen3VL(nn.Module):
    """Lightweight Qwen3-VL wrapper handling multimodal tokenization and forward pass."""

    def __init__(self, config: Optional[dict] = None, **kwargs) -> None:
        super().__init__()
        del kwargs

        qwenvl_cfg = config.framework.get("qwenvl", {})
        attn_impl = str(qwenvl_cfg.get("attn_implementation", "flash_attention_2"))
        model_source = _resolve_vlm_source(config)
        load_from_ckpt = bool(getattr(config, "_load_from_checkpoint", False))

        if load_from_ckpt:
            # All VLM weights are stored inside the World Tokens checkpoint itself, so we
            # instantiate directly from config in bfloat16 on CPU instead of reading 4.3 GB
            # of pretrained Qwen3-VL base weights onto cuda:0 and overwriting them.
            vlm_config = AutoConfig.from_pretrained(model_source)
            vlm_config.torch_dtype = torch.bfloat16
            model = Qwen3VLForConditionalGeneration._from_config(
                vlm_config,
                attn_implementation=attn_impl,
                dtype=torch.bfloat16,
            )
        else:
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_source,
                attn_implementation=attn_impl,
                dtype=torch.bfloat16,
            )

        processor = AutoProcessor.from_pretrained(model_source)
        processor.tokenizer.padding_side = "left"

        self.model = model
        self.processor = processor
        self.config = config
        self.model.config.hidden_size = self.model.config.text_config.hidden_size

    def forward(self, **kwargs) -> CausalLMOutputWithPast:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.model(**kwargs)

    def build_qwenvl_inputs(
        self,
        images: List[List],
        instructions: List[str],
        prompt_replace_dict: Optional[Dict[str, str]] = None,
        prompt_template: Optional[str] = None,
    ):
        """Format multimodal chat inputs using the Qwen3-VL processor."""
        if len(images) != len(instructions):
            raise ValueError(f"Mismatched batch sizes: {len(images)} image sets vs {len(instructions)} instructions.")

        vla_data_cfg = getattr(getattr(self.config, "datasets", None), "vla_data", {}) or {}
        cot_prompt = vla_data_cfg.get("CoT_prompt") if hasattr(vla_data_cfg, "get") else getattr(vla_data_cfg, "CoT_prompt", None)

        messages = []
        for imgs, instruction in zip(images, instructions):
            content = [{"type": "image", "image": img} for img in imgs]
            template = prompt_template if prompt_template is not None else cot_prompt
            if template:
                prompt = template.replace("{instruction}", instruction)
                if prompt_replace_dict:
                    for k, v in prompt_replace_dict.items():
                        prompt = prompt.replace(k, v)
            else:
                prompt = instruction

            content.append({"type": "text", "text": prompt})
            messages.append([{"role": "user", "content": content}])

        batch_inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            padding=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        return batch_inputs.to(self.model.device)
