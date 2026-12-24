"""World Tokens inference policy.

A World Adapter maps Qwen3-VL hidden states into K world tokens, which serve as
the action head's *sole* visual-language context. At deployment the training-only
future-video denoiser is omitted, leaving only the VLM, the World Adapter, and
the flow-matching DiT-B action head.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from deployment.model_server.tools.image_tools import to_pil_preserve
from starVLA.model.framework.base_framework import baseframework
from starVLA.model.modules.action_head import FlowMatchingActionHead
from starVLA.model.modules.vlm import Qwen3VL
from starVLA.model.modules.world_adapter import WorldAdapter
from starVLA.model.tools import FRAMEWORK_REGISTRY
from starVLA.utils import resize_images

logger = logging.getLogger(__name__)

# Training-only submodules omitted from the deployed graph. Stripped release
# checkpoints already omit these keys; dropping them here preserves backward
# compatibility with raw unstripped training checkpoints.
_TRAINING_ONLY_PREFIXES = (
    "world_model_bridge.backend.",
    "world_model_bridge.planning_ae_",
    "world_model_bridge.planning_adapter.",
)


@FRAMEWORK_REGISTRY.register("WorldTokens")
@FRAMEWORK_REGISTRY.register("QwenGR00T")  # Original LIBERO checkpoint config.
class WorldTokens(baseframework):
    """Vision-language-action policy conditioned exclusively on world tokens."""

    def __init__(
        self,
        config: Optional[dict] = None,
        deploy: bool = True,
        **kwargs,
    ) -> None:
        super().__init__()
        del kwargs

        self.config = config
        self.deploy = bool(deploy)

        # Keep the module attribute names used by the released state_dict.
        self.qwen_vl_interface = Qwen3VL(config=self.config)
        hidden_size = self.qwen_vl_interface.model.config.hidden_size
        self.config.framework.action_model.diffusion_model_cfg.cross_attention_dim = hidden_size

        self.action_model = FlowMatchingActionHead(full_config=self.config)

        self.future_action_window_size = config.framework.action_model.future_action_window_size
        self.past_action_window_size = config.framework.action_model.past_action_window_size
        self.chunk_len = self.past_action_window_size + 1 + self.future_action_window_size

        wm_cfg = getattr(config.framework, "world_model", None)
        if wm_cfg is None:
            raise ValueError("Missing `framework.world_model` configuration block.")
        self.world_model_bridge = WorldAdapter(
            cfg=wm_cfg,
            hidden_size=hidden_size,
            deploy=True,
        )

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Load deployed policy parameters while ignoring any training-only keys."""
        dropped_keys = [k for k in state_dict if k.startswith(_TRAINING_ONLY_PREFIXES)]
        if dropped_keys:
            drop_set = set(dropped_keys)
            metadata = getattr(state_dict, "_metadata", None)
            state_dict = OrderedDict((k, v) for k, v in state_dict.items() if k not in drop_set)
            if metadata is not None:
                state_dict._metadata = metadata
            logger.info("Ignored %d training-only video-branch parameters during checkpoint load.", len(dropped_keys))

        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _encode_qwen(
        self,
        batch_images: List[List[Image.Image]],
        instructions: List[str],
    ):
        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_images, instructions=instructions)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            last_hidden = qwenvl_outputs.hidden_states[-1]
        return qwen_inputs, last_hidden, qwen_inputs.get("attention_mask")

    def _get_world_tokens(
        self,
        last_hidden: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        world_tokens = self.world_model_bridge.get_context_tokens(
            encoder_hidden=last_hidden,
            attention_mask=attention_mask,
        )
        return world_tokens.to(last_hidden.dtype)

    @torch.inference_mode()
    def predict_action(
        self,
        batch_images: Optional[List[List[Image.Image]]] = None,
        instructions: Optional[List[str]] = None,
        examples: Optional[List[dict]] = None,
        state: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, np.ndarray]:
        del kwargs
        if examples is None and instructions is None and isinstance(batch_images, list):
            if batch_images and all(isinstance(item, dict) for item in batch_images):
                examples = batch_images
                batch_images = None
        if examples is not None:
            if not isinstance(examples, list):
                examples = [examples]
            batch_images = [to_pil_preserve(example["image"]) for example in examples]
            instructions = [example.get("lang", example.get("language", "")) for example in examples]
            if state is None:
                example_states = [example.get("state") for example in examples]
                if example_states and all(item is not None for item in example_states):
                    state = np.array(example_states)
        else:
            if batch_images is None or instructions is None:
                raise ValueError("`predict_action` requires either `examples` or both `batch_images` and `instructions`.")
            batch_images = to_pil_preserve(batch_images)

        train_obs_image_size = getattr(self.config.datasets.vla_data, "image_size", None)
        if train_obs_image_size:
            if isinstance(train_obs_image_size, (int, str)):
                size = int(train_obs_image_size)
                train_obs_image_size = (size, size)
            elif len(train_obs_image_size) == 3:
                train_obs_image_size = tuple(train_obs_image_size[-2:])
            batch_images = resize_images(batch_images, target_size=train_obs_image_size)

        _, last_hidden, attention_mask = self._encode_qwen(batch_images, instructions)
        world_tokens = self._get_world_tokens(last_hidden=last_hidden, attention_mask=attention_mask)

        state_tensor = (
            torch.from_numpy(np.array(state)).to(last_hidden.device, dtype=last_hidden.dtype)
            if state is not None
            else None
        )
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        with torch.autocast("cuda", dtype=torch.float32):
            pred_actions = self.action_model.predict_action(
                world_tokens,
                state_tensor,
            )

        return {"normalized_actions": pred_actions.detach().float().cpu().numpy()}
