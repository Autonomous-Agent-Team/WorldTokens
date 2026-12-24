"""Client-side policy wrapper translating LIBERO observations to World Tokens WebSocket requests."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2 as cv
import numpy as np

from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy
from starVLA.model.tools import read_mode_config


class M1Inference:
    """Queries a World Tokens WebSocket server and un-normalizes 8-step action chunks."""

    def __init__(
        self,
        policy_ckpt_path: str,
        unnorm_key: Optional[str] = None,
        image_size: Optional[List[int]] = None,
        host: str = "127.0.0.1",
        port: int = 10093,
    ) -> None:
        self.client = WebsocketClientPolicy(host=host, port=port)
        self.unnorm_key = unnorm_key
        self.image_size: Tuple[int, int] = tuple(image_size or [224, 224])  # type: ignore[assignment]
        self.task_description: Optional[str] = None
        self.raw_actions: Optional[np.ndarray] = None

        model_config, norm_stats = read_mode_config(policy_ckpt_path)
        resolved_key = self._check_unnorm_key(norm_stats, self.unnorm_key)
        self.action_norm_stats = norm_stats[resolved_key]["action"]
        self.action_chunk_size = int(model_config["framework"]["action_model"]["future_action_window_size"]) + 1

    def reset(self, task_description: str) -> None:
        self.task_description = task_description
        self.raw_actions = None

    def close(self) -> None:
        self.client.close()

    def step(
        self,
        images: List[np.ndarray],
        task_description: Optional[str] = None,
        state: Optional[np.ndarray] = None,
        step: int = 0,
        episode_seed: Optional[int] = None,
    ) -> Dict[str, object]:
        if task_description is not None and task_description != self.task_description:
            self.reset(task_description)

        if step % self.action_chunk_size == 0 or self.raw_actions is None:
            resized = [cv.resize(img, self.image_size, interpolation=cv.INTER_AREA) for img in images]
            vla_input: Dict[str, object] = {
                "batch_images": [resized],
                "instructions": [self.task_description],
            }
            if state is not None:
                vla_input["state"] = [state]
            if episode_seed is not None:
                chunk_idx = step // self.action_chunk_size
                vla_input["seed"] = episode_seed + chunk_idx

            response = self.client.infer(vla_input)
            normalized_actions = response["data"]["normalized_actions"][0]
            self.raw_actions = self.unnormalize_actions(
                normalized_actions=normalized_actions,
                action_norm_stats=self.action_norm_stats,
            )

        current = self.raw_actions[step % self.action_chunk_size][None]
        raw_action = {
            "world_vector": np.array(current[0, :3]),
            "rotation_delta": np.array(current[0, 3:6]),
            "open_gripper": np.array(current[0, 6:7]),
        }
        return {"raw_action": raw_action, "raw_actions": current[:7]}

    @staticmethod
    def unnormalize_actions(normalized_actions: np.ndarray, action_norm_stats: Dict[str, np.ndarray]) -> np.ndarray:
        mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["min"], dtype=bool))
        action_high = np.array(action_norm_stats["max"])
        action_low = np.array(action_norm_stats["min"])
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
            raise KeyError(f"`unnorm_key={unnorm_key}` not found in {list(norm_stats.keys())}.")
        return unnorm_key
