#!/usr/bin/env python3
"""Validate a self-contained World Tokens release on CPU without allocating model weights."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from omegaconf import OmegaConf

from starVLA.model.tools import check_processor_files, resolve_checkpoint_layout


def check_statistics(path: Path, action_dim: int) -> None:
    stats = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(stats, dict) or not stats:
        raise ValueError(f"{path}: expected a nonempty dataset mapping")
    for dataset, data in stats.items():
        action = data.get("action") if isinstance(data, dict) else None
        if not isinstance(action, dict):
            raise ValueError(f"{path}: missing {dataset}.action statistics")
        for key in ("min", "max", "q01", "q99", "mean", "std", "mask"):
            values = action.get(key)
            field = f"{path}: {dataset}.action.{key}"
            if not isinstance(values, list) or len(values) != action_dim:
                raise ValueError(f"{field} must contain {action_dim} entries")
            if key == "mask":
                if not all(isinstance(v, bool) for v in values):
                    raise ValueError(f"{field} must contain booleans")
            elif not all(type(v) in (int, float) and math.isfinite(v) for v in values):
                raise ValueError(f"{field} must contain finite numbers")
        for low, high in (("min", "max"), ("q01", "q99")):
            if any(a > b for a, b in zip(action[low], action[high])):
                raise ValueError(f"{path}: {dataset}.action.{low} exceeds {high}")


def validate(checkpoint: str) -> None:
    ckpt_pt, run_dir, config_yaml, stats_json = resolve_checkpoint_layout(checkpoint)
    cfg = OmegaConf.load(config_yaml)
    processor = run_dir / "processor"
    check_processor_files(processor)
    check_statistics(stats_json, cfg.framework.action_model.action_dim)

    from starVLA.model.framework import build_framework

    # Build only the expected shapes; this CPU check never runs attention or a forward pass.
    cfg._load_from_checkpoint = True
    cfg.framework.qwenvl.attn_implementation = "eager"
    configured_dim = cfg.framework.action_model.diffusion_model_cfg.cross_attention_dim
    with patch.dict(os.environ, QWEN3_VL_PATH=str(processor.resolve())), torch.device("meta"):
        model = build_framework(cfg=cfg, deploy=True)
    hidden_size = model.qwen_vl_interface.model.config.hidden_size
    if configured_dim != hidden_size:
        raise ValueError(f"cross_attention_dim={configured_dim} does not match Qwen3-VL hidden_size={hidden_size}")

    state_dict = torch.load(ckpt_pt, map_location="meta", weights_only=True, mmap=True)
    model.load_state_dict(state_dict, strict=True)
    print(f"Checkpoint: {ckpt_pt} ({ckpt_pt.stat().st_size / 1e9:.3f} GB)")
    print(f"Config:     {config_yaml}")
    print(f"Norm stats: {stats_json}")
    print(f"Processor:  {processor}")
    for prefix, count in sorted(Counter(k.split('.')[0] for k in state_dict).items()):
        print(f"  {prefix:<24s} {count:4d} tensors")


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a World Tokens release checkpoint on CPU.")
    parser.add_argument("checkpoint", help="Path to checkpoint `.pt` file or checkpoint directory.")
    args = parser.parse_args()
    try:
        validate(args.checkpoint)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print("OK: Checkpoint passed all structural and shape checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
