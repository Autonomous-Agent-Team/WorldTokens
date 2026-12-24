#!/usr/bin/env python3
"""Export a clean, self-contained World Tokens inference checkpoint directory.

Strips training-only parameters (Cosmos video denoiser, planning autoencoder, and
video projection adapter), generates a clean inference-only `config.yaml`, copies
`dataset_statistics.json`, and bundles the lightweight Qwen3-VL processor & config
JSON files (~11 MB) so users can run inference offline without downloading a
separate 4.3 GB base Qwen3-VL checkpoint.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from omegaconf import OmegaConf

from starVLA.model.tools import PROCESSOR_FILES, check_processor_files

DEPLOYED_PREFIXES = ("qwen_vl_interface.", "action_model.", "world_model_bridge.")
BRIDGE_DEPLOYED_PREFIXES = ("query_tokens", "query_stack.")
BRIDGE_STRIPPED_PREFIXES = ("backend.", "planning_ae_", "planning_adapter.")


def build_clean_libero_config(src_cfg) -> dict:
    """Extract only the clean configuration fields required by deployed inference."""
    wm_query = src_cfg.framework.world_model.query
    act = src_cfg.framework.action_model
    vla_data = src_cfg.datasets.vla_data

    img_size = vla_data.get("image_size")
    if img_size is None:
        default_res = vla_data.get("default_image_resolution", [3, 224, 224])
        img_size = list(default_res)[-2:]
    else:
        img_size = list(img_size)[-2:]

    return {
        "model_name": "WorldTokens-2B-LIBERO",
        "framework": {
            "name": str(src_cfg.framework.name),
            "qwenvl": {
                "base_vlm": "Qwen/Qwen3-VL-2B-Instruct",
                "attn_implementation": "flash_attention_2",
            },
            "world_model": {
                "query": {
                    "num_queries": int(wm_query.num_queries),
                    "num_query_layers": int(wm_query.num_query_layers),
                    "num_attn_heads": int(wm_query.num_attn_heads),
                    "precision": str(wm_query.precision),
                    "ffn": {
                        "enabled": bool(wm_query.ffn.enabled),
                        "inner_dim": int(wm_query.ffn.inner_dim),
                    },
                }
            },
            "action_model": {
                "action_model_type": str(act.action_model_type),
                "hidden_size": int(act.hidden_size),
                "max_seq_len": int(act.max_seq_len),
                "add_pos_embed": bool(act.add_pos_embed),
                "action_dim": int(act.action_dim),
                "state_dim": int(act.state_dim),
                "action_horizon": int(act.future_action_window_size) + 1,
                "future_action_window_size": int(act.future_action_window_size),
                "past_action_window_size": int(act.past_action_window_size),
                "num_target_vision_tokens": int(act.num_target_vision_tokens),
                "num_timestep_buckets": int(act.num_timestep_buckets),
                "num_inference_timesteps": int(act.num_inference_timesteps),
                "diffusion_model_cfg": OmegaConf.to_container(act.diffusion_model_cfg, resolve=True),
            },
        },
        "datasets": {
            "vla_data": {
                "CoT_prompt": str(vla_data.CoT_prompt),
                "image_size": [int(x) for x in img_size],
            }
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a clean World Tokens release checkpoint.")
    parser.add_argument("--src_ckpt", type=Path, required=True, help="Source training `.pt` checkpoint.")
    parser.add_argument("--out_dir", type=Path, required=True, help="Target release checkpoint directory.")
    parser.add_argument("--ckpt_filename", type=str, default="WorldTokens-2B-LIBERO.pt")
    parser.add_argument(
        "--processor_src",
        type=Path,
        default=None,
        help="Qwen3-VL config and tokenizer folder (default: processor/ beside the source config).",
    )
    args = parser.parse_args()

    src_ckpt = args.src_ckpt.resolve()
    src_run_dir = src_ckpt.parent if (src_ckpt.parent / "config.yaml").is_file() else src_ckpt.parents[1]
    src_cfg_path = src_run_dir / "config.yaml"
    src_stats_path = src_run_dir / "dataset_statistics.json"

    if not src_ckpt.is_file():
        raise FileNotFoundError(f"Source checkpoint not found: {src_ckpt}")
    for path in (src_cfg_path, src_stats_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing source file: {path}")
    processor_src = args.processor_src or src_run_dir / "processor"
    check_processor_files(processor_src)

    print(f"Loading raw checkpoint: {src_ckpt} ({src_ckpt.stat().st_size / 1e9:.3f} GB)")
    raw_sd = torch.load(src_ckpt, map_location="cpu", weights_only=True)

    clean_sd = {}
    stripped_bytes = 0
    kept_bytes = 0
    for key, tensor in raw_sd.items():
        nbytes = tensor.numel() * tensor.element_size()
        if not key.startswith(DEPLOYED_PREFIXES):
            raise ValueError(f"Unexpected top-level key in checkpoint: {key}")
        if key.startswith("world_model_bridge."):
            sub = key[len("world_model_bridge.") :]
            if sub.startswith(BRIDGE_STRIPPED_PREFIXES):
                stripped_bytes += nbytes
                continue
            if not sub.startswith(BRIDGE_DEPLOYED_PREFIXES):
                raise ValueError(f"Unknown world_model_bridge key: {key}")
        clean_sd[key] = tensor
        kept_bytes += nbytes

    out_dir = args.out_dir.resolve()
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    out_ckpt = ckpt_dir / args.ckpt_filename
    torch.save(clean_sd, out_ckpt)
    print(
        f"Saved clean checkpoint: {out_ckpt}\n"
        f"  Kept:     {len(clean_sd):4d} tensors ({kept_bytes / 1e9:.3f} GB)\n"
        f"  Stripped: {len(raw_sd) - len(clean_sd):4d} training-only tensors ({stripped_bytes / 1e9:.3f} GB)"
    )

    if not OmegaConf.has_resolver("env"):
        OmegaConf.register_new_resolver("env", lambda k, d=None: d)
    src_cfg = OmegaConf.load(src_cfg_path)
    clean_cfg = build_clean_libero_config(src_cfg)
    OmegaConf.save(OmegaConf.create(clean_cfg), out_dir / "config.yaml")
    shutil.copy2(src_stats_path, out_dir / "dataset_statistics.json")

    proc_out = out_dir / "processor"
    proc_out.mkdir(parents=True, exist_ok=True)
    for fname in PROCESSOR_FILES:
        shutil.copy2(processor_src / fname, proc_out / fname)
    print(f"Bundled Qwen3-VL processor & config metadata into {proc_out}")


if __name__ == "__main__":
    main()
