#!/usr/bin/env python3
"""Single-GPU end-to-end inference latency benchmark for World Tokens."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from starVLA.model.framework.base_framework import baseframework


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure end-to-end per-chunk action latency on one GPU.")
    parser.add_argument("--ckpt_path", type=str, required=True, help="Path to World Tokens checkpoint.")
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Compile Qwen3-VL decoder layers, World Adapter, and Action Head with torch.compile (reduce-overhead).",
    )
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.cuda}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(4)

    vla = baseframework.from_pretrained(args.ckpt_path).to(torch.bfloat16).to(device).eval()
    vla.qwen_vl_interface.model.config.use_cache = False
    if hasattr(vla.qwen_vl_interface.model.config, "text_config"):
        vla.qwen_vl_interface.model.config.text_config.use_cache = False

    if args.compile:
        lm = vla.qwen_vl_interface.model.model.language_model
        for idx in range(len(lm.layers)):
            lm.layers[idx] = torch.compile(lm.layers[idx], mode="reduce-overhead")
        vla.world_model_bridge.query_stack = torch.compile(
            vla.world_model_bridge.query_stack, mode="reduce-overhead"
        )
        vla.action_model.predict_action = torch.compile(
            vla.action_model.predict_action, mode="reduce-overhead"
        )

    rng = np.random.default_rng(0)
    primary = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    wrist = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    instruction = "put both the alphabet soup and the tomato sauce in the basket"

    for i in range(args.warmup):
        if args.compile:
            torch.compiler.cudagraph_mark_step_begin()
        vla.predict_action(batch_images=[[primary, wrist]], instructions=[instruction], seed=i)
    torch.cuda.synchronize(device)

    times_ms = []
    for i in range(args.iters):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        if args.compile:
            torch.compiler.cudagraph_mark_step_begin()
        out = vla.predict_action(batch_images=[[primary, wrist]], instructions=[instruction], seed=1000 + i)
        torch.cuda.synchronize(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times_ms)
    chunk_len = out["normalized_actions"].shape[1]
    median_ms = float(np.median(arr))
    print(
        f"GPU: {torch.cuda.get_device_name(device)} | compile={args.compile} | chunk_len={chunk_len}\n"
        f"Latency over {args.iters} calls: median={median_ms:.2f} ms, mean={arr.mean():.2f} ms, "
        f"p90={np.percentile(arr, 90):.2f} ms (~{1000.0 * chunk_len / median_ms:.1f} actions/sec)"
    )


if __name__ == "__main__":
    main()
