"""WebSocket policy server for World Tokens inference."""

from __future__ import annotations

import argparse
import logging
import os
import random
import socket

import numpy as np
import torch
import torch.backends.cudnn as cudnn

from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer
from starVLA.model.framework.base_framework import baseframework


def set_global_seed(seed: int) -> None:
    """Configure deterministic RNG state for reproducible evaluation."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True)
    except RuntimeError:
        pass


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve a deployed World Tokens policy over WebSocket.")
    parser.add_argument("--ckpt_path", type=str, required=True, help="Path to checkpoint `.pt` file or directory.")
    parser.add_argument(
        "--base_vlm",
        type=str,
        default=None,
        help="Optional Qwen3-VL processor/model path or HF repo ID (overrides config.yaml if not bundled).",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind address (use 127.0.0.1 for local evals).")
    parser.add_argument("--port", type=int, default=10093, help="WebSocket listen port.")
    parser.add_argument("--use_bf16", action="store_true", help="Cast policy weights to bfloat16.")
    parser.add_argument("--cuda", type=int, default=0, help="CUDA device index.")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional deterministic global seed (use --seed 42 to reproduce paper evaluations).",
    )
    return parser


def main(args: argparse.Namespace) -> None:
    if args.seed is not None:
        set_global_seed(args.seed)

    # Align fp32 DiT matmul precision with training (and boost Hopper/Ampere throughput).
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device(f"cuda:{args.cuda}")
    torch.cuda.set_device(device)

    vla = baseframework.from_pretrained(args.ckpt_path, base_vlm=args.base_vlm)
    if args.use_bf16:
        vla = vla.to(torch.bfloat16)
    vla = vla.to(device).eval()

    hostname = socket.gethostname()
    logging.info("Starting World Tokens server on %s:%d (host=%s, device=%s)", args.host, args.port, hostname, device)

    server = WebsocketPolicyServer(
        policy=vla,
        host=args.host,
        port=args.port,
        metadata={"model": "WorldTokens", "framework": type(vla).__name__},
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    main(build_argparser().parse_args())
