"""Smoke-test client to verify a running World Tokens WebSocket policy server."""

from __future__ import annotations

import argparse
import time
import numpy as np

from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify a running World Tokens WebSocket server.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--instruction", type=str, default="pick up the alphabet soup and place it in the basket")
    args = parser.parse_args()

    client = WebsocketClientPolicy(host=args.host, port=args.port)
    print("Connected! Server metadata:", client.get_server_metadata())
    print("Ping response:", client.ping())

    primary = np.zeros((224, 224, 3), dtype=np.uint8)
    wrist = np.zeros((224, 224, 3), dtype=np.uint8)
    payload = {
        "batch_images": [[primary, wrist]],
        "instructions": [args.instruction],
        "seed": 42,
    }

    t0 = time.perf_counter()
    resp = client.infer(payload)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    actions = resp["data"]["normalized_actions"]
    print(f"Inference OK in {dt_ms:.1f} ms | normalized_actions shape={actions.shape}, dtype={actions.dtype}")
    client.close()


if __name__ == "__main__":
    main()
