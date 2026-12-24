"""Synchronous WebSocket client for querying the World Tokens policy server."""

from __future__ import annotations

import logging
import os
import time
from typing import Dict, Optional, Tuple

import websockets.sync.client

from . import msgpack_numpy


class WebsocketClientPolicy:
    """Communicates with ``WebsocketPolicyServer`` over MessagePack + WebSocket."""

    def __init__(self, host: str = "127.0.0.1", port: Optional[int] = 10093, api_key: Optional[str] = None) -> None:
        self._uri = f"ws://{host}:{port}" if port is not None else f"ws://{host}"
        self._packer = msgpack_numpy.Packer()
        self._api_key = api_key
        self._ws, self._server_metadata = self._wait_for_server()

    def get_server_metadata(self) -> Dict:
        return self._server_metadata

    def _wait_for_server(self, timeout: float = 600.0) -> Tuple[websockets.sync.client.ClientConnection, Dict]:
        logging.info("Waiting for policy server at %s...", self._uri)
        start_time = time.time()

        # Prevent HTTP proxies from intercepting localhost/LAN websocket connections.
        for key in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
            os.environ.pop(key, None)

        while True:
            if time.time() - start_time > timeout:
                raise TimeoutError(f"Failed to connect to {self._uri} within {timeout} seconds.")

            try:
                headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
                connect_kwargs = {
                    "compression": None,
                    "max_size": msgpack_numpy.MAX_MESSAGE_BYTES,
                    "additional_headers": headers,
                    "open_timeout": 150,
                    "ping_interval": 20,
                    "ping_timeout": 20,
                }
                try:
                    conn = websockets.sync.client.connect(self._uri, **connect_kwargs)
                except TypeError as exc:
                    if "ping_interval" in str(exc):
                        connect_kwargs = {
                            k: v for k, v in connect_kwargs.items() if k not in {"ping_interval", "ping_timeout"}
                        }
                        conn = websockets.sync.client.connect(self._uri, **connect_kwargs)
                    else:
                        raise
                metadata = msgpack_numpy.unpackb(conn.recv())
                return conn, metadata
            except (ConnectionRefusedError, OSError) as exc:
                logging.info("Still waiting for %s ... (%s)", self._uri, exc.__class__.__name__)
                time.sleep(2)

    def ping(self) -> Dict:
        self._ws.send(self._packer.pack({"type": "ping"}))
        resp = self._ws.recv()
        if isinstance(resp, str):
            raise RuntimeError(f"Server error (ping):\n{resp}")
        return msgpack_numpy.unpackb(resp)

    def infer(self, obs: Dict) -> Dict:
        self._ws.send(self._packer.pack({"type": "infer", "payload": obs}))
        response = self._ws.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Inference server error:\n{response}")
        parsed = msgpack_numpy.unpackb(response)
        if not parsed.get("ok", True):
            raise RuntimeError(f"Inference failed: {parsed.get('error')}")
        return parsed

    def close(self) -> None:
        try:
            self._ws.close()
        except Exception:
            pass
