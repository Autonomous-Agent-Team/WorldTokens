# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License.
# Implemented by [Jinhui YE / HKUST University] in [2025].

import asyncio
import logging

import websockets.asyncio.server
from websockets.exceptions import ConnectionClosed

from . import msgpack_numpy


class WebsocketPolicyServer:
    """Local MessagePack endpoint for ping and policy inference."""

    def __init__(self, policy, host: str = "127.0.0.1", port: int = 8000, metadata: dict | None = None) -> None:
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata or {}

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self):
        async with websockets.asyncio.server.serve(
            self._handler, self._host, self._port, compression=None, max_size=msgpack_numpy.MAX_MESSAGE_BYTES
        ) as server:
            logging.info("Policy server listening on %s:%d", self._host, self._port)
            await server.serve_forever()

    async def _handler(self, websocket: websockets.asyncio.server.ServerConnection):
        packer = msgpack_numpy.Packer()
        try:
            await websocket.send(packer.pack(self._metadata))
            async for frame in websocket:
                try:
                    msg = msgpack_numpy.unpackb(frame)
                except (TypeError, ValueError, OverflowError):
                    await websocket.close(code=1007, reason="Invalid MessagePack payload")
                    return
                await websocket.send(packer.pack(self._route_message(msg)))
        except ConnectionClosed:
            logging.debug("Connection from %s closed", websocket.remote_address)

    def _route_message(self, msg: dict) -> dict:
        if not isinstance(msg, dict):
            return self._error("default", "Invalid request")
        req_id = msg.get("request_id", "default")
        mtype = msg.get("type", "infer")
        if mtype == "ping":
            return {"status": "ok", "ok": True, "type": "ping", "request_id": req_id}
        if mtype != "infer":
            return self._error(req_id, "Unsupported request type")

        payload = msg.get("payload", msg)
        if not isinstance(payload, dict) or "batch_images" not in payload:
            return self._error(req_id, "Expected a payload with batch_images")
        try:
            data = self._policy.predict_action(**payload)
        except Exception as exc:
            logging.exception("Policy inference failed")
            return self._error(req_id, f"{type(exc).__name__}: inference failed")
        return {"status": "ok", "ok": True, "type": "inference_result", "request_id": req_id, "data": data}

    @staticmethod
    def _error(request_id, message: str) -> dict:
        return {
            "status": "error",
            "ok": False,
            "type": "inference_result",
            "request_id": request_id,
            "error": {"message": message},
        }
