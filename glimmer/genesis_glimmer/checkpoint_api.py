# SPDX-License-Identifier: Apache-2.0
"""Private checkpoint routes for the snapshot (Genesis snapshot_middleware, Glimmer routes).

  POST /checkpoint/prepare   reset the prefix cache, then prepare every worker (snapshot.py)
  GET  /checkpoint/status    {"state": "running" | "prepared" | "failed"}
  POST /checkpoint/restore   activate every worker after a CRIU restore, then admit traffic

Each call needs the header X-Glimmer-Checkpoint-Token equal to the file named by
GENESIS_GLIMMER_CHECKPOINT_TOKEN_FILE (root-only, mounted read-only), and must come from loopback. While
prepared, every other route answers 503, so nothing can run on the released engine. Responses carry
states and error types only, never request content.
Installed with --middleware vllm._genesis.glimmer.checkpoint_api.GlimmerCheckpointMiddleware.
"""
from __future__ import annotations

import asyncio
import hmac
import os

from starlette.requests import Request
from starlette.responses import JSONResponse

HEADER = "x-glimmer-checkpoint-token"


class GlimmerCheckpointMiddleware:
    def __init__(self, app):
        self.app = app
        self.state = "running"
        self.lock = asyncio.Lock()
        path = os.environ.get("GENESIS_GLIMMER_CHECKPOINT_TOKEN_FILE")
        self.secret = open(path).read().strip() if path else None

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope.get("path", "")
        if not path.startswith("/checkpoint/"):
            if self.state != "running":
                return await JSONResponse({"error": "engine checkpointed", "state": self.state}, 503)(
                    scope, receive, send)
            return await self.app(scope, receive, send)
        req = Request(scope, receive)
        if (self.secret is None or scope.get("client", ("",))[0] not in ("127.0.0.1", "::1")
                or not hmac.compare_digest(req.headers.get(HEADER, ""), self.secret)):
            return await JSONResponse({"error": "not found"}, 404)(scope, receive, send)
        if path == "/checkpoint/status" and req.method == "GET":
            return await JSONResponse({"state": self.state}, 200 if self.state != "failed" else 500)(
                scope, receive, send)
        if req.method != "POST" or path not in ("/checkpoint/prepare", "/checkpoint/restore"):
            return await JSONResponse({"error": "unsupported"}, 405)(scope, receive, send)
        async with self.lock:
            engine = scope["app"].state.engine_client
            try:
                if path == "/checkpoint/prepare":
                    if self.state != "running":
                        raise RuntimeError("not running")
                    self.state = "prepared"   # closes admission before the workers release anything
                    if not await engine.reset_prefix_cache(reset_connector=True):
                        raise RuntimeError("prefix cache reset failed")
                    rows = await engine.collective_rpc("glimmer_snapshot_prepare")
                else:
                    if self.state != "prepared":
                        raise RuntimeError("not prepared")
                    rows = await engine.collective_rpc("glimmer_snapshot_activate")
                bad = [r for r in rows if isinstance(r, dict) and "snapshot_error" in r]
                if bad:
                    self.state = "failed"
                    return await JSONResponse({"state": self.state, "workers": bad}, 500)(scope, receive, send)
                if path == "/checkpoint/restore":
                    self.state = "running"
                return await JSONResponse({"state": self.state, "workers": rows}, 200)(scope, receive, send)
            except Exception as exc:  # noqa: BLE001
                self.state = "failed"
                return await JSONResponse({"state": self.state, "error_type": type(exc).__name__}, 500)(
                    scope, receive, send)
