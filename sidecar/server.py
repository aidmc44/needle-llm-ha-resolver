"""Lightweight FastAPI HTTP sidecar hosting Cactus Needle 3 for Home Assistant."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

os.environ.setdefault("CACTUS_TELEMETRY", "0")

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
_LOGGER = logging.getLogger("needle_sidecar")

app = FastAPI(title="Needle 3 Sidecar for Home Assistant", version="0.1.0")


class RouteRequest(BaseModel):
    """Payload posted by Home Assistant's HttpNeedleBackend."""

    text: str = Field(..., min_length=1)
    tools: list[dict[str, Any]] = Field(..., min_length=1)
    system: str | None = None
    fingerprint: str | None = None
    max_new_tokens: int = Field(default=256, ge=16, le=1024)


class _NeedleEngineManager:
    """Thread-safe holder reusing a warm cactus.Cactus instance per toolset fingerprint."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._agent: Any = None
        self._fingerprint: str | None = None
        self._weights_path = os.environ.get("NEEDLE_WEIGHTS_PATH", "").strip() or None
        self._threads = int(os.environ.get("NEEDLE_THREADS", "0"))

    @property
    def weights_loaded(self) -> bool:
        return self._agent is not None

    def _compute_fingerprint(self, req: RouteRequest) -> str:
        if req.fingerprint:
            return req.fingerprint
        payload = json.dumps(
            {"tools": req.tools, "system": req.system or ""}, sort_keys=True
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _build_agent(self, tools: list[dict[str, Any]], system: str | None) -> Any:
        import cactus

        if self._threads > 0 and hasattr(cactus, "set_threads"):
            cactus.set_threads(self._threads)
        return cactus.Cactus(
            tools=tools,
            system=system,
            weights=self._weights_path,
            stateless=True,
        )

    def complete(self, req: RouteRequest) -> dict[str, Any]:
        fp = self._compute_fingerprint(req)
        with self._lock:
            if self._agent is None or self._fingerprint != fp:
                if self._agent is not None:
                    close_fn = getattr(self._agent, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
                            _LOGGER.debug("Error closing previous agent", exc_info=True)
                _LOGGER.info("Loading Needle 3 agent for toolset (%d tools)", len(req.tools))
                self._agent = self._build_agent(req.tools, req.system)
                self._fingerprint = fp

            start = time.perf_counter()
            result = self._agent.complete(req.text, max_new_tokens=req.max_new_tokens)
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        if not isinstance(result, dict):
            raise TypeError("Unexpected non-dict response from Cactus Needle engine")
        return {**result, "latency_ms": elapsed_ms}


engine_manager = _NeedleEngineManager()


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness/readiness probe for Home Assistant and Docker healthcheck."""
    return {
        "status": "ok",
        "engine": "needle3",
        "weights_loaded": engine_manager.weights_loaded,
    }


@app.post("/v1/route")
def route(req: RouteRequest) -> dict[str, Any]:
    """Run Needle 3 tool routing and return the raw structured completion envelope."""
    try:
        return engine_manager.complete(req)
    except Exception as err:
        _LOGGER.exception("Needle routing failed")
        raise HTTPException(status_code=500, detail=str(err)) from err
