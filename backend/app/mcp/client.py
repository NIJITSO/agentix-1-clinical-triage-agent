"""MCP stdio client used by the API process to reach the model server."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from app.config import settings

logger = logging.getLogger("agentix.mcp_client")

BACKEND_DIR = Path(__file__).resolve().parents[2]
SERVER_SCRIPT = BACKEND_DIR / "mcp_server.py"


class MCPUnavailable(RuntimeError):
    """Raised when the MCP model server is not reachable."""


def _extract_payload(result: Any) -> Any:
    """Read the structured result of an MCP tool call, whatever the SDK shape."""
    for attr in ("structured_content", "structuredContent"):
        value = getattr(result, attr, None)
        if isinstance(value, dict):
            # MCPServer wraps a single return value under "result".
            if set(value.keys()) == {"result"}:
                return value["result"]
            return value
    for item in getattr(result, "content", None) or []:
        text = getattr(item, "text", None)
        if text:
            parsed = json.loads(text)
            if isinstance(parsed, (dict, list)):
                return parsed
    raise MCPUnavailable(f"MCP tool returned no structured payload ({type(result).__name__})")


class MCPToolClient:
    """One long-lived stdio session to the model server.

    The server process keeps the pretrained weights in memory. Calls are
    serialized by the model locks inside the server, not by this client.
    """

    def __init__(self) -> None:
        self._session: Any = None
        self._task: asyncio.Task | None = None
        self._ready: asyncio.Event | None = None
        self._stop: asyncio.Event | None = None
        self._tools: list[str] = []
        self._error: str | None = None
        self._calls = 0
        self._failures = 0

    # ------------------------------------------------------------------ life
    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._ready = asyncio.Event()
        self._stop = asyncio.Event()
        self._task = asyncio.create_task(self._run(), name="agentix-mcp-client")

    async def _run(self) -> None:
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except Exception as exc:  # pragma: no cover - import guard
            self._error = f"mcp package unavailable: {exc}"
            logger.warning(self._error)
            if self._ready:
                self._ready.set()
            return

        env = os.environ.copy()
        env["PYTHONPATH"] = str(BACKEND_DIR) + os.pathsep + env.get("PYTHONPATH", "")
        env["PYTHONUNBUFFERED"] = "1"
        # Three models share one small GPU: reduce allocator fragmentation.
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        params = StdioServerParameters(
            command=sys.executable,
            args=[str(SERVER_SCRIPT)],
            env=env,
            cwd=str(BACKEND_DIR),
        )
        try:
            async with stdio_client(params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    listed = await session.list_tools()
                    self._tools = [tool.name for tool in listed.tools]
                    self._session = session
                    self._error = None
                    logger.info("MCP model server connected with %d tools", len(self._tools))
                    if self._ready:
                        self._ready.set()
                    assert self._stop is not None
                    await self._stop.wait()
        except Exception as exc:  # pragma: no cover - transport failure path
            self._error = f"MCP transport error: {exc}"
            logger.warning(self._error)
        finally:
            self._session = None
            if self._ready:
                self._ready.set()

    async def stop(self) -> None:
        if self._stop is not None:
            self._stop.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=10)
            except Exception:
                self._task.cancel()
        self._task = None

    # ----------------------------------------------------------------- calls
    async def call(self, tool: str, payload: dict[str, Any], timeout: float | None = None) -> Any:
        if not settings.enable_mcp_tools:
            raise MCPUnavailable("MCP tools are disabled by configuration")
        if self._ready is None:
            await self.start()
        assert self._ready is not None
        try:
            await asyncio.wait_for(self._ready.wait(), timeout=30)
        except asyncio.TimeoutError as exc:
            raise MCPUnavailable("MCP model server did not become ready") from exc
        if self._session is None:
            raise MCPUnavailable(self._error or "MCP model server is not connected")

        self._calls += 1
        limit = timeout or settings.mcp_call_timeout_seconds
        try:
            result = await asyncio.wait_for(
                self._session.call_tool(tool, {"payload": payload}, read_timeout_seconds=limit),
                timeout=limit + 5,
            )
        except Exception as exc:
            self._failures += 1
            raise MCPUnavailable(f"MCP call '{tool}' failed: {exc}") from exc

        if getattr(result, "isError", False) or getattr(result, "is_error", False):
            text = " ".join(
                getattr(item, "text", "") for item in (getattr(result, "content", None) or [])
            )
            self._failures += 1
            raise MCPUnavailable(f"MCP tool '{tool}' returned an error: {text[:400]}")
        return _extract_payload(result)

    async def chat(self, messages: list[dict[str, str]], *, max_new_tokens: int = 320) -> str:
        """Run the local language model through MCP."""
        result = await self.call(
            "local_llm_chat",
            {"messages": messages, "max_new_tokens": max_new_tokens, "json_mode": True},
        )
        content = str(result.get("content") or "").strip()
        if not content:
            raise MCPUnavailable("The local language model returned an empty answer")
        return content

    async def model_status(self) -> list[dict[str, Any]]:
        result = await self.call("model_status", {})
        if isinstance(result, list):
            return result
        if isinstance(result, dict):
            models = result.get("models")
            if isinstance(models, list):
                return models
            if "tool_ids" in result:
                return [result]
        return []

    # ---------------------------------------------------------------- status
    def status(self) -> dict[str, Any]:
        connected = self._session is not None
        return {
            "enabled": settings.enable_mcp_tools,
            "connected": connected,
            "transport": "stdio",
            "server": str(SERVER_SCRIPT),
            "tools": list(self._tools),
            "tool_count": len(self._tools),
            "calls": self._calls,
            "failures": self._failures,
            "last_error": self._error,
        }


mcp_client = MCPToolClient()
