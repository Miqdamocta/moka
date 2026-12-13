"""MCP server for moka (stdio transport, standard library only).

Run with::

    python -m moka.mcp

OpenCode starts it automatically when the ``moka`` server is configured under
``mcp.servers``. On startup it also calls :func:`moka.ensure` so the local
llama-server instances and the router come up with OpenCode.

Tools:

- ``moka_ask``    - ask the local 0.5B model (instruct or coder)
- ``moka_status`` - show which local endpoints are up
- ``moka_stop``   - stop the local servers and router
"""

from __future__ import annotations

import json
import os
import sys
import traceback

from . import __version__
from .client import MokaError, ask, ensure, stop

PROTOCOL_VERSION = "2025-06-18"
SERVER_INFO = {"name": "moka", "version": __version__}

INSTRUCTIONS = (
    "moka runs a small Qwen 2.5 0.5B model on this device. Use moka_ask for "
    "short, cheap tasks (regex, snippets, rename, paraphrase). Do not rely on "
    "it for facts or long reasoning."
)

TOOLS = [
    {
        "name": "moka_ask",
        "description": (
            "Ask the local moka model (Qwen 2.5 0.5B). Best for short code "
            "snippets, regex, renames, commit messages and paraphrasing."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Question or task"},
                "model": {
                    "type": "string",
                    "enum": ["instruct", "coder"],
                    "default": "instruct",
                    "description": "instruct for text, coder for code",
                },
                "max_tokens": {
                    "type": "integer",
                    "default": 160,
                    "minimum": 1,
                    "maximum": 512,
                },
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "moka_status",
        "description": "Report which local moka endpoints (8081, 8082, 8090) are up.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "moka_stop",
        "description": "Stop the local moka model servers and router.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _text(value: str, is_error: bool = False) -> dict:
    return {"content": [{"type": "text", "text": value}], "isError": is_error}


def _port_open(port: int) -> bool:
    import socket

    with socket.socket() as sock:
        sock.settimeout(0.4)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def tool_ask(args: dict) -> dict:
    prompt = str(args.get("prompt") or "").strip()
    if not prompt:
        return _text("prompt is required", is_error=True)
    model = args.get("model") if args.get("model") in {"instruct", "coder"} else "instruct"
    max_tokens = int(args.get("max_tokens") or 160)
    try:
        reply = ask(prompt, model=model, max_tokens=max_tokens)
    except MokaError as exc:
        return _text(f"moka error: {exc}", is_error=True)
    return _text(reply or "(empty reply)")


def tool_status(_args: dict) -> dict:
    names = {8081: "instruct", 8082: "coder", 8090: "router"}
    lines = [
        f"{name:9} :{port}  {'up' if _port_open(port) else 'down'}"
        for port, name in names.items()
    ]
    lines.append(f"{'cloud':9} :20128 {'up' if _port_open(20128) else 'down'}")
    return _text("\n".join(lines))


def tool_stop(_args: dict) -> dict:
    stopped = stop()
    return _text("stopped" if stopped else "nothing was running")


TOOL_HANDLERS = {
    "moka_ask": tool_ask,
    "moka_status": tool_status,
    "moka_stop": tool_stop,
}


def _respond(request_id, result=None, error=None) -> None:
    msg = {"jsonrpc": "2.0", "id": request_id}
    if error is not None:
        msg["error"] = error
    else:
        msg["result"] = result
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _handle(method: str, params: dict, request_id):
    if method == "initialize":
        version = params.get("protocolVersion") or PROTOCOL_VERSION
        return {
            "protocolVersion": version,
            "capabilities": {"tools": {}},
            "serverInfo": SERVER_INFO,
            "instructions": INSTRUCTIONS,
        }
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": TOOLS}
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        handler = TOOL_HANDLERS.get(name)
        if handler is None:
            return None, {"code": -32602, "message": f"unknown tool: {name}"}
        return handler(args)
    if method in ("notifications/initialized", "notifications/cancelled"):
        return None
    return None, {"code": -32601, "message": f"method not found: {method}"}


def main() -> int:
    if os.environ.get("MOKA_MCP_ENSURE", "1") != "0":
        try:
            ensure()
        except Exception:
            traceback.print_exc(file=sys.stderr)

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(msg, dict):
            continue
        method = msg.get("method")
        if not isinstance(method, str):
            continue
        request_id = msg.get("id")
        params = msg.get("params") or {}
        try:
            result = _handle(method, params, request_id)
            if isinstance(result, tuple):
                result, error = result
            else:
                error = None
        except Exception as exc:  # never kill the server on a bad request
            traceback.print_exc(file=sys.stderr)
            result, error = None, {"code": -32603, "message": str(exc)}
        if request_id is None and method.startswith("notifications/"):
            continue
        if request_id is None:
            continue
        _respond(request_id, result, error)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
