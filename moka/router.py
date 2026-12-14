"""OpenAI-compatible router: local (Qwen) + cloud (9router) behind one door.

Recognized models:

- ``econome`` / ``auto`` → automatic selection: small simple prompts stay on
  the device (free, offline); large prompts, tool calls, or local failures go
  to 9router ``eco``.
- ``qwen-instruct`` / ``qwen-coder`` (or ``instruct`` / ``coder``) → local.
- ``9router/<id>`` → 9router with the prefix stripped.
- any other id (e.g. ``gemini/gemini-3.1-flash-lite``) → passed to 9router.

Standard library only.
"""

from __future__ import annotations

import json
import os
import socket
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .client import ALIASES, LEGACY_ALIASES, PORTS, _env, _port_open, ensure_model

ROUTER_PORT = int(_env("ROUTER_PORT", "8090"))
ROUTER_LOG = Path(_env("ROUTER_LOG", str(Path.home() / ".moka-server" / "router.log")))

CLOUD_URL = _env("CLOUD_URL", "http://127.0.0.1:20128/v1").rstrip("/")
CLOUD_ECO = _env("CLOUD_ECO", "eco")
# Token estimate: prompts above this go straight to the cloud.
LOCAL_TOKEN_LIMIT = int(_env("ECONOME_LOCAL_TOKENS", "1800"))

_KEY_CANDIDATES = [
    Path(_env("CLOUD_KEY_FILE", "")),
    Path("/root/.config/opencode/9router.key"),
    Path(os.environ.get("HOME", "~")).expanduser() / ".config/opencode/9router.key",
]


def _cloud_up() -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", int(CLOUD_URL.rsplit(":", 1)[1].split("/")[0]))) == 0


def _cloud_key() -> str:
    for path in _KEY_CANDIDATES:
        try:
            if path.is_file():
                return path.read_text().strip()
        except OSError:
            continue
    return ""


_CODE_HINTS = (
    "```", "def ", "class ", "function ", "import ", "return ", "const ",
    "let ", "var ", "=>", "console.log", "printf", "regex", "sql ",
    "select ", "traceback", "exception", "compile", "syntax",
    "kode", "script", "fungsi", "variabel", "python", "javascript", "bash",
    "html", "css", "json", "yaml", "git ", "npm ", "pip ",
)

_LOCAL_ONLY = {"instruct", "coder", *ALIASES.values(), *ALIASES.keys(),
              *LEGACY_ALIASES.keys()}

def _looks_like_code(prompt: str) -> bool:
    low = prompt.lower()
    return any(hint in low for hint in _CODE_HINTS)


def _prompt_text(payload: dict) -> str:
    parts = []
    for msg in payload.get("messages") or []:
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(item.get("text", ""))
    return "\n".join(parts)


def _estimate_tokens(payload: dict) -> int:
    return max(1, len(_prompt_text(payload)) // 4)


def _local_model(prompt: str) -> str:
    """Deterministic: code goes to coder, everything else to instruct."""
    return "coder" if _looks_like_code(prompt) else "instruct"


def _local_only() -> bool:
    return os.environ.get("MOKA_LOCAL_ONLY", "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _write_route_log(payload: dict, kind: str, model: str, path: str) -> None:
    """Record routing metadata without storing prompt or message content."""
    try:
        ROUTER_LOG.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "route": kind,
            "model": model,
            "requested_model": str(payload.get("model") or "moka"),
            "path": path,
            "messages": len(payload.get("messages") or []),
            "prompt_chars": len(_prompt_text(payload)),
            "estimated_tokens": _estimate_tokens(payload),
            "tools": bool(payload.get("tools")),
        }
        with ROUTER_LOG.open("a", encoding="utf-8") as log:
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def plan(payload: dict) -> tuple[str, str]:
    """Decide the route: (kind, model). kind = local | cloud | blocked."""
    requested = str(payload.get("model") or "moka").strip()
    low = requested.lower()

    if low in ("", "auto", "moka", "econome", "qwen"):
        if _local_only():
            if payload.get("tools"):
                return "blocked", "tool calls are unavailable in local-only mode"
            return "local", _local_model(_prompt_text(payload))
        if payload.get("tools"):
            return "cloud", CLOUD_ECO
        if _estimate_tokens(payload) > LOCAL_TOKEN_LIMIT:
            return "cloud", CLOUD_ECO
        return "local", _local_model(_prompt_text(payload))

    if low in _LOCAL_ONLY:
        name = LEGACY_ALIASES.get(low) or ALIASES.get(low, low)
        return "local", name if name in PORTS else low

    if _local_only():
        return "blocked", "cloud models are unavailable in local-only mode"
    if low.startswith("9router/"):
        return "cloud", requested.split("/", 1)[1]

    return "cloud", requested


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "moka-router/0.3"

    def log_message(self, fmt: str, *args) -> None:
        pass

    def _json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self) -> None:  # noqa: N802
        route = self.path.rstrip("/")
        if route in ("/v1/models", "/models"):
            data = [{
                "id": "moka", "object": "model", "owned_by": "moka-router",
                "meta": {"desc": "automatic: local first, cloud when needed"},
            }, {
                "id": "econome", "object": "model", "owned_by": "moka-router",
                "meta": {"desc": "legacy alias of moka"},
            }]
            for name, port in PORTS.items():
                data.append({
                    "id": ALIASES.get(name, name), "object": "model",
                    "owned_by": "moka-local", "meta": {"port": port},
                })
            for model in self._cloud_models():
                data.append(model)
            self._json(200, {"object": "list", "data": data})
            return
        if route in ("/health", "/v1/health"):
            status = {}
            for name, port in PORTS.items():
                try:
                    with urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/v1/models", timeout=3
                    ):
                        status[name] = "ok"
                except Exception:
                    status[name] = "down"
            status["cloud"] = "ok" if _cloud_up() else "down"
            self._json(200, {"router": "ok", **status})
            return
        self._json(404, {"error": {"message": "not found"}})

    @staticmethod
    def _cloud_models(limit: int = 0) -> list:
        if _local_only():
            return []
        try:
            req = urllib.request.Request(
                f"{CLOUD_URL}/models",
                headers={"Authorization": f"Bearer {_cloud_key()}"},
            )
            with urllib.request.urlopen(req, timeout=4) as resp:
                items = json.loads(resp.read()).get("data", [])
        except Exception:
            return []
        out = []
        for item in items[:limit or None]:
            model_id = item.get("id", "")
            out.append({
                "id": model_id, "object": "model", "owned_by": "9router",
                "meta": {"via": CLOUD_URL},
            })
        return out

    def _forward(self, url: str, body: bytes, auth: bool) -> urllib.request.urlopen:
        headers = {"Content-Type": "application/json"}
        if auth:
            headers["Authorization"] = f"Bearer {_cloud_key()}"
        req = urllib.request.Request(url, data=body, headers=headers)
        return urllib.request.urlopen(req, timeout=3600)

    def _relay(self, resp, model_label: str, route: str, fallback: bool = False) -> None:
        self.send_response(resp.status)
        self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
        self.send_header("Connection", "close")
        self.send_header("X-Moka-Model", model_label)
        self.send_header("X-Moka-Route", route)
        # legacy headers so old clients keep working
        self.send_header("X-Qwen-Model", model_label)
        self.send_header("X-Qwen-Route", route)
        if fallback:
            self.send_header("X-Moka-Fallback", "1")
            self.send_header("X-Qwen-Fallback", "1")
        self.end_headers()
        try:
            while True:
                chunk = resp.read(1024)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            resp.close()
            self.close_connection = True

    def do_POST(self) -> None:  # noqa: N802
        if self.path.rstrip("/") not in (
            "/v1/chat/completions", "/chat/completions",
            "/v1/completions", "/completions",
        ):
            self._json(404, {"error": {"message": "not found"}})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError):
            self._json(400, {"error": {"message": "body is not valid JSON"}})
            return

        kind, model = plan(payload)
        _write_route_log(payload, kind, model, self.path)
        if kind == "blocked":
            self._json(403, {"error": {"message": model}})
            return
        path = self.path
        if kind == "local":
            if model not in PORTS:
                self._json(400, {"error": {"message": f"unknown local model: {model}"}})
                return
            port = PORTS[model]
            if not _port_open(port):
                try:
                    ensure_model(model)
                except Exception:
                    pass
            payload["model"] = ALIASES.get(model, model)
            body = json.dumps(payload).encode()
            try:
                resp = self._forward(f"http://127.0.0.1:{port}{path}", body, auth=False)
            except Exception as exc:
                if _local_only():
                    self._json(503, {"error": {"message": f"local {model} failed: {exc}"}})
                    return
                # local failed → fall back to the cloud
                try:
                    payload["model"] = CLOUD_ECO
                    resp = self._forward(f"{CLOUD_URL}{path}", json.dumps(payload).encode(), auth=True)
                except Exception:
                    self._json(503, {"error": {"message": f"local {model} failed: {exc}"}})
                    return
                self._relay(resp, CLOUD_ECO, "cloud", fallback=True)
                return
            self._relay(resp, ALIASES.get(model, model), "local")
            return

        payload["model"] = model
        body = json.dumps(payload).encode()
        try:
            resp = self._forward(f"{CLOUD_URL}{path}", body, auth=True)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:400]
            self._json(exc.code, {"error": {"message": detail}})
            return
        except Exception as exc:
            self._json(503, {"error": {"message": f"9router unreachable: {exc}"}})
            return
        self._relay(resp, model, "cloud")


def run(port: int = ROUTER_PORT) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"moka-router on http://127.0.0.1:{port}/v1  "
          f"(moka = local + cloud {CLOUD_URL})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
