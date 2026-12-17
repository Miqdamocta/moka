"""moka core: start/manage llama-server and send completions.

``moka`` is this project's name; the model served is Qwen 2.5 0.5B.
"""

from __future__ import annotations

import contextlib
import fcntl
import http.client
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterator
from urllib.parse import urlsplit


def _env(suffix: str, default=None):
    """Read ``MOKA_<suffix>``, falling back to legacy ``QWEN_<suffix>``."""
    for prefix in ("MOKA", "QWEN"):
        value = os.environ.get(f"{prefix}_{suffix}")
        if value is not None:
            return value
    return default


_TRUE_VALUES = {"1", "true", "yes", "on"}


def _flag(suffix: str, default: str = "0") -> bool:
    return str(_env(suffix, default)).strip().lower() in _TRUE_VALUES


def cloud_enabled() -> bool:
    """Opt-in cloud gateway flag; offline/local mode is the default."""
    return _flag("ENABLE_CLOUD")


MODELS = {
    "instruct": "qwen2.5-0.5b-instruct-abliterated-q4_k_m.gguf",
    "coder": "qwen2.5-coder-0.5b-instruct-abliterated-q4_k_m.gguf",
}
ALIASES = {"instruct": "moka-instruct", "coder": "moka-coder"}
LEGACY_ALIASES = {
    "qwen-instruct": "instruct", "qwen-coder": "coder",
    "moka-instruct": "instruct", "moka-coder": "coder",
    "instruct": "instruct", "coder": "coder",
}
PORTS = {"instruct": 8081, "coder": 8082}

HOME = Path(os.environ.get("HOME", "~")).expanduser()
TMPDIR = Path(tempfile.gettempdir())


def _default_model_dir() -> Path:
    """Find the right model directory (HOME differs inside proot)."""
    candidates = [
        HOME / "models",
        Path("/data/data/com.termux/files/home/models"),
        Path(__file__).resolve().parent.parent / "models",
        Path(__file__).resolve().parent.parent.parent / "models",
    ]
    for cand in candidates:
        if cand.is_dir() and any(cand.glob("*.gguf")):
            return cand
    return candidates[0]


MODEL_DIR = Path(_env("MODEL_DIR") or _default_model_dir())
DEFAULT_PORT = int(_env("PORT", "8081"))
DEFAULT_CTX = int(_env("CTX", "8192"))
REPEAT_PENALTY = float(_env("REPEAT_PENALTY", "1.15"))
TOP_P = float(_env("TOP_P", "0.9"))
THREADS = _env("THREADS", "1")
ROUTER_PORT = int(_env("ROUTER_PORT", "8090"))
CLOUD_PORT = int(_env("CLOUD_PORT", "20128"))
PRIO = _env("PRIO", "-1")
CPUS = _env("CPUS", "6,7")

_START_TIMEOUT = float(_env("START_TIMEOUT", "120"))
_HEALTH_TTL = float(_env("HEALTH_TTL", "3"))


class MokaError(RuntimeError):
    """Server or request failure."""


@contextlib.contextmanager
def _port_lock(port: int):
    """Cross-process lock so two ensures cannot start duplicate servers."""
    path = TMPDIR / f"moka_{port}.lock"
    handle = open(path, "a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def _model_path(model: str) -> Path:
    if model in MODELS:
        return MODEL_DIR / MODELS[model]
    path = Path(model).expanduser()
    if not path.is_file():
        raise MokaError(f"model not found: {path}")
    return path


_CONN_POOL: dict[tuple[str, int], tuple[http.client.HTTPConnection, threading.Lock]] = {}
_CONN_POOL_LOCK = threading.Lock()


def _http_conn(host: str, port: int):
    key = (host, port)
    with _CONN_POOL_LOCK:
        entry = _CONN_POOL.get(key)
        if entry is None:
            entry = (http.client.HTTPConnection(host, port, timeout=30), threading.Lock())
            _CONN_POOL[key] = entry
        return entry


def _drop_conn(host: str, port: int, conn: http.client.HTTPConnection) -> None:
    with _CONN_POOL_LOCK:
        entry = _CONN_POOL.get((host, port))
        if entry and entry[0] is conn:
            _CONN_POOL.pop((host, port), None)
    try:
        conn.close()
    except Exception:
        pass


def _post(url: str, payload: dict, timeout: float) -> dict:
    """POST JSON over a keep-alive connection, retrying once if it was stale."""
    data = json.dumps(payload).encode()
    parts = urlsplit(url)
    host = parts.hostname or "127.0.0.1"
    port = parts.port or (443 if parts.scheme == "https" else 80)
    path = parts.path or "/"
    if parts.query:
        path += "?" + parts.query
    last_error: Exception | None = None
    for attempt in range(2):
        conn, lock = _http_conn(host, port)
        with lock:
            try:
                conn.timeout = timeout
                if conn.sock is not None:
                    conn.sock.settimeout(timeout)
                conn.request(
                    "POST", path, body=data,
                    headers={"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                body = resp.read()
                if resp.status >= 400:
                    raise MokaError(f"request failed: HTTP {resp.status}")
                return json.loads(body)
            except MokaError:
                raise
            except (http.client.HTTPException, OSError, ValueError) as exc:
                last_error = exc
                _drop_conn(host, port, conn)
                if isinstance(exc, TimeoutError) or attempt == 1:
                    break
    raise MokaError(f"request failed: {last_error}") from last_error


class Server:
    """A shared llama-server process."""

    _instances: dict[str, "Server"] = {}
    # Compatibility attributes for callers that inspected the former singleton.
    _instance: "Server | None" = None
    _instance_model: str | None = None

    def __init__(self, model: str = "instruct", ctx: int = DEFAULT_CTX,
                 port: int = DEFAULT_PORT, threads: str = THREADS,
                 cpus: str = CPUS, alias: str | None = None) -> None:
        self.model = model
        self.alias = alias or ALIASES.get(model, model)
        self.path = _model_path(model)
        self.ctx = ctx
        self.port = port
        self.threads = threads
        self.cpus = cpus
        self.proc: subprocess.Popen | None = None
        self.log_path = TMPDIR / f"moka_{port}.log"
        self.pid_path = TMPDIR / f"moka_{port}.pid"
        self.model_path = TMPDIR / f"moka_{port}.model"
        self._healthy_until = 0.0

    # -- lifecycle -------------------------------------------------
    def _healthy(self) -> bool:
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}/health", timeout=2
            ) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _serving_our_model(self) -> bool:
        """Check the server on this port serves the requested model."""
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}/props", timeout=3
            ) as resp:
                props = json.loads(resp.read())
        except Exception:
            return False
        served = props.get("model_path") or props.get("model") or ""
        return Path(str(served)).name == self.path.name

    def _recorded_pid(self) -> int | None:
        try:
            return int(self.pid_path.read_text().strip())
        except (OSError, ValueError):
            return None

    def _kill_recorded(self) -> None:
        pid = self._recorded_pid()
        if pid:
            _kill_pids([pid])
            for _ in range(20):
                if not _alive(pid):
                    break
                time.sleep(0.25)
            _kill_pids([pid] if _alive(pid) else [], signal.SIGKILL)
        # The pidfile only remembers the last spawn; leaked instances from
        # earlier crashes stay hidden. Clear everything else on this port.
        _reap_port(self.port)
        self.pid_path.unlink(missing_ok=True)

    def spawn(self) -> bool:
        """Start the server without waiting. True if it was just spawned."""
        with _port_lock(self.port):
            return self._spawn_unlocked()

    def _spawn_unlocked(self) -> bool:
        if time.monotonic() < self._healthy_until:
            return False
        pid = self._recorded_pid()
        if pid and _alive(pid):
            try:
                recorded = self.model_path.read_text().strip()
            except OSError:
                recorded = ""
            if recorded in {"", self.model} and self._healthy():
                self._healthy_until = time.monotonic() + _HEALTH_TTL
                return False
            # Reap stale/unhealthy instances or a pidfile for another model.
            self._healthy_until = 0.0
            self._kill_recorded()
            time.sleep(0.5)
        if self._healthy():
            if self.proc is not None:
                self._healthy_until = time.monotonic() + _HEALTH_TTL
                return False  # server kita sendiri
            if self._serving_our_model():
                self._healthy_until = time.monotonic() + _HEALTH_TTL
                return False
            if self._recorded_pid():
                self._kill_recorded()
                time.sleep(0.5)
            else:
                raise MokaError(
                    f"port {self.port} is already used by another server "
                    f"(different model); set MOKA_PORT to another port"
                )
        if not self.path.is_file():
            raise MokaError(f"model not found: {self.path}")
        # Nothing healthy is serving this port, so any llama-server still
        # listed here is a leaked duplicate. Reap it before spawning.
        _reap_port(self.port)
        cmd = [
            "llama-server", "-m", str(self.path),
            "-a", self.alias,
            "-c", str(self.ctx), "-t", str(self.threads),
            "--port", str(self.port), "--host", "127.0.0.1",
        ]
        if PRIO:
            cmd += ["--prio", PRIO]
        if shutil.which("taskset") and self.cpus:
            cmd = ["taskset", "-c", self.cpus] + cmd
        log = open(self.log_path, "wb")
        self.proc = subprocess.Popen(
            cmd, stdout=log, stderr=log, start_new_session=True
        )
        self.pid_path.write_text(str(self.proc.pid))
        self.model_path.write_text(self.model)
        return True

    def start(self) -> None:
        if not self.spawn():
            return
        deadline = time.time() + _START_TIMEOUT
        while time.time() < deadline:
            if self._healthy():
                self._healthy_until = time.monotonic() + _HEALTH_TTL
                # A duplicate that grabbed the port just before us must go.
                # Only trust self.proc if it is still running: if our child
                # lost the bind race and exited, the live server is someone
                # else's and must not be reaped.
                if self.proc is not None and self.proc.poll() is None:
                    _reap_port(self.port, keep=self.proc.pid)
                return
            if self.proc.poll() is not None:
                break
            time.sleep(0.5)
        tail = self._log_tail()
        self.stop()
        raise MokaError(
            f"server failed to become ready (log: {self.log_path})\n{tail}"
        )

    def _log_tail(self, lines: int = 8) -> str:
        try:
            text = self.log_path.read_text(errors="replace").splitlines()
            return "\n".join(text[-lines:])
        except OSError:
            return ""

    def stop(self) -> None:
        self._healthy_until = 0.0
        proc = self.proc
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        self.proc = None
        self.pid_path.unlink(missing_ok=True)
        self.model_path.unlink(missing_ok=True)
        if self._instances.get(self.model) is self:
            self._instances.pop(self.model, None)
        if self._instance is self:
            self._instance = None
            self._instance_model = None

    # -- shared instance -------------------------------------------
    @classmethod
    def shared(cls, model: str) -> "Server":
        """Reuse an independent client instance for each model."""
        instance = cls._instances.get(model)
        if instance is None:
            instance = cls(model=model, port=PORTS.get(model, DEFAULT_PORT))
            cls._instances[model] = instance
        cls._instance = instance
        cls._instance_model = model
        return instance

    # -- inference --------------------------------------------------
    def complete(self, prompt: str, max_tokens: int = 160,
                 temperature: float = 0.2,
                 stop: list[str] | None = None) -> str:
        payload = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": temperature,
            "top_p": TOP_P,
            "repeat_penalty": REPEAT_PENALTY,
            "stop": stop or ["<|im_end|>"],
        }
        data = _post(
            f"http://127.0.0.1:{self.port}/completion",
            payload,
            timeout=float(_env("TIMEOUT", "180")),
        )
        return (data.get("content") or "").strip()

    def stream(self, prompt: str, max_tokens: int = 160,
               temperature: float = 0.2,
               stop: list[str] | None = None) -> Iterator[str]:
        payload = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": temperature,
            "top_p": TOP_P,
            "repeat_penalty": REPEAT_PENALTY,
            "stop": stop or ["<|im_end|>"],
            "stream": True,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/completion",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            for raw in resp:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    chunk = json.loads(body)
                except json.JSONDecodeError:
                    continue
                piece = chunk.get("content")
                if piece:
                    yield piece


# -- Qwen chat formatting -------------------------------------------
def _format(messages: list[dict], history: list[dict] | None = None) -> str:
    out = []
    for m in messages:
        content = m["content"]
        if m.get("role") == "user" and history:
            turns = []
            for item in history:
                role = item.get("role")
                prior = str(item.get("content") or "")
                if role in {"user", "assistant"} and prior:
                    speaker = "Mama" if role == "user" else "Moka"
                    turns.append(f"{speaker}: {prior}")
            if turns:
                content = (
                    "Konteks chat:\n" + "\n".join(turns)
                    + "\nPesan Mama sekarang: " + content
                )
        out.append(f"<|im_start|>{m['role']}\n{content}<|im_end|>")
    out.append("<|im_start|>assistant\n")
    return "\n".join(out)


def _trim(messages: list[dict], ctx: int) -> list[dict]:
    """Trim history roughly to fit the context (1 token ~ 3.5 chars)."""
    budget = max(ctx - 256, 128) * 3
    kept: list[dict] = []
    used = 0
    for msg in reversed(messages):
        size = len(msg["content"]) + 16
        if used + size > budget:
            break
        kept.append(msg)
        used += size
    kept.reverse()
    return kept or messages[-1:]


def _memory_context(query: str) -> str:
    try:
        from .rag import search_memories

        candidates = [
            item for item in search_memories(query, limit=8)
            if item["score"] >= 0.25
        ]
        # Dense scores alone are flat for tiny E5 models; lexical overlap
        # re-ranks so the lesson matching the asked term wins.
        terms = {word for word in re.findall(r"\w{4,}", str(query).lower())}
        if terms:
            candidates.sort(
                key=lambda item: (
                    len(terms & set(re.findall(r"\w{4,}", item["text"].lower()))),
                    item["score"],
                ),
                reverse=True,
            )
        memories = candidates[:3]
    except (MokaError, OSError, ValueError):
        return ""
    if not memories:
        return ""
    return (
        "Relevant saved memories (user-approved; use only if applicable):\n"
        + "\n".join(
            f"- [{item['category']}] {item['text'][:600]}"
            for item in memories
        )
    )


# -- API publik -----------------------------------------------------
def ask(prompt: str, model: str = "instruct", max_tokens: int = 160,
        temperature: float = 0.2, system: str | None = None,
        stream: bool = False, use_memories: bool = True,
        history: list[dict[str, str]] | None = None) -> str:
    """Ask once, without keeping history."""
    srv = Server.shared(model)
    srv.start()
    memory_context = _memory_context(prompt) if use_memories else ""
    messages = []
    system_parts = [part for part in (system, memory_context) if part]
    if system_parts:
        messages.append({"role": "system", "content": "\n\n".join(system_parts)})
    for item in (history or [])[-8:]:
        role = item.get("role")
        content = str(item.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": prompt})
    prior_history = messages[1:-1] if len(messages) > 2 else []
    prior_history = [
        {"role": item["role"], "content": item["content"][:96]}
        for item in prior_history[-1:]
    ]
    text = _format(messages, history=prior_history)
    if stream:
        parts = []
        for piece in srv.stream(text, max_tokens, temperature):
            print(piece, end="", flush=True)
            parts.append(piece)
        print()
        return "".join(parts).strip()
    return srv.complete(text, max_tokens, temperature)


def serve(model: str = "instruct", port: int | None = None,
          ctx: int = 8192) -> int:
    """Start the server detached so OpenCode can use it.

    Returns the server PID. A healthy server already serving the same model
    is reused.
    """
    target_port = port or PORTS.get(model, DEFAULT_PORT)
    srv = Server(model=model, ctx=ctx, port=target_port)
    if srv._healthy() and srv._serving_our_model():
        pid = srv._recorded_pid()
        if pid:
            return pid
    srv.start()
    pid = srv._recorded_pid() or (srv.proc.pid if srv.proc else 0)
    # do not terminate when this Python process exits
    srv.proc = None
    return pid


def _router_healthy() -> bool:
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{ROUTER_PORT}/health", timeout=2
        ) as resp:
            return resp.status == 200
    except Exception:
        return False


def _spawn_router() -> bool:
    """Start the router if it is not alive. True if just started."""
    with _port_lock(ROUTER_PORT):
        pid_file = TMPDIR / f"moka_{ROUTER_PORT}.pid"
        if pid_file.is_file():
            try:
                if _alive(int(pid_file.read_text().strip())):
                    return False
            except (OSError, ValueError):
                pass
        if _router_healthy():
            return False
        env = os.environ.copy()
        root = str(Path(__file__).resolve().parent.parent)
        env["PYTHONPATH"] = root + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        log = open(TMPDIR / f"moka_{ROUTER_PORT}.log", "wb")
        proc = subprocess.Popen(
            [sys.executable, "-m", "moka", "--router", "--router-port", str(ROUTER_PORT)],
            stdout=log, stderr=log, start_new_session=True, env=env,
        )
        pid_file.write_text(str(proc.pid))
        (TMPDIR / f"moka_{ROUTER_PORT}.model").write_text("router")
        return True


def _port_open(port: int) -> bool:
    import socket
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _spawn_cloud() -> bool:
    """Start the 9router cloud gateway if down (detached)."""
    with _port_lock(CLOUD_PORT):
        pid_file = TMPDIR / f"moka_{CLOUD_PORT}.pid"
        if _port_open(CLOUD_PORT):
            return False
        if pid_file.is_file():
            try:
                if _alive(int(pid_file.read_text().strip())):
                    return False
            except (OSError, ValueError):
                pass
        exe = shutil.which("9router")
        if not exe:
            return False
        env = os.environ.copy()
        log = open(TMPDIR / f"moka_{CLOUD_PORT}.log", "wb")
        proc = subprocess.Popen(
            [exe, "--skip-update", "--no-browser", "--host", "127.0.0.1",
             "-p", str(CLOUD_PORT)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            start_new_session=True, env=env,
        )
        pid_file.write_text(str(proc.pid))
        (TMPDIR / f"moka_{CLOUD_PORT}.model").write_text("9router")
        return True


def _stop_cloud() -> bool:
    """Stop a 9router process previously recorded by moka, if still ours."""
    stopped = False
    for directory in (TMPDIR, Path("/tmp"), Path("/data/data/com.termux/files/usr/tmp")):
        pid_path = directory / f"moka_{CLOUD_PORT}.pid"
        if not pid_path.is_file():
            continue
        try:
            pid = int(pid_path.read_text().strip())
        except (OSError, ValueError):
            pid = 0
        if pid and any("9router" in arg for arg in _argv(pid)):
            try:
                os.kill(pid, signal.SIGTERM)
                for _ in range(20):
                    if not _alive(pid):
                        break
                    time.sleep(0.25)
                if _alive(pid):
                    os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            stopped = True
        pid_path.unlink(missing_ok=True)
        Path(str(pid_path).replace(".pid", ".model")).unlink(missing_ok=True)
    return stopped


def ensure_model(model: str, ctx: int = 8192, wait: float = 90) -> bool:
    """Start one model server if it is not up, then wait until healthy.

    Returns True when a process was spawned.
    """
    if model not in PORTS:
        raise MokaError(f"unknown model: {model}")
    srv = Server(model=model, ctx=ctx, port=PORTS[model])
    if srv._healthy() and srv._serving_our_model():
        return False
    started = srv.spawn()
    srv.proc = None  # keep it alive after this process exits
    if started:
        deadline = time.time() + wait
        while time.time() < deadline:
            if srv._healthy():
                break
            time.sleep(0.5)
    return started


def ensure(ctx: int = 8192) -> list[str]:
    """Start any model server that is down (without waiting).

    Used when a shell opens / auto-start so OpenCode always has an endpoint.
    Returns the list of models that were started.
    """
    started: list[str] = []
    # The coder server is lazy by default: the router starts it on the first
    # coding request. Set MOKA_ENSURE_CODER=1 to load both eagerly.
    models = list(PORTS)
    if _env("ENSURE_CODER", "0") != "1":
        models = ["instruct"]
    for model in models:
        srv = Server(model=model, ctx=ctx, port=PORTS[model])
        if srv.spawn():
            srv.proc = None  # keep it alive after this process exits
            started.append(model)
    if _spawn_router():
        started.append("router")
    # Cloud/9router is optional and off by default. Enable with
    # MOKA_ENABLE_CLOUD=1 or `moka --ensure --allow-cloud`.
    if cloud_enabled() and not _flag("LOCAL_ONLY"):
        if _spawn_cloud():
            started.append("9router")
    else:
        _stop_cloud()
    return started


def stop() -> bool:
    """Stop shared servers, including leftovers recorded in pidfiles.

    Returns True if anything was stopped.
    """
    stopped = False
    if Server._instances:
        for instance in list(Server._instances.values()):
            instance.stop()
        Server._instances.clear()
        Server._instance = None
        Server._instance_model = None
        stopped = True
    elif Server._instance:
        Server._instance.stop()
        Server._instance = None
        Server._instance_model = None
        stopped = True
    pid_dirs = [
        TMPDIR,
        Path("/tmp"),
        Path("/data/data/com.termux/files/usr/tmp"),
    ]
    for port in {DEFAULT_PORT, *PORTS.values(), ROUTER_PORT}:
        pid_path = next(
            (d / f"{prefix}_{port}.pid" for prefix in ("moka", "qwenlib")
             for d in pid_dirs
             if (d / f"{prefix}_{port}.pid").is_file()),
            None,
        )
        if pid_path is None:
            continue
        try:
            pid = int(pid_path.read_text().strip())
        except (OSError, ValueError):
            continue
        try:
            os.kill(pid, signal.SIGTERM)
            for _ in range(20):
                time.sleep(0.25)
                os.kill(pid, 0)
        except (ProcessLookupError, PermissionError):
            pass
        pid_path.unlink(missing_ok=True)
        Path(str(pid_path).replace(".pid", ".model")).unlink(missing_ok=True)
        stopped = True
    stopped = _kill_router() or stopped
    stopped = _kill_orphans(signal.SIGTERM) or stopped
    for _ in range(10):
        if not _orphans():
            break
        time.sleep(0.5)
    if _orphans():
        _kill_orphans(signal.SIGKILL)
        time.sleep(0.5)
        stopped = True
    return stopped


def _router_pids() -> list[int]:
    """PIDs of ``python -m moka --router`` (checks argv, not shell names)."""
    found: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        args = _argv(entry.name)
        if len(args) < 2 or "--router" not in args:
            continue
        if not Path(args[0]).name.startswith("python"):
            continue
        if "moka" not in args and "qwenlib" not in args:
            continue
        found.append(int(entry.name))
    return found


def _kill_router() -> bool:
    pids = _router_pids()
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
    for _ in range(20):
        if not _router_pids():
            return bool(pids)
        time.sleep(0.25)
    for pid in _router_pids():
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    return bool(pids)


def _argv(pid: int | str, proc_root: Path = Path("/proc")) -> list[str]:
    """Command line of a live process, or [] if it cannot be read."""
    try:
        raw = (proc_root / str(pid) / "cmdline").read_bytes()
    except OSError:
        return []
    return [arg.decode(errors="replace") for arg in raw.split(b"\0") if arg]


def _is_llama_argv(args: list[str]) -> bool:
    """True when argv[0] (or argv[1] after taskset) is the llama-server binary.

    Matching the executable name from ``/proc/<pid>/exe`` breaks inside
    PRoot/Termux: the link often resolves to the host loader instead of
    ``llama-server``, so duplicate servers were never reaped. Reading the
    command line is portable.
    """
    if not args:
        return False
    if Path(args[0]).name == "llama-server":
        return True
    if Path(args[0]).name != "taskset":
        return False
    # taskset keeps its own options before the command: taskset -c 6,7 CMD.
    return any(Path(arg).name == "llama-server" for arg in args[1:6])


def _port_from_argv(args: list[str]) -> int | None:
    for index, arg in enumerate(args):
        if arg in {"--port", "-p"} and index + 1 < len(args):
            try:
                return int(args[index + 1])
            except ValueError:
                return None
        if arg.startswith("--port="):
            try:
                return int(arg.partition("=")[2])
            except ValueError:
                return None
    return None


def _llama_pids(port: int | None = None,
                proc_root: Path = Path("/proc")) -> list[int]:
    """Live llama-server PIDs, optionally only those bound to ``port``."""
    found: list[int] = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        args = _argv(entry.name, proc_root)
        if not _is_llama_argv(args):
            continue
        if port is not None and _port_from_argv(args) != port:
            continue
        found.append(int(entry.name))
    return found


def _kill_pids(pids: list[int], sig: int = signal.SIGTERM) -> bool:
    """Signal the given PIDs, skipping our own process. True if any was hit."""
    killed = False
    me = os.getpid()
    for pid in pids:
        if pid == me:
            continue
        try:
            os.kill(pid, sig)
            killed = True
        except (ProcessLookupError, PermissionError):
            pass
    return killed


def _reap_port(port: int, keep: int | None = None) -> bool:
    """Kill llama-server instances on ``port`` except ``keep``.

    Older moka versions leaked a server every time a crashed instance was
    replaced, which filled swap and made the whole device crawl.
    """
    pids = [pid for pid in _llama_pids(port) if pid != keep]
    if not pids:
        return False
    _kill_pids(pids)
    for _ in range(20):
        if not any(_alive(pid) for pid in pids):
            return True
        time.sleep(0.25)
    _kill_pids([pid for pid in pids if _alive(pid)], signal.SIGKILL)
    return True


def _orphans() -> list[int]:
    """Live llama-server PIDs (matched by command line, not /proc exe)."""
    return _llama_pids()


def _kill_orphans(sig: int = signal.SIGTERM) -> bool:
    """Kill every llama-server process, including leaked duplicates."""
    return _kill_pids(_orphans(), sig)


class Chat:
    """Multi-turn conversation with in-memory history."""

    def __init__(self, model: str = "instruct", ctx: int = DEFAULT_CTX,
                 system: str | None = None, temperature: float = 0.2) -> None:
        self.model = model
        self.ctx = ctx
        self.temperature = temperature
        self.messages: list[dict] = []
        if system:
            self.messages.append({"role": "system", "content": system})
        self._srv = Server.shared(model)
        self._srv.start()

    def send(self, text: str, max_tokens: int = 200, stream: bool = False) -> str:
        self.messages.append({"role": "user", "content": text})
        trimmed = _trim(self.messages, self.ctx)
        memory_context = _memory_context(text)
        if memory_context:
            system_index = next(
                (i for i, message in enumerate(trimmed)
                 if message["role"] == "system"),
                None,
            )
            memory_message = {"role": "system", "content": memory_context}
            if system_index is None:
                trimmed.insert(0, memory_message)
            else:
                trimmed.insert(system_index + 1, memory_message)
        prompt = _format(trimmed)
        if stream:
            parts = []
            for piece in self._srv.stream(prompt, max_tokens, self.temperature):
                print(piece, end="", flush=True)
                parts.append(piece)
            print()
            reply = "".join(parts).strip()
        else:
            reply = self._srv.complete(prompt, max_tokens, self.temperature)
        if reply:
            self.messages.append({"role": "assistant", "content": reply})
        return reply

    def reset(self) -> None:
        system = [m for m in self.messages if m["role"] == "system"]
        self.messages = system

    def stop(self) -> None:
        stop()

    def __enter__(self) -> "Chat":
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
