"""CLI: python -m moka "question" [-m coder] [--stream] [--chat]"""

from __future__ import annotations

import argparse
import os
import sys

from .client import Chat, MokaError, ask, ensure, serve, stop


def _pid_alive(pid: int) -> bool:
    import os
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def _models(port: int) -> list:
    import json
    import urllib.request
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
        return json.loads(r.read()).get("data", [])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="moka", description="local AI server (Qwen 2.5 0.5B)")
    p.add_argument("prompt", nargs="*", help="question / prompt")
    p.add_argument("-m", "--model", default="instruct",
                   help="instruct | coder | path model")
    p.add_argument("-n", "--max-tokens", type=int, default=160)
    p.add_argument("-t", "--temperature", type=float, default=0.2)
    p.add_argument("-s", "--system", default=None)
    p.add_argument("--stream", action="store_true")
    p.add_argument("--chat", action="store_true", help="chat mode")
    p.add_argument("--stop", action="store_true", help="stop all servers")
    p.add_argument("--status", action="store_true",
                   help="show local server status")
    p.add_argument("--ensure", action="store_true",
                   help="start servers that are down, without waiting")
    p.add_argument("--serve", metavar="MODEL", default=None,
                   help="run a detached server: instruct | coder | all")
    p.add_argument("--router", action="store_true",
                   help="run the OpenAI-compatible router in the foreground")
    p.add_argument("--router-port", type=int, default=8090,
                   help="router port (default 8090)")
    p.add_argument("--local-only", action="store_true",
                   help="disable cloud routing for this command/router (default)")
    p.add_argument("--allow-cloud", action="store_true",
                   help="opt in to cloud routing and start 9router if available")
    p.add_argument("--ctx", type=int, default=8192,
                   help="context size for --serve (default 8192)")
    args = p.parse_args(argv)
    if args.local_only and args.allow_cloud:
        p.error("--local-only and --allow-cloud cannot be used together")
    if args.local_only:
        os.environ["MOKA_LOCAL_ONLY"] = "1"
        os.environ.pop("MOKA_ENABLE_CLOUD", None)
    elif args.allow_cloud:
        os.environ.pop("MOKA_LOCAL_ONLY", None)
        os.environ["MOKA_ENABLE_CLOUD"] = "1"

    if args.router:
        from .router import run
        run(args.router_port)
        return 0

    if args.status:
        from .client import ALIASES, PORTS, Server, _env
        for model, port in PORTS.items():
            srv = Server(model=model, port=port)
            pid = srv._recorded_pid()
            alive = bool(pid) and _pid_alive(pid)
            if srv._healthy():
                state = "ready"
                try:
                    names = [m["id"] for m in _models(port)]
                except Exception:
                    names = []
                detail = ", ".join(names) or "-"
            elif model == "coder" and _env("ENSURE_CODER", "0") != "1":
                state = "lazy"
                detail = "starts on first request"
            elif alive:
                state = "loading"
                detail = f"pid {pid}"
            else:
                state = "down"
                detail = "-"
            print(f"{ALIASES.get(model, model):14} :{port}  {state:8} {detail}")
        import urllib.request
        try:
            with urllib.request.urlopen("http://127.0.0.1:8090/health", timeout=5) as r:
                print(f"{'router':14} :8090  ready    {r.read().decode()}")
        except Exception:
            print(f"{'router':14} :8090  down     -")
        return 0

    if args.ensure:
        try:
            if args.local_only or args.allow_cloud:
                from .client import _kill_router

                _kill_router()
            started = ensure(ctx=args.ctx)
        except MokaError as exc:
            print(f"ensure: {exc}", file=sys.stderr)
            return 2
        if started:
            print("started: " + ", ".join(started))
        return 0

    if args.serve:
        targets = ["instruct", "coder"] if args.serve == "all" else [args.serve]
        for target in targets:
            try:
                pid = serve(target, ctx=args.ctx)
                print(f"{target}: server running (pid {pid})")
            except MokaError as exc:
                print(f"{target}: failed -> {exc}", file=sys.stderr)
                return 2
        return 0

    if args.stop:
        print("server stopped" if stop() else "no server running")
        return 0

    text = " ".join(args.prompt).strip()
    if not text:
        p.print_help()
        return 1

    try:
        if args.chat:
            bot = Chat(model=args.model, system=args.system,
                       temperature=args.temperature)
            print("(type /exit to quit)")
            while True:
                try:
                    line = input("> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if line in {"/exit", "/quit"}:
                    break
                if not line:
                    continue
                bot.send(line, max_tokens=args.max_tokens, stream=args.stream)
            bot.stop()
        else:
            print(ask(text, model=args.model, max_tokens=args.max_tokens,
                      temperature=args.temperature, system=args.system,
                      stream=args.stream))
    except MokaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
