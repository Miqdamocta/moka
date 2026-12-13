"""moka - local client for the Qwen 2.5 0.5B model via llama-server.

The project is called ``moka``; the weights it runs are Alibaba's Qwen 2.5
0.5B (Apache-2.0). Qwen is a trademark of its owner and is referenced here
only to describe the model.

Example:
    from moka import ask, Chat

    print(ask("Write a regex for an email", model="coder"))

    bot = Chat(model="coder")
    print(bot.send("Make a Python function that reverses a string"))
    bot.stop()

This device has 6 little cores (cpu0-5) and 2 big cores (cpu6-7).
Benchmarks favour 2 threads pinned to cpu6-7.
That configuration is applied automatically; override via MOKA_CPUS /
MOKA_THREADS (legacy QWEN_CPUS / QWEN_THREADS still work).
"""

from .client import (
    ALIASES, LEGACY_ALIASES, PORTS, Chat, MokaError, Server, ask, ensure,
    ensure_model, serve, stop,
)

# legacy names
QwenError = MokaError

__all__ = [
    "ask", "Chat", "Server", "MokaError", "QwenError", "ensure", "serve",
    "stop", "ensure_model", "ALIASES", "LEGACY_ALIASES", "PORTS",
]
__version__ = "0.2.0"
