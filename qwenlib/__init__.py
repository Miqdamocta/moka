"""qwenlib - local client for Qwen 0.5B models via llama-server.

Contoh:
    from qwenlib import ask, Chat

    print(ask("Write a regex for an email", model="coder"))

    bot = Chat(model="coder")
    print(bot.send("Buat fungsi Python membalik string"))
    print(bot.send("Now make a version without slicing"))
    bot.stop()

This device has 6 little cores (cpu0-5) and 2 big cores (cpu6-7).
Benchmark menunjukkan konfigurasi terbaik: 2 thread dipin ke cpu6-7.
That configuration is applied automatically; override via QWEN_CPUS / QWEN_THREADS.
"""

from .client import Chat, QwenError, Server, ask, ensure, serve, stop

__all__ = ["ask", "Chat", "Server", "QwenError", "ensure", "serve", "stop"]
__version__ = "0.1.0"
