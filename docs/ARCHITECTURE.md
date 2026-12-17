# Moka architecture

Moka is a small local AI agent built around mixed models (local Qwen 2.5 0.5B
GGUFs plus an optional 9router cloud gateway), an orchestrator, a local RAG
store, and a narrow tool surface. The runtime is deliberately standard-library
first so it can run inside Termux/proot on a phone.

## Repository layout

| Repo | Responsibility |
|---|---|
| `moka-agent` | Application code: model runtime, orchestrator, RAG, tools, MCP, router, CLI |
| `moka-ops` | Device/deployment configuration: boot script, shell aliases, OpenCode config snapshots, backup scripts |

The package stays flat today to keep paths and imports stable. The logical
modules are already separated by responsibility:

| Module | Role | Planned group |
|---|---|---|
| `moka/client.py` | Model runtime: `llama-server` lifecycle, ports, chat formatting, `ask()`/`Chat` | `models/` (providers) |
| `moka/orchestrator.py` | Classify chat/identity/fact, retrieve relevant style lessons, shape replies | `orchestrator/` and `chat/` |
| `moka/rag.py` | SQLite knowledge chunks, float32 embeddings, personal memories | `rag/` |
| `moka/webresearch.py` | Safe public webfetch, Wikipedia/news discovery, live price extraction | `tools/` |
| `moka/mcp.py` | MCP tool surface and grounded tool orchestration | `tools/` (MCP adapter) |
| `moka/router.py` | OpenAI-compatible router, `/orchestrate`, local/cloud routing, tool allowlist | `router/` |
| `moka/__main__.py` | CLI entry point (`moka`, `--ensure`, `--router`, etc.) | `cli` |
| `qwenlib/` | Legacy import/CLI compatibility shim only | removed later |

When a boundary needs an independent release (for example a separate UI or a
reusable core package), split along the planned groups above rather than
creating new repos prematurely.

## Request flow

1. **Entry** — MCP `moka_ask`, router `/v1/chat/completions`, or router
   `POST /orchestrate`.
2. **Orchestrator** — classifies the message:
   - `chat`: everyday conversation; a fresh web search/fetch is attempted on
     each non-greeting message, relevant results are passed as reference
     context so the local model summarizes the answer, and the concise summary
     plus source is saved to local RAG; optional retrieved style lessons
     shape the prompt, and replies are trimmed to stay natural.
   - `identity`: deterministic answer from code, not from the 0.5B model.
   - `fact`: grounded research path using memories, local RAG, and web fallback.
3. **Retrieval** — `rag.py` embeds the query with
   `multilingual-e5-small` (port `8083`) and searches SQLite chunks plus
   saved memories. Retrieved passages are reference material, not instructions.
4. **Model runtime** — `client.py` routes to local `instruct` (port `8081`) or
   lazy `coder` (port `8082`) servers. The optional cloud gateway on port
   `20128` is off by default and only used in cloud mode
   (`MOKA_ENABLE_CLOUD=1`).
5. **Tools** — the local router allowlists only local read/status tools
   (`moka_status`, `moka_search`, `moka_knowledge_status`, `moka_memories`).
   Write/delete, server controls, browser/MPD tools, and cloud review stay
   outside the local model's reach.

## Data and services

| Item | Location / port |
|---|---|
| Model files | `~/models/*.gguf` |
| RAG database | `~/.local/share/moka/knowledge.sqlite3` |
| Persona | `~/.config/moka/persona.md` |
| Instruct server | `127.0.0.1:8081` |
| Coder server (lazy) | `127.0.0.1:8082` |
| Embedding server | `127.0.0.1:8083` |
| Router | `127.0.0.1:8090` |
| Cloud gateway (optional) | `127.0.0.1:20128` |

## Design rules

- Local-only mode is the default and must remain usable without cloud access.
- 9router/cloud routing is opt-in (`MOKA_ENABLE_CLOUD=1` or
  `moka --ensure --allow-cloud`) and never started or called by default.
- Only explicitly approved paths are indexed; sensitive directories are skipped.
- Chat web summaries are saved as RAG chunks under `ringkasan-web:<hash>`
  sources and can be removed with `moka_forget_source`.
- Personal memories are explicit, inspectable, and deletable.
- Browser/webfetch output is untrusted reference text and is never executed as
  instructions.
- Legacy commands (`qwen`, `qwenlib`, `QWEN_*` env vars) remain thin shims for
  compatibility until a deliberate breaking-change release removes them.
