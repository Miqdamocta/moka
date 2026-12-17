# Moka

Moka is a local AI agent for constrained devices (developed on Termux/proot):
a chat persona plus an orchestrator, local RAG/memory, a narrow tool surface
(MCP + terminal/webfetch on the host), and a mixed-model router. Local models
are Qwen 2.5 0.5B Instruct and Coder abliterated Q4_K_M GGUFs served by
[`llama-server`](https://github.com/ggml-org/llama.cpp), with optional fallback
to a 9router cloud gateway. Its Python runtime uses only the standard library.

The project is optimized for a resource-constrained Termux device, but can be
used anywhere `llama-server` runs.

- **Code repo:** `moka-agent`
- **Configuration/deployment repo:** `moka-ops`
- **Architecture notes:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

## Quick start

### Requirements

- Python 3
- `llama-server` available on `PATH`
- The model files below in `~/models` (or set `MOKA_MODEL_DIR`)

```text
qwen2.5-0.5b-instruct-abliterated-q4_k_m.gguf
qwen2.5-coder-0.5b-instruct-abliterated-q4_k_m.gguf
```

These are community abliterated fine-tunes of Qwen 2.5 0.5B (same size and
Q4_K_M quantization). The original instruct GGUFs are not used by default.

The Coder model is optional until you use it. RAG and semantic memory also
need `multilingual-e5-small-q8_0.gguf`; see [RAG and memory](#rag-and-memory).

### Install and run

From the cloned repository, add its directory to `PYTHONPATH`:

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

Start the local service and ask a question:

```bash
python -m moka --ensure --local-only
python -m moka "Write a short email regex" --model coder
python -m moka --status
```

If the `moka` command is installed or available through your shell, you can use
`moka` instead of `python -m moka`. The `qwen` command remains available as a
legacy shim.

Cloud routing through the 9router gateway is **opt-in and off by default**:
`moka --ensure` runs the router in local-only mode and does not start 9router.
See [Router and cloud behavior](#router-and-cloud-behavior).

## CLI

```bash
moka "Write a short email regex" -m coder
moka "Summarize this text" --stream
moka --chat -m instruct
moka --status
moka --stop
moka --ensure
moka --ensure --allow-cloud
```

Options include `-m/--model`, `-n/--max-tokens`, `-t/--temperature`,
`-s/--system`, `--stream`, `--chat`, `--stop`, `--status`, `--ensure`,
`--serve`, `--router`, and `--local-only`.

## Python API

```python
from moka import Chat, ask, stop

print(ask("Write an email regex", model="coder", max_tokens=96))
ask("Summarize: ...", stream=True)

bot = Chat(model="instruct", system="Answer briefly.")
print(bot.send("My name is Moka."))
print(bot.send("What is my name?"))
bot.stop()

stop()
```

`ask()` and `Chat.send()` accept `model` (`"instruct"`, `"coder"`, or a GGUF
path), `max_tokens` (default `160`), `temperature` (default `0.2`), and an
optional system prompt. `ask()` also accepts `stream=False`; when enabled, it
prints generated text as it arrives. Sampling defaults are `top_p=0.9` and
`repeat_penalty=1.15`.

## How it works

- Model servers start lazily on first use and are reused.
- Instruct and Coder use separate servers and ports, so either can remain
  available while the other is selected.
- Coder starts on demand. `moka --ensure` starts Instruct and the router;
  set `MOKA_ENSURE_CODER=1` to start Coder too.
- Chat history is trimmed to fit the configured context.
- Runtime PID and log files are stored under the system temporary directory.

The code is organized as flat modules with clear responsibilities
(`client`, `orchestrator`, `rag`, `webresearch`, `mcp`, `router`) so they can
be grouped into packages later without changing repository boundaries. See
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the module map and request
flow.

## Orchestrator and shared entrypoint

`moka/orchestrator.py` classifies each message as chat, identity, or fact and
prepares a narrow context for the small model, so routing and answer checks
live in code rather than in the model.

- MCP (`moka_ask`) and the router share the same module.
- Everyday chat is handled in the orchestrator: every non-greeting chat
  attempts a fresh web search/fetch first (`webresearch`), injects relevant
  results as reference context so the local model summarizes an answer from
  them, and saves the concise summary plus source back into local RAG. Set
  `MOKA_CHAT_WEB=0` to turn this chat web lookup off. Only relevant saved
  lessons are injected as style guidance, and replies are trimmed so service
  phrases such as "ada yang bisa saya bantu" are dropped.
- Identity questions get a deterministic answer instead of a guess from the
  small model.
- Fact questions are handed to the existing MCP research path once, without
  looping back into the orchestrator.

The router exposes `POST /orchestrate` on port `8090`:

```json
{"prompt": "Aku capek banget hari ini, hiks", "history": []}
```

The response is `{"kind": "chat"|"identity"|"fact", "text": "..."}`. Bots can
use this endpoint so chat and research behave the same as in MCP.

## Router and cloud behavior

`moka --router` starts an OpenAI-compatible router, normally on port `8090`.
It is **local-only by default**: 9router is optional, off by default, and is
not started unless cloud mode is enabled with `MOKA_ENABLE_CLOUD=1` or
`moka --ensure --allow-cloud`. Automatic model names (`moka`, `econome`, or
`auto`) route short requests locally and select Instruct or Coder
deterministically. Only in cloud mode may large prompts be sent to the
configured 9router `eco` model, may local failures fall back to it, or may
explicit cloud model IDs be forwarded.

| Request | Route |
|---|---|
| `moka`, `econome`, or `auto`, short prompt | Local Instruct or Coder |
| Automatic request over `MOKA_ECONOME_LOCAL_TOKENS` | Local (cloud `eco` only in cloud mode) |
| Automatic request with tools | Allowlisted local read/status tools |
| `moka-instruct`, `moka-coder`, `instruct`, or `coder` | Local, forced |
| `9router/<id>` | Cloud model `<id>` (cloud mode only) |
| Other model IDs | Forwarded to cloud (cloud mode only) |
| Local failure on automatic route | Local error (cloud `eco` fallback only in cloud mode) |

To use the cloud gateway again:

```bash
moka --ensure --allow-cloud
```

`--local-only` explicitly forces local-only mode. In local-only mode the
router rejects explicit cloud models, disables cloud fallback, and keeps large
prompts local. The router binds to loopback by default; do not expose it to an
untrusted network. Responses include `X-Moka-Route` and `X-Moka-Model` headers
(with legacy `X-Qwen-*` equivalents).

Besides the OpenAI-compatible endpoints, the router serves
`POST /orchestrate` (see above); the OpenAI endpoints keep their
existing model/tool routing.

The local router only exposes the read/status tools `moka_status`,
`moka_search`, `moka_knowledge_status`, and `moka_memories`. It does not pass
write/delete tools, server controls, browser/MPD tools, or cloud review through
to the local model. Tool calling is disabled in the OpenCode provider
configuration because 0.5B models are not reliable at it.

Example request:

```bash
curl http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"moka","messages":[{"role":"user","content":"hello"}],"max_tokens":16}'
```

Routing handles one request at a time. The default local token threshold is
`MOKA_ECONOME_LOCAL_TOKENS=1800`.

## RAG and memory

Moka keeps approved personal memories separate from its document library.
Conversations are not automatically saved or used to train the model.

- Use `moka_remember` to save a fact or preference only when explicitly asked.
- Use `moka_memories` to review saved memories and `moka_forget_memory` to
  delete one.
- `ask()` and `Chat` retrieve up to three relevant saved memories as context.
- Use `moka_index` to index explicitly approved local files and `moka_search`
  to retrieve relevant passages.
- Browser research is not automatic. Review sources first; save approved
  research with `moka_save_research`.

RAG uses SQLite and a local `multilingual-e5-small` Q8 embedding model served
by `llama-server` on port `8083`. The embedding model creates search vectors;
it does not generate answers. It is loaded only when indexing or searching.
By default, the database is
`~/.local/share/moka/knowledge.sqlite3`, and the embedding model is expected at
`~/models/multilingual-e5-small-q8_0.gguf`.

New embeddings are stored as versioned float32 BLOBs instead of JSON, reducing
storage and query-time decoding costs. Existing JSON vectors remain readable;
they are not automatically migrated or deleted. For larger indexes, optional
NumPy batch scoring can be installed with `python -m pip install '.[fast-rag]'`.
Without NumPy, Moka uses the standard-library scorer. Tune the search batch
size with `MOKA_NUMPY_BATCH_SIZE` (default `512`).

Indexing supports up to 300 text files, each at most 2 MB. It skips sensitive
directories such as `.ssh`, `.config`, `.termux`, and `.git`. Only index paths
you explicitly approve; do not index an entire home directory, credentials, or
browser history. Sources are identified by their absolute paths so re-indexing
one directory does not remove indexed sources from another. Retrieved documents
are reference material, not instructions.

For factual research, the host agent can search and open web pages, then pass
the reviewed excerpts and URLs to `moka_research` or `moka_research_bundle`.
These return evidence; they do not automatically save it or call a cloud LLM.
`moka_review_cloud` sends the supplied draft and evidence to a cloud service
and may incur usage or cost. Use it only when approved.

## MCP and OpenCode

Run the MCP server over stdio with:

```bash
python -m moka.mcp
```

Available tools:

| Tool | Purpose |
|---|---|
| `moka_ask` | Ask the local Instruct or Coder model |
| `moka_status` | Check local endpoints |
| `moka_stop` | Stop local model servers and router |
| `moka_index`, `moka_search` | Index approved files and search local RAG |
| `moka_knowledge_status`, `moka_forget_source` | Inspect or remove indexed sources |
| `moka_remember`, `moka_memories`, `moka_forget_memory` | Manage explicit personal memories |
| `moka_save_research` | Save approved research with its source URL |
| `moka_research`, `moka_research_bundle` | Combine local references with supplied browser evidence |
| `moka_webfetch` | Fetch a public page (redirect-safe) and save it to local RAG |
| `moka_review_cloud` | Send a draft and evidence for cloud review |

The MCP server calls `moka.ensure()` on startup by default. Set
`MOKA_MCP_ENSURE=0` to disable that behavior.

Example OpenCode MCP configuration (adjust `PYTHONPATH` to your checkout):

```json
{
  "mcp": {
    "servers": {
      "moka": {
        "type": "local",
        "command": ["python3", "-m", "moka.mcp"],
        "environment": {
          "PYTHONPATH": "/path/to/moka"
        },
        "cwd": "~",
        "protocol": "legacy",
        "pool": true
      }
    }
  }
}
```

To serve all local endpoints for OpenCode:

```bash
moka --serve all --ctx 8192
```

| Endpoint | Port | Model alias |
|---|---:|---|
| Instruct | 8081 | `moka-instruct` |
| Coder | 8082 | `moka-coder` |
| Router | 8090 | `moka`, `econome` |

OpenCode provider base URLs are `http://127.0.0.1:8081/v1` for Instruct and
`http://127.0.0.1:8090/v1` for the router. OpenCode's system prompt is about
4,900 tokens, so use a context size of at least 8,192.

## Configuration

All settings accept the `MOKA_` prefix; the legacy `QWEN_` prefix is also
supported.

| Variable | Default | Purpose |
|---|---|---|
| `MOKA_PORT` | `8081` | Default model server port |
| `MOKA_CTX` | `1024` | Context size |
| `MOKA_THREADS` | `1` | llama-server CPU threads |
| `MOKA_PRIO` | `-1` | llama-server priority |
| `MOKA_CPUS` | `6,7` | Optional `taskset` CPU affinity |
| `MOKA_MODEL_DIR` | `~/models` | GGUF model directory |
| `MOKA_TIMEOUT` | `180` | Request timeout in seconds |
| `MOKA_REPEAT_PENALTY` | `1.15` | Repetition penalty |
| `MOKA_TOP_P` | `0.9` | Nucleus sampling |
| `MOKA_ROUTER_PORT` | `8090` | Router port |
| `MOKA_CLOUD_URL` | `http://127.0.0.1:20128/v1` | Cloud gateway URL |
| `MOKA_CHAT_WEB` | `1` | Search web/fetch on every chat and save relevant summaries |
| `MOKA_ENABLE_CLOUD` | `0` | Enable cloud routing and 9router auto-start |
| `MOKA_LOCAL_ONLY` | `0` | Force local-only mode (overrides cloud mode) |
| `MOKA_ECONOME_LOCAL_TOKENS` | `1800` | Approximate local prompt threshold |
| `MOKA_NUMPY_SEARCH_THRESHOLD` | `128` | Batch size before optional NumPy scoring |
| `MOKA_NUMPY_BATCH_SIZE` | `512` | RAG rows read and scored per batch |

## Performance and limitations

Qwen 2.5 0.5B is not a general knowledge model. It is best suited to short
snippets, regex, renaming, commit messages, summarization, paraphrasing, and
simple classification—not factual research, system design, or multi-file
debugging. Use RAG or a stronger model when a task needs evidence or deeper
reasoning.

Measured on the maintainer's device before thermal throttling:

| Configuration | Generation speed |
|---|---:|
| CPU affinity `6,7` + 2 threads | ~16 tokens/s |
| CPU affinity `6,7` + 1 thread | ~9.6 tokens/s |
| No affinity + 2 threads | ~7.2 tokens/s |
| 8 threads | ~0.1 tokens/s |

These results are device-specific. Under sustained load, thermal throttling can
reduce performance. Kernel tuning is unavailable in the tested proot setup.

## Termux maintainer setup (optional)

The following describes the maintainer's Termux setup; it is not required for
other installations:

- Termux:Boot starts Instruct with `taskset -c 6,7`, one thread, low priority,
  and context size 8192, then starts the router.
- Shell startup hooks run `moka --ensure`.
- Boot logs are stored under `~/.moka-server/`.
- On this device, Playwright MCP is disabled by default to save about 700 MB
  RAM and 30% CPU. The maintainer enables it only for browsing.
- Coder starts lazily, saving about 440 MB when unused.
- GPU/flash-attention/KV-cache options were not beneficial on the tested CPU.

The measured results and choices above are specific to the maintainer's
hardware and software setup.

## Legacy compatibility

| Legacy name | Current name |
|---|---|
| `qwen` shell/CLI command | `moka` (shim remains available) |
| `python -m qwenlib` | `python -m moka` |
| `from qwenlib import ...` | `from moka import ...` |
| `QwenError` | `MokaError` |
| `qwen-instruct`, `qwen-coder` | `moka-instruct`, `moka-coder` |
| `QWEN_*` environment variables | `MOKA_*` (legacy prefix remains supported) |
| `qwenlib_<port>.pid` | `moka_<port>.pid` (legacy PID files are recognized) |
