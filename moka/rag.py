"""Small local RAG store backed by SQLite and a llama.cpp embedding endpoint."""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import os
import re
import socket
import struct
import time
import urllib.error
import urllib.request
from pathlib import Path

from .client import MokaError, _env, _reap_port

HOME = Path.home()
DB_PATH = Path(_env("RAG_DB") or HOME / ".local/share/moka/knowledge.sqlite3").expanduser()


def _default_embed_model() -> Path:
    candidates = [
        HOME / "models/multilingual-e5-small-q8_0.gguf",
        Path("/data/data/com.termux/files/home/models/multilingual-e5-small-q8_0.gguf"),
    ]
    return next((path for path in candidates if path.is_file()), candidates[0])


EMBED_MODEL = Path(_env("EMBED_MODEL") or _default_embed_model()).expanduser()
EMBED_PORT = int(_env("EMBED_PORT", "8083"))
CHUNK_CHARS = int(_env("RAG_CHUNK_CHARS", "900"))
CHUNK_OVERLAP = int(_env("RAG_CHUNK_OVERLAP", "120"))
MAX_FILE_BYTES = int(_env("RAG_MAX_FILE_BYTES", str(2 * 1024 * 1024)))
MAX_INDEX_FILES = int(_env("RAG_MAX_INDEX_FILES", "300"))
NUMPY_SEARCH_THRESHOLD = int(_env("RAG_NUMPY_SEARCH_THRESHOLD", "128"))
NUMPY_BATCH_SIZE = int(_env("RAG_NUMPY_BATCH_SIZE", "512"))
_VECTOR_MAGIC = b"MOKA\x00F32\x01"
_TEXT_SUFFIXES = {
    ".txt", ".md", ".rst", ".py", ".js", ".ts", ".tsx", ".jsx", ".json",
    ".toml", ".yaml", ".yml", ".sh", ".html", ".css", ".sql", ".xml", ".csv",
}


def _connect():
    import sqlite3

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH, timeout=20)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute(
        """CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY,
            source TEXT NOT NULL,
            digest TEXT NOT NULL,
            part INTEGER NOT NULL,
            text TEXT NOT NULL,
            vector BLOB NOT NULL,
            UNIQUE(source, digest, part)
        )"""
    )
    db.execute("CREATE INDEX IF NOT EXISTS chunks_source ON chunks(source)")
    db.execute(
        """CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY,
            category TEXT NOT NULL DEFAULT 'general',
            text TEXT NOT NULL,
            vector BLOB NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )"""
    )
    db.commit()
    return db


def _port_open(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", port)) == 0


_EMBEDDER_READY = False
_SEARCH_CACHE: dict = {"key": None, "rows": [], "matrix": None}


def _start_embedder() -> None:
    global _EMBEDDER_READY
    if _port_open(EMBED_PORT):
        _EMBEDDER_READY = True
        return
    # No listener: anything still named llama-server on this port crashed
    # without exiting and would otherwise linger forever holding memory.
    _reap_port(EMBED_PORT)
    if not EMBED_MODEL.is_file():
        raise MokaError(
            f"embedding model missing: {EMBED_MODEL}; set MOKA_EMBED_MODEL"
        )
    import shutil
    import subprocess
    import tempfile
    import time

    exe = shutil.which("llama-server")
    if not exe:
        raise MokaError("llama-server not found")
    log_path = Path(tempfile.gettempdir()) / f"moka_embed_{EMBED_PORT}.log"
    pid_path = Path(tempfile.gettempdir()) / f"moka_embed_{EMBED_PORT}.pid"
    cmd = [
        exe, "-m", str(EMBED_MODEL), "--embeddings", "-c", "512",
        "-t", "1", "--prio", "-1", "--port", str(EMBED_PORT),
        "--host", "127.0.0.1",
    ]
    cpus = _env("CPUS", "6,7")
    taskset = shutil.which("taskset")
    if taskset and cpus:
        cmd = [taskset, "-c", cpus, *cmd]
    log = open(log_path, "ab")
    proc = subprocess.Popen(cmd, stdout=log, stderr=log, start_new_session=True)
    pid_path.write_text(str(proc.pid))
    deadline = time.monotonic() + float(_env("EMBED_START_TIMEOUT", "90"))
    while time.monotonic() < deadline:
        if _port_open(EMBED_PORT):
            _EMBEDDER_READY = True
            return
        if proc.poll() is not None:
            break
        time.sleep(0.5)
    try:
        proc.terminate()
    except OSError:
        pass
    try:
        tail = log_path.read_text(errors="replace").splitlines()[-10:]
    except OSError:
        tail = []
    raise MokaError("embedding server failed to start:\n" + "\n".join(tail))


def embed(text: str, *, query: bool = False) -> list[float]:
    global _EMBEDDER_READY
    # E5 models expect these prefixes for retrieval.
    value = ("query: " if query else "passage: ") + text
    payload = json.dumps({"input": value, "model": "multilingual-e5-small"}).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{EMBED_PORT}/v1/embeddings",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    last_error = None
    for attempt in range(5):
        if not _EMBEDDER_READY:
            _start_embedder()
        try:
            with urllib.request.urlopen(req, timeout=60) as response:
                data = json.loads(response.read())
            return data["data"][0]["embedding"]
        except (urllib.error.URLError, KeyError, IndexError, ValueError) as exc:
            last_error = exc
            if isinstance(exc, urllib.error.URLError):
                # The server may have restarted between calls: re-check port once.
                _EMBEDDER_READY = False
            if isinstance(exc, urllib.error.HTTPError) and exc.code not in (429, 502, 503, 504):
                break
            time.sleep(0.4 * (attempt + 1))
    raise MokaError(f"embedding request failed: {last_error}") from last_error


def _chunks(text: str):
    text = text.replace("\r\n", "\n").replace("\x00", "").strip()
    if not text:
        return
    start = 0
    while start < len(text):
        end = min(start + CHUNK_CHARS, len(text))
        if end < len(text):
            boundary = max(text.rfind("\n\n", start, end), text.rfind("\n", start, end))
            if boundary > start + CHUNK_CHARS // 2:
                end = boundary
        part = text[start:end].strip()
        if part:
            yield part
        if end >= len(text):
            break
        start = max(start + 1, end - CHUNK_OVERLAP)


def _source_name(path: Path, root: Path) -> str:
    # Absolute source IDs avoid collisions between directories containing
    # identically named files and let re-indexing delete only its own tree.
    return path.resolve().as_posix()


def _store_chunks(db, source: str, text: str) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    exists = db.execute(
        "SELECT 1 FROM chunks WHERE source=? AND digest=? LIMIT 1",
        (source, digest),
    ).fetchone()
    if exists:
        return 0
    pieces = list(_chunks(text))
    vectors = [embed(piece) for piece in pieces]
    db.execute("DELETE FROM chunks WHERE source=?", (source,))
    db.executemany(
        "INSERT INTO chunks(source,digest,part,text,vector) VALUES(?,?,?,?,?)",
        [
            (source, digest, i, piece,
             _pack_vector(vector))
            for i, (piece, vector) in enumerate(zip(pieces, vectors))
        ],
    )
    return len(pieces)


def _pack_vector(vector: list[float]) -> bytes:
    """Store vectors as versioned little-endian float32 to reduce I/O."""
    return _VECTOR_MAGIC + struct.pack(f"<{len(vector)}f", *vector)


def _unpack_vector(raw: bytes) -> tuple[float, ...]:
    """Read current binary vectors and legacy JSON vectors without migration."""
    if raw.startswith(_VECTOR_MAGIC):
        payload = raw[len(_VECTOR_MAGIC):]
        if len(payload) % 4:
            raise ValueError("invalid float32 vector payload")
        return struct.unpack(f"<{len(payload) // 4}f", payload)
    return tuple(json.loads(raw))


def _numpy_batch_scores(raw_vectors: list[bytes], qvec: list[float]):
    """Return vectorized cosine scores, or None when NumPy/data is unsuitable."""
    if len(raw_vectors) < NUMPY_SEARCH_THRESHOLD:
        return None
    try:
        import numpy as np
    except Exception:
        # NumPy is optional; broken/missing native wheels use the stdlib path.
        return None
    try:
        if not all(raw.startswith(_VECTOR_MAGIC) for raw in raw_vectors):
            return None
        payloads = [raw[len(_VECTOR_MAGIC):] for raw in raw_vectors]
        if not payloads or len({len(payload) for payload in payloads}) != 1:
            return None
        dimension = len(payloads[0]) // 4
        if dimension == 0 or len(payloads[0]) != dimension * 4 or dimension != len(qvec):
            return None
        matrix = np.frombuffer(b"".join(payloads), dtype="<f4").reshape(-1, dimension)
        query = np.asarray(qvec, dtype=np.float32)
        query_norm = float(np.sqrt(np.einsum("i,i->", query, query))) or 1.0
        dots = np.einsum("ij,j->i", matrix, query)
        norms = np.sqrt(np.einsum("ij,ij->i", matrix, matrix))
        norms[norms == 0] = 1.0
        return (dots / (query_norm * norms)).tolist()
    except (TypeError, ValueError, OverflowError):
        return None


def index_path(path: str, *, replace: bool = True) -> tuple[int, str]:
    target = Path(path).expanduser().resolve()
    if not target.exists():
        raise MokaError(f"path not found: {target}")
    if target.is_dir() and any(
        part in {".ssh", ".gnupg", ".config", ".termux"} for part in target.parts
    ):
        raise MokaError("refusing to index sensitive configuration directories")
    if target.is_file():
        files = [target]
        root = target.parent
    else:
        root = target
        files = []
        for p in target.rglob("*"):
            if p.is_dir() and p.name in {
                ".ssh", ".gnupg", ".config", ".termux", ".git", "__pycache__"
            }:
                continue
            if any(
                part in {".ssh", ".gnupg", ".config", ".termux", ".git", "__pycache__"}
                for part in p.relative_to(root).parts[:-1]
            ):
                continue
            if p.is_file() and p.suffix.lower() in _TEXT_SUFFIXES:
                files.append(p)
                if len(files) >= MAX_INDEX_FILES:
                    break
        files.sort()
    db = _connect()
    indexed = 0
    try:
        for file in files:
            try:
                if file.stat().st_size > MAX_FILE_BYTES:
                    continue
                text = file.read_text(encoding="utf-8", errors="replace")
                if not text.strip():
                    continue
                source = _source_name(file, root)
                if not replace and db.execute(
                    "SELECT 1 FROM chunks WHERE source=? LIMIT 1", (source,)
                ).fetchone():
                    continue
                indexed += _store_chunks(db, source, text)
            except (OSError, UnicodeError):
                continue
        if target.is_dir() and replace:
            root_prefix = root.as_posix().rstrip("/") + "/"
            existing = {
                row[0] for row in db.execute("SELECT DISTINCT source FROM chunks")
                if row[0].startswith(root_prefix)
            }
            current = {_source_name(file, root) for file in files}
            removed = existing - current
            if removed:
                db.executemany(
                    "DELETE FROM chunks WHERE source=?",
                    [(source,) for source in removed],
                )
        db.commit()
    finally:
        db.close()
    return indexed, str(DB_PATH)


def _db_signature() -> tuple:
    """Cheap change detector for SQLite + WAL files (cache invalidation key)."""
    paths = [DB_PATH, Path(str(DB_PATH) + "-wal")]
    signature = []
    for path in paths:
        try:
            stat = path.stat()
            signature.append((str(path), stat.st_mtime_ns, stat.st_size))
        except OSError:
            signature.append((str(path), 0, 0))
    return tuple(signature)


def _cached_rows() -> tuple[list[tuple], object | None]:
    """Load chunk rows once per DB version; cache a normalized numpy matrix if possible."""
    key = _db_signature()
    if _SEARCH_CACHE.get("key") == key:
        return _SEARCH_CACHE["rows"], _SEARCH_CACHE["matrix"]

    db = _connect()
    try:
        rows = db.execute("SELECT source,part,text,vector FROM chunks").fetchall()
    finally:
        db.close()

    matrix = None
    if len(rows) >= NUMPY_SEARCH_THRESHOLD:
        try:
            import numpy as np

            raw_vectors = [row[3] for row in rows]
            if all(raw.startswith(_VECTOR_MAGIC) for raw in raw_vectors):
                payloads = [raw[len(_VECTOR_MAGIC):] for raw in raw_vectors]
                if payloads and len({len(p) for p in payloads}) == 1:
                    dimension = len(payloads[0]) // 4
                    if dimension and len(payloads[0]) == dimension * 4:
                        matrix = np.frombuffer(
                            b"".join(payloads), dtype="<f4"
                        ).reshape(-1, dimension).astype(np.float32, copy=True)
                        norms = np.sqrt(np.einsum("ij,ij->i", matrix, matrix))
                        norms[norms == 0] = 1.0
                        matrix /= norms[:, None]
        except Exception:
            matrix = None

    _SEARCH_CACHE.update(key=key, rows=rows, matrix=matrix)
    return rows, matrix


def search(query: str, limit: int = 5, qvec: list[float] | None = None) -> list[dict]:
    query = query.strip()
    if not query:
        raise MokaError("query is required")
    limit = max(1, min(int(limit), 10))
    if qvec is None:
        qvec = embed(query, query=True)
    qnorm = math.sqrt(sum(v * v for v in qvec)) or 1.0
    rows, matrix = _cached_rows()
    if matrix is not None and getattr(matrix, "shape", (0,))[-1] == len(qvec):
        import numpy as np

        query_array = np.asarray(qvec, dtype=np.float32)
        scores = (matrix @ query_array / qnorm).tolist()
    else:
        scores = None
    top = []
    position = 0
    for position, row in enumerate(rows):
        if scores is not None:
            score = scores[position]
        else:
            vec = _unpack_vector(row[3])
            dot = sum(a * b for a, b in zip(qvec, vec))
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            score = dot / (qnorm * norm)
        result = {
            "source": row[0],
            "part": row[1],
            "text": row[2],
            "score": score,
        }
        entry = (score, -position, result)
        if len(top) < limit:
            heapq.heappush(top, entry)
        elif entry[:2] > top[0][:2]:
            heapq.heapreplace(top, entry)
    top.sort(reverse=True)
    return [entry[2] for entry in top]


def stats() -> dict:
    db = _connect()
    try:
        chunks, sources = db.execute(
            "SELECT COUNT(*), COUNT(DISTINCT source) FROM chunks"
        ).fetchone()
        memories = db.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    finally:
        db.close()
    return {
        "chunks": chunks,
        "sources": sources,
        "memories": memories,
        "database": str(DB_PATH),
    }


def forget(source: str) -> int:
    db = _connect()
    try:
        cur = db.execute("DELETE FROM chunks WHERE source=?", (source,))
        db.commit()
        return cur.rowcount
    finally:
        db.close()


def index_text(text: str, source: str) -> tuple[int, str]:
    """Index explicitly supplied text (for approved browser/cloud sources)."""
    text = text.strip()
    source = source.strip()
    if not text or not source:
        raise MokaError("text and source are required")
    db = _connect()
    try:
        count = _store_chunks(db, source, text)
        db.commit()
    finally:
        db.close()
    return count, str(DB_PATH)


def remember(text: str, category: str = "general") -> int:
    """Persist an explicitly approved personal memory."""
    text = text.strip()
    category = category.strip() or "general"
    if not text:
        raise MokaError("memory text is required")
    vector = embed(text)
    db = _connect()
    try:
        cur = db.execute(
            "INSERT INTO memories(category,text,vector) VALUES(?,?,?)",
            (category, text, _pack_vector(vector)),
        )
        db.commit()
        return int(cur.lastrowid)
    finally:
        db.close()


def list_memories(limit: int = 100) -> list[dict]:
    db = _connect()
    try:
        rows = db.execute(
            "SELECT id,category,text,created_at FROM memories ORDER BY id DESC LIMIT ?",
            (max(1, min(int(limit), 500)),),
        ).fetchall()
        return [
            {"id": row[0], "category": row[1], "text": row[2], "created_at": row[3]}
            for row in rows
        ]
    finally:
        db.close()


def search_memories(query: str, limit: int = 5,
                    qvec: list[float] | None = None) -> list[dict]:
    query = query.strip()
    if not query:
        return []
    db = _connect()
    try:
        count = db.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        if not count:
            return []
        rows = db.execute(
            "SELECT id,category,text,vector FROM memories"
        ).fetchall()
    finally:
        db.close()
    if qvec is None:
        qvec = embed(query, query=True)
    qnorm = math.sqrt(sum(v * v for v in qvec)) or 1.0
    results = []
    batch_size = max(1, NUMPY_BATCH_SIZE)
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        scores = _numpy_batch_scores([row[3] for row in batch], qvec)
        if scores is None:
            scores = []
            for row in batch:
                vec = _unpack_vector(row[3])
                norm = math.sqrt(sum(v * v for v in vec)) or 1.0
                scores.append(sum(a * b for a, b in zip(qvec, vec)) / (qnorm * norm))
        results.extend(
            {
                "id": row[0], "category": row[1], "text": row[2], "score": score
            }
            for row, score in zip(batch, scores)
        )
    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:max(1, min(int(limit), 10))]


def search_with_memories(query: str, chunk_limit: int = 5,
                         memory_limit: int = 5) -> tuple[list[dict], list[dict]]:
    """Run chunk + memory retrieval with a single query embedding."""
    query = query.strip()
    if not query:
        raise MokaError("query is required")
    qvec = embed(query, query=True)
    return (
        search(query, chunk_limit, qvec=qvec),
        search_memories(query, memory_limit, qvec=qvec),
    )


def forget_memory(memory_id: int) -> bool:
    db = _connect()
    try:
        cur = db.execute("DELETE FROM memories WHERE id=?", (int(memory_id),))
        db.commit()
        return cur.rowcount > 0
    finally:
        db.close()
