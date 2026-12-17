#!/usr/bin/env python3
"""Seed coding lessons/code into local RAG and run a small coding eval.

Usage:
    python experiments/teach_coding.py index /path/to/repo
    python experiments/teach_coding.py lessons
    python experiments/teach_coding.py eval
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moka import rag  # noqa: E402

HERE = Path(__file__).resolve().parent
LESSONS = HERE / "coding_lessons.jsonl"
EVAL = HERE / "coding_eval.jsonl"


def _load(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def cmd_index(args) -> int:
    count, db = rag.index_path(args.path)
    print(f"indexed {count} chunks into {db}")
    return 0


def cmd_lessons(args) -> int:
    existing = {item["text"] for item in rag.list_memories(500)}
    added = 0
    for row in _load(Path(args.file)):
        messages = row.get("messages") or []
        if len(messages) < 2:
            continue
        question = messages[0].get("content", "").strip()
        answer = messages[1].get("content", "").strip()
        text = f"Contoh coding — Tanya: {question} Jawab: {answer}"
        if text in existing:
            continue
        rag.remember(text, args.category)
        added += 1
    print(f"added {added} lessons as category '{args.category}'")
    return 0


def cmd_eval(args) -> int:
    from moka.client import ask

    rows = _load(Path(args.file))
    passed = 0
    for row in rows:
        prompt = row["prompt"]
        from moka.orchestrator import CHAT_RULES

        system = CHAT_RULES + (
            " Jawab jujur. Kalau tidak tahu, bilang belum tahu; jangan mengarang "
            "fakta atau angka."
        )
        reply = ask(
            prompt, model=args.model, max_tokens=200,
            system=system, use_memories=True,
        )
        lowered = reply.lower()
        required = [term.lower() for term in row.get("must_include", [])]
        any_of = [term.lower() for term in row.get("must_include_any", [])]
        forbidden = [term.lower() for term in row.get("must_not_include", [])]
        ok = all(term in lowered for term in required)
        ok = ok and (not any_of or any(term in lowered for term in any_of))
        ok = ok and not any(term in lowered for term in forbidden)
        if "max_chars" in row:
            ok = ok and len(reply) <= int(row["max_chars"])
        passed += int(ok)
        print(("PASS" if ok else "FAIL"), prompt)
        if not ok and args.verbose:
            print("  reply:", reply[:300])
    print(f"score: {passed}/{len(rows)}")
    return 0 if passed == len(rows) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    index = sub.add_parser("index", help="index a code directory into local RAG")
    index.add_argument("path")
    index.set_defaults(func=cmd_index)

    lessons = sub.add_parser("lessons", help="save examples as memories")
    lessons.add_argument("--category", default="coding")
    lessons.add_argument("--file", default=str(LESSONS))
    lessons.set_defaults(func=cmd_lessons)

    evaluate = sub.add_parser("eval", help="run a fixed eval set")
    evaluate.add_argument("--model", default="instruct")
    evaluate.add_argument("--file", default=str(EVAL))
    evaluate.add_argument("-v", "--verbose", action="store_true")
    evaluate.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
