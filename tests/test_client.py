import io
import json
import importlib
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch
from http.server import ThreadingHTTPServer

from moka.client import (
    PORTS, Server, _llama_pids, _memory_context, _port_from_argv,
)
from moka import client as client_module
from moka import rag
from moka.router import Handler, _compact_tool_messages, plan


class PackageCompatibilityTests(unittest.TestCase):
    def test_runtime_modules_import_without_third_party_python_packages(self):
        for module in ("moka", "moka.client", "moka.rag", "moka.router", "moka.mcp"):
            with self.subTest(module=module):
                importlib.import_module(module)


class ServerSharingTests(unittest.TestCase):
    def setUp(self):
        self.instances = Server._instances
        self.instance = Server._instance
        self.instance_model = Server._instance_model
        Server._instances = {}
        Server._instance = None
        Server._instance_model = None

    def tearDown(self):
        Server._instances = self.instances
        Server._instance = self.instance
        Server._instance_model = self.instance_model

    def test_models_keep_separate_servers_and_ports(self):
        with patch.object(Server, "start"):
            instruct = Server.shared("instruct")
            coder = Server.shared("coder")
            instruct_again = Server.shared("instruct")

        self.assertIs(instruct, instruct_again)
        self.assertIsNot(instruct, coder)
        self.assertEqual(instruct.port, PORTS["instruct"])
        self.assertEqual(coder.port, PORTS["coder"])
        self.assertEqual(set(Server._instances), {"instruct", "coder"})

    def test_changing_models_does_not_stop_previous_server(self):
        with patch.object(Server, "start"), patch.object(Server, "stop") as stop:
            instruct = Server.shared("instruct")
            Server.shared("coder")

        stop.assert_not_called()
        self.assertIn("instruct", Server._instances)
        self.assertIs(Server._instances["instruct"], instruct)


class AskHistoryFormattingTests(unittest.TestCase):
    def test_history_is_included_in_single_user_turn(self):
        from moka.client import _format

        prompt = _format(
            [
                {"role": "system", "content": "Persona"},
                {"role": "user", "content": "Apa kabar?"},
            ],
            history=[
                {"role": "user", "content": "Aku baru pulang kerja."},
                {"role": "assistant", "content": "Capek ya, Ma?"},
            ],
        )
        self.assertIn("Konteks chat", prompt)
        self.assertIn("Mama: Aku baru pulang kerja.", prompt)
        self.assertIn("Moka: Capek ya, Ma?", prompt)
        self.assertEqual(prompt.count("<|im_start|>user"), 1)


class OrphanDetectionTests(unittest.TestCase):
    """llama-server leaks are found via /proc/<pid>/cmdline, not /proc/exe."""

    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.proc = Path(self.tempdir.name)

    def tearDown(self):
        self.tempdir.cleanup()

    def _add(self, pid, args):
        entry = self.proc / str(pid)
        entry.mkdir()
        (entry / "cmdline").write_bytes(
            b"\0".join(arg.encode() for arg in args) + b"\0"
        )

    def test_direct_and_taskset_wrapped_servers_are_detected(self):
        self._add(10, ["/usr/bin/llama-server", "-m", "x.gguf", "--port", "8081"])
        self._add(11, [
            "taskset", "-c", "6,7",
            "/data/data/com.termux/files/usr/bin/llama-server", "--port", "8082",
        ])
        # A shell whose *script text* mentions the binary is not a server.
        self._add(12, ["bash", "-c", "llama-server --port 8081"])
        self._add(13, ["python3", "-m", "moka.mcp"])

        self.assertEqual(sorted(_llama_pids(proc_root=self.proc)), [10, 11])
        self.assertEqual(_llama_pids(8081, proc_root=self.proc), [10])
        self.assertEqual(_llama_pids(8082, proc_root=self.proc), [11])
        self.assertEqual(_llama_pids(9999, proc_root=self.proc), [])

    def test_port_parsing_accepts_space_and_equals_forms(self):
        self.assertEqual(_port_from_argv(["llama-server", "--port", "9000"]), 9000)
        self.assertEqual(_port_from_argv(["llama-server", "--port=9001"]), 9001)
        self.assertIsNone(_port_from_argv(["llama-server"]))

    def test_reap_keeps_the_pid_it_was_told_to_keep(self):
        with (
            patch.object(client_module, "_llama_pids", return_value=[20, 21]),
            patch.object(client_module, "_alive", return_value=False),
            patch.object(client_module, "_kill_pids") as kill,
        ):
            client_module._reap_port(8081, keep=20)

        kill.assert_called_once_with([21])


class PersistentMemoryTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.db_path = rag.DB_PATH
        rag.DB_PATH = Path(self.tempdir.name) / "moka-test.sqlite3"

    def tearDown(self):
        rag.DB_PATH = self.db_path
        self.tempdir.cleanup()

    def test_memory_is_explicit_retrievable_and_deletable(self):
        with patch.object(rag, "embed", return_value=[1.0, 0.0]):
            memory_id = rag.remember("Prefers concise Indonesian replies", "preference")
            found = rag.search_memories("response preference", limit=3)

        self.assertEqual(found[0]["id"], memory_id)
        self.assertEqual(found[0]["text"], "Prefers concise Indonesian replies")
        self.assertEqual(rag.list_memories()[0]["category"], "preference")
        self.assertTrue(rag.forget_memory(memory_id))
        self.assertEqual(rag.list_memories(), [])

    def test_ask_context_uses_only_retrieved_saved_memories(self):
        with patch(
            "moka.rag.search_memories",
            return_value=[{
                "category": "preference",
                "text": "Use Indonesian",
                "score": 0.8,
            }],
        ):
            context = _memory_context("language preference")
        self.assertIn("[preference] Use Indonesian", context)


class RagIndexTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.db_path = rag.DB_PATH
        rag.DB_PATH = self.root / "moka-test.sqlite3"
        self.folder_a = self.root / "a"
        self.folder_b = self.root / "b"
        self.folder_a.mkdir()
        self.folder_b.mkdir()

    def tearDown(self):
        rag.DB_PATH = self.db_path
        self.tempdir.cleanup()

    def test_reindexing_one_directory_preserves_other_directory(self):
        file_a = self.folder_a / "notes.txt"
        file_b = self.folder_b / "notes.txt"
        file_a.write_text("A notes", encoding="utf-8")
        file_b.write_text("B notes", encoding="utf-8")

        with patch.object(rag, "embed", return_value=[1.0, 0.0]):
            rag.index_path(str(self.folder_a))
            rag.index_path(str(self.folder_b))
            file_a.unlink()
            rag.index_path(str(self.folder_a))

        db = rag._connect()
        try:
            sources = {
                row[0] for row in db.execute("SELECT DISTINCT source FROM chunks")
            }
        finally:
            db.close()

        self.assertEqual(sources, {file_b.resolve().as_posix()})

    def test_search_reads_legacy_json_and_new_float32_vectors(self):
        db = rag._connect()
        try:
            db.execute(
                "INSERT INTO chunks(source,digest,part,text,vector) VALUES(?,?,?,?,?)",
                ("legacy.txt", "old", 0, "legacy chunk",
                 json.dumps([1.0, 0.0]).encode()),
            )
            db.execute(
                "INSERT INTO chunks(source,digest,part,text,vector) VALUES(?,?,?,?,?)",
                ("binary.txt", "new", 0, "binary chunk",
                 rag._pack_vector([0.0, 1.0])),
            )
            db.commit()
        finally:
            db.close()

        with patch.object(rag, "embed", return_value=[0.0, 1.0]):
            results = rag.search("binary", limit=2)

        self.assertEqual([row["source"] for row in results], ["binary.txt", "legacy.txt"])
        self.assertAlmostEqual(results[0]["score"], 1.0)
        self.assertAlmostEqual(results[1]["score"], 0.0)

    def test_large_index_search_ranks_by_cosine_similarity(self):
        db = rag._connect()
        try:
            db.executemany(
                "INSERT INTO chunks(source,digest,part,text,vector) VALUES(?,?,?,?,?)",
                [
                    (f"/docs/{i}.txt", str(i), 0, f"chunk {i}",
                     rag._pack_vector([1.0, 0.0] if i < 299 else [0.0, 1.0]))
                    for i in range(300)
                ],
            )
            db.commit()
        finally:
            db.close()

        with patch.object(rag, "embed", return_value=[0.0, 1.0]):
            result = rag.search("target passage", limit=2)

        self.assertEqual(result[0]["source"], "/docs/299.txt")
        self.assertAlmostEqual(result[0]["score"], 1.0)
        self.assertAlmostEqual(result[1]["score"], 0.0)


class RouterPrivacyTests(unittest.TestCase):
    def test_router_binds_only_to_loopback(self):
        from moka import router

        server = unittest.mock.Mock()
        server.serve_forever.side_effect = KeyboardInterrupt
        with patch.object(router, "ThreadingHTTPServer", return_value=server) as create:
            router.run(8123)

        create.assert_called_once_with(("127.0.0.1", 8123), Handler)
        server.server_close.assert_called_once()

    def test_local_only_keeps_large_auto_prompt_local(self):
        payload = {
            "model": "moka",
            "messages": [{"role": "user", "content": "x" * 9000}],
        }
        with patch.dict("os.environ", {"MOKA_LOCAL_ONLY": "1"}):
            self.assertEqual(plan(payload), ("local", "instruct"))

    def test_local_only_blocks_tools_and_explicit_cloud_models(self):
        with patch.dict("os.environ", {"MOKA_LOCAL_ONLY": "true"}):
            self.assertEqual(
                plan({"model": "moka", "messages": [], "tools": [{"name": "x"}]})[0],
                "local-tools",
            )
            self.assertEqual(
                plan({"model": "9router/eco", "messages": []})[0],
                "blocked",
            )

    def test_default_mode_is_local_only_until_cloud_enabled(self):
        from moka import router

        payload = {
            "model": "moka",
            "messages": [{"role": "user", "content": "x" * 9000}],
        }
        with patch.dict("os.environ", {}, clear=True):
            self.assertTrue(router._local_only())
            self.assertEqual(plan(payload), ("local", "instruct"))
            self.assertEqual(
                plan({"model": "gemini/gemini-test", "messages": []})[0],
                "blocked",
            )

    def test_ensure_cloud_is_opt_in(self):
        with (
            patch.dict("os.environ", {}, clear=True),
            patch("moka.client.Server.spawn", return_value=False),
            patch("moka.client._spawn_router", return_value=False),
            patch("moka.client._spawn_cloud") as spawn_cloud,
            patch("moka.client._stop_cloud") as stop_cloud,
        ):
            self.assertEqual(client_module.ensure(), [])
            spawn_cloud.assert_not_called()
            stop_cloud.assert_called_once()

    def test_normal_mode_preserves_existing_cloud_routes(self):
        from moka import router

        with patch.dict("os.environ", {"MOKA_ENABLE_CLOUD": "1"}, clear=True):
            self.assertFalse(router._local_only())
            self.assertEqual(
                plan({"model": "moka", "messages": [], "tools": [{"name": "x"}]}),
                ("local-tools", "instruct"),
            )
            self.assertEqual(
                plan({"model": "gemini/gemini-test", "messages": []}),
                ("cloud", "gemini/gemini-test"),
            )

    def test_system_tool_schema_does_not_force_coder(self):
        payload = {
            "model": "moka",
            "messages": [
                {"role": "system", "content": "Use Python functions and code."},
                {"role": "user", "content": "Check the Moka status."},
            ],
            "tools": [{"type": "function"}],
        }
        self.assertEqual(plan(payload), ("local-tools", "instruct"))

    def test_local_tool_context_drops_large_provider_system_prompt(self):
        compact = _compact_tool_messages([
            {"role": "system", "content": "x" * 8000},
            {"role": "user", "content": "Check status"},
        ])
        self.assertEqual(compact[0]["role"], "system")
        self.assertLess(len(compact[0]["content"]), 300)
        self.assertEqual(compact[-1], {"role": "user", "content": "Check status"})
        self.assertLess(sum(len(message["content"]) for message in compact), 1000)

    def test_local_failure_does_not_fallback_to_cloud(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.handle_request, daemon=True)
        with tempfile.TemporaryDirectory() as tempdir:
            with (
                patch.dict("os.environ", {"MOKA_LOCAL_ONLY": "1"}),
                patch("moka.router.ROUTER_LOG", Path(tempdir) / "router.log"),
                patch.object(Handler, "_forward", side_effect=OSError("local down")) as forward,
            ):
                thread.start()
                request = urllib.request.Request(
                    f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                    data=b'{"model":"moka","messages":[{"role":"user","content":"hello"}]}',
                    headers={"Content-Type": "application/json"},
                )
                with self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(request, timeout=3)
                self.assertEqual(error.exception.code, 503)
                self.assertEqual(forward.call_count, 1)
                error.exception.close()
        thread.join(timeout=3)
        server.server_close()

    def test_router_executes_only_allowlisted_local_tool_calls(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.handle_request, daemon=True)
        tool_response = {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "moka_status",
                            "arguments": "{}",
                        },
                    }],
                },
                "finish_reason": "tool_calls",
            }],
        }
        class FakeResponse:
            status = 200

            def __init__(self, value):
                self.value = value

            def read(self):
                import json
                return json.dumps(self.value).encode()

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as tempdir:
            with (
                patch.dict("os.environ", {}, clear=True),
                patch("moka.router.ROUTER_LOG", Path(tempdir) / "router.log"),
                patch("moka.router._port_open", return_value=False),
                patch("moka.router.ensure_model") as ensure_model,
                patch.object(
                    Handler, "_forward",
                    return_value=FakeResponse(tool_response),
                ) as forward,
                patch.object(Handler, "_run_local_tool", return_value="instruct :8081 up") as run_tool,
            ):
                thread.start()
                request = urllib.request.Request(
                    f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                    data=(
                        b'{"model":"moka","messages":[{"role":"user",'
                        b'"content":"Check Moka status"}],"tools":[{"type":"function"}]}'
                    ),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(request, timeout=3) as response:
                    body = json.loads(response.read())
                    self.assertEqual(response.headers["X-Moka-Route"], "local-tools")
                self.assertEqual(
                    body["choices"][0]["message"]["content"],
                    "instruct :8081 up",
                )
                self.assertEqual(forward.call_count, 1)
                ensure_model.assert_called_once_with("instruct")
                run_tool.assert_called_once_with("moka_status", "{}")
        thread.join(timeout=3)
        server.server_close()

    def test_tool_result_is_formatted_as_sse_when_requested(self):
        handler = object.__new__(Handler)
        handler.wfile = io.BytesIO()
        handler.close_connection = False
        with (
            patch.object(Handler, "send_response") as send_response,
            patch.object(Handler, "send_header") as send_header,
            patch.object(Handler, "end_headers") as end_headers,
        ):
            handler._relay_local_tool_result(
                200,
                json.dumps({
                    "id": "test",
                    "model": "moka-instruct",
                    "choices": [{
                        "message": {"role": "assistant", "content": "All good."},
                        "finish_reason": "stop",
                    }],
                }).encode(),
                "instruct",
                True,
            )
        self.assertEqual(send_response.call_args.args[0], 200)
        self.assertIn("text/event-stream", [
            call.args[1] for call in send_header.call_args_list
            if call.args[0] == "Content-Type"
        ])
        self.assertIn("data: [DONE]", handler.wfile.getvalue().decode())
        end_headers.assert_called_once()


class RagEfficiencyTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.db_path = rag.DB_PATH
        rag.DB_PATH = Path(self.tempdir.name) / "moka-eff.sqlite3"
        rag._SEARCH_CACHE.update(key=None, rows=[], matrix=None)

    def tearDown(self):
        rag.DB_PATH = self.db_path
        rag._SEARCH_CACHE.update(key=None, rows=[], matrix=None)
        self.tempdir.cleanup()

    def test_search_cache_refreshes_after_new_chunks(self):
        db = rag._connect()
        try:
            db.execute(
                "INSERT INTO chunks(source,digest,part,text,vector) VALUES(?,?,?,?,?)",
                ("first.txt", "1", 0, "first", rag._pack_vector([1.0, 0.0])),
            )
            db.commit()
        finally:
            db.close()
        with patch.object(rag, "embed", return_value=[1.0, 0.0]):
            self.assertEqual(rag.search("q", 2)[0]["source"], "first.txt")
            db = rag._connect()
            try:
                db.execute(
                    "INSERT INTO chunks(source,digest,part,text,vector) VALUES(?,?,?,?,?)",
                    ("second.txt", "2", 0, "second", rag._pack_vector([1.0, 0.0])),
                )
                db.commit()
            finally:
                db.close()
            sources = [row["source"] for row in rag.search("q", 2)]
        self.assertIn("second.txt", sources)

    def test_search_with_memories_embeds_query_once(self):
        with patch.object(rag, "embed", return_value=[1.0, 0.0]) as embed:
            rag.remember("pref", "preference")
            db = rag._connect()
            try:
                db.execute(
                    "INSERT INTO chunks(source,digest,part,text,vector) VALUES(?,?,?,?,?)",
                    ("doc.txt", "1", 0, "doc", rag._pack_vector([1.0, 0.0])),
                )
                db.commit()
            finally:
                db.close()
            embed.reset_mock()
            hits, memories = rag.search_with_memories("query", 2, 2)
        self.assertEqual(embed.call_count, 1)
        self.assertTrue(hits)
        self.assertTrue(memories)


if __name__ == "__main__":
    unittest.main()
