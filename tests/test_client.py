import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from moka.client import PORTS, Server, _memory_context
from moka import rag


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


if __name__ == "__main__":
    unittest.main()
