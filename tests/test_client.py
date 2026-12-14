import unittest
from unittest.mock import patch

from moka.client import PORTS, Server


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


if __name__ == "__main__":
    unittest.main()
