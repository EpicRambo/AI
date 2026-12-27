import contextlib
import io
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import llama_server  # noqa: E402


class FakeRouter(BaseHTTPRequestHandler):
    models, router = {}, True

    def reply(self, body):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def do_GET(self):
        self.reply({"data": [{"id": m, "status": {"value": s}} if self.router else {"id": m}
                             for m, s in self.models.items()]})

    def do_POST(self):
        model = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model"]
        self.models[model] = "loaded" if self.path == "/models/load" else "unloaded"
        self.reply({"success": True})

    def log_message(self, *args):
        pass


class LlamaServerTest(unittest.TestCase):
    def setUp(self):
        FakeRouter.models, FakeRouter.router = {"mine": "loaded", "other": "unloaded"}, True
        self.server = HTTPServer(("127.0.0.1", 0), FakeRouter)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = str(Path(tmp.name) / "loaded.json")

    def run_tool(self, action):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return llama_server.main([action, self.file, "--url", f"http://127.0.0.1:{self.server.server_port}"])

    def test_the_same_model_comes_back(self):
        self.assertEqual(self.run_tool("pause"), 0)
        self.assertEqual(set(FakeRouter.models.values()), {"unloaded"})
        self.assertEqual(self.run_tool("resume"), 0)
        self.assertEqual(FakeRouter.models, {"mine": "loaded", "other": "unloaded"})

    def test_a_server_that_cannot_unload_is_left_alone(self):
        FakeRouter.router = False
        self.assertEqual(self.run_tool("pause"), 1)
        self.assertEqual(self.run_tool("resume"), 0)
        self.assertEqual(FakeRouter.models["mine"], "loaded")


if __name__ == "__main__":
    unittest.main()
