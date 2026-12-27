import contextlib
import io
import os
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import classify  # noqa: E402
import overnight  # noqa: E402

FAKE = '''#!{python}
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
if sys.argv[1] == "pull":
    sys.exit(1)
class H(BaseHTTPRequestHandler):
    def send(self, body, status=200):
        self.send_response(status); self.end_headers(); self.wfile.write(json.dumps(body).encode())
    def do_GET(self):
        self.send({{"models": [{{"name": n, "digest": n}} for n in ("good:1", "bad:1", "slow:1")]}})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body["model"] == "bad:1":
            return self.send({{"error": "boom"}}, 500)
        if body["model"] == "slow:1":
            time.sleep(60)
        self.send({{"message": {{"content": json.dumps({{"justification": "x", "category": "Electrical"}})}}}})
    def log_message(self, *a): pass
host, port = os.environ["OLLAMA_HOST"].split(":")
HTTPServer((host, int(port)), H).serve_forever()
'''


@unittest.skipIf(os.name == "nt", "uses a Unix script in place of Ollama")
class OvernightTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.fake = self.dir / "ollama"
        self.fake.write_text(FAKE.format(python=sys.executable))
        self.fake.chmod(self.fake.stat().st_mode | stat.S_IEXEC)
        (self.dir / "in.csv").write_text("ID,Observation\n1,bare wire\n2,hello\n")
        (self.dir / "want.csv").write_text("ID,Category\n1,Electrical\n2,Insufficient Information\n")
        self.port = 20000 + os.getpid() % 20000

    def arguments(self, *configs, pause="true", hours="1"):
        d = self.dir
        return [str(d / "in.csv"), str(d / "want.csv"), str(d / "out"), "--ollama", str(self.fake),
                "--port", str(self.port), "--hours", hours, "--pause", f"echo p >> {d}/calls; {pause}",
                "--resume", f"echo r >> {d}/calls", "--configs", *configs]

    def run_tool(self, *configs, **options):
        self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))
        self.addCleanup(signal.signal, signal.SIGHUP, signal.getsignal(signal.SIGHUP))
        with contextlib.redirect_stdout(io.StringIO()):
            return overnight.main(self.arguments(*configs, **options))

    def calls(self):
        path = self.dir / "calls"
        return path.read_text().split() if path.exists() else []

    def test_one_broken_model_does_not_stop_the_rest(self):
        code = self.run_tool("bad:1", "missing:1", "good:1", "good:1+think")
        summary = (self.dir / "out" / "summary.md").read_text()
        self.assertEqual(code, 1)
        self.assertEqual(self.calls(), ["p", "r"])
        self.assertIn("| missing:1 | not installed |", summary)
        self.assertEqual(summary.count("| 1 of 2 | 50.0% |"), 2)
        mistakes = classify.read_csv(self.dir / "out" / "mistakes.csv")[1]
        self.assertEqual([(m["Observation ID"], m["good:1"]) for m in mistakes], [("2", "Electrical")])

    def test_paused_program_returns_when_pausing_fails(self):
        self.assertEqual(self.run_tool("good:1", pause="false"), 2)
        self.assertEqual(self.calls(), ["p", "r"])

    def test_nothing_is_paused_when_no_model_is_ready(self):
        self.assertEqual(self.run_tool("missing:1"), 2)
        self.assertEqual(self.calls(), [])

    def test_time_limit_stops_a_slow_model_and_restores(self):
        self.assertEqual(self.run_tool("slow:1", "good:1", hours="0.004"), 1)
        self.assertEqual(self.calls(), ["p", "r"])

    def test_paused_program_returns_when_the_test_is_stopped(self):
        process = subprocess.Popen([sys.executable, str(ROOT / "overnight.py"), *self.arguments("slow:1")],
                                   stdout=subprocess.DEVNULL)
        for _ in range(100):
            if self.calls():
                break
            time.sleep(0.2)
        time.sleep(6)
        process.terminate()
        self.assertEqual(process.wait(timeout=40), 130)
        self.assertEqual(self.calls(), ["p", "r"])


if __name__ == "__main__":
    unittest.main()
