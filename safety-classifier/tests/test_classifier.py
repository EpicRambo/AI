import contextlib
import csv
import io
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import classify  # noqa: E402
import evaluate  # noqa: E402


class FakeOllama(BaseHTTPRequestHandler):
    """Answers like Ollama. The reply depends on words in the observation."""

    chats, tags, broken = [], [], False

    def send(self, body, status=200):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.send({"models": self.tags if self.path == "/api/tags" else [{"size": 100e6, "size_vram": 50e6}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/api/chat":
            return self.send({})
        FakeOllama.chats.append(body)
        text = body["messages"][1]["content"]
        if FakeOllama.broken or "BREAK" in text:
            return self.send({"error": "boom"}, 500)
        category = "Lifting Operations" if "crane" in text else classify.INSUFFICIENT
        self.send({"message": {"content": json.dumps({"justification": "Because.", "category": category})},
                   "done_reason": "length" if "LONG" in text else "stop"})

    def log_message(self, *args):
        pass


class ClassifierTest(unittest.TestCase):
    def setUp(self):
        FakeOllama.chats, FakeOllama.broken = [], False
        FakeOllama.tags = [{"name": "tiny:latest", "digest": "abc"}]
        self.server = HTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def write(self, name, rows, encoding="utf-8"):
        path = self.dir / name
        with open(path, "w", newline="", encoding=encoding) as f:
            csv.writer(f).writerows(rows)
        return str(path)

    def run_tool(self, source, *extra, model="tiny"):
        out = self.dir / "out.csv"
        self.log = io.StringIO()
        with contextlib.redirect_stdout(self.log), contextlib.redirect_stderr(self.log):
            code = classify.main([source, str(out), "--model", model,
                                  "--url", f"http://127.0.0.1:{self.server.server_port}", *extra])
        return code, (classify.read_csv(out)[1] if out.exists() else [])

    def test_output_has_every_required_field(self):
        source = self.write("in.csv", [["Observation ID", "Observation"], ["A1", "Under the crane, twice"], ["A2", "  "]])
        code, rows = self.run_tool(source)
        self.assertEqual(code, 0)
        self.assertEqual(list(rows[0]), classify.FIELDS)
        self.assertEqual([r["Hazard category"] for r in rows], ["Lifting Operations", classify.INSUFFICIENT])
        self.assertEqual(len(FakeOllama.chats), 1, "a blank observation needs no model call")

    def test_expected_answers_never_reach_the_model(self):
        source = self.write("in.csv", [["ID", "Observation", "Expected category"], ["A1", "crane", "SECRET-ANSWER"]])
        self.run_tool(source)
        self.assertNotIn("SECRET-ANSWER", json.dumps(FakeOllama.chats))

    def test_example_is_hidden_from_itself(self):
        source = self.write("in.csv", [["ID", "Observation"], ["A1", "crane one"], ["A2", "crane two"]])
        examples = self.write("ex.csv", [["ID", "Observation", "Category"], ["A1", "crane one", "Electrical"]])
        self.run_tool(source, "--examples", examples)
        prompts = [c["messages"][0]["content"] for c in FakeOllama.chats]
        self.assertNotIn("crane one", prompts[0])
        self.assertIn('"crane one" -> Electrical', prompts[1])

    def test_failures_are_recorded_then_retried_in_order(self):
        source = self.write("in.csv", [["ID", "Observation"], ["A1", "BREAK"], ["A2", "crane"], ["A3", "LONG crane"]])
        code, rows = self.run_tool(source)
        self.assertEqual(code, 1)
        self.assertEqual([r["Hazard category"] for r in rows], ["ERROR", "Lifting Operations", "ERROR"])
        FakeOllama.chats = []
        _, rows = self.run_tool(source)
        self.assertEqual(len(FakeOllama.chats), 2)
        self.assertEqual([r["Observation ID"] for r in rows], ["A1", "A2", "A3"])

    def test_stops_when_everything_fails_and_keeps_finished_rows(self):
        source = self.write("in.csv", [["ID", "Observation"]] + [[f"A{i}", "crane"] for i in range(9)])
        self.run_tool(source, "--limit", "2")
        FakeOllama.broken = True
        code, rows = self.run_tool(source)
        self.assertEqual((code, len(rows)), (2, 7))
        FakeOllama.broken = False
        code, rows = self.run_tool(source)
        self.assertEqual((code, len(rows)), (0, 9))

    def test_will_not_mix_two_configurations_in_one_file(self):
        source = self.write("in.csv", [["ID", "Observation"], ["A1", "crane"]])
        self.run_tool(source)
        self.assertEqual(self.run_tool(source, "--think")[0], 2)
        self.assertEqual(self.run_tool(source, "--think", "--restart")[0], 0)

    def test_only_this_computer_is_allowed(self):
        for url in ("http://example.com", "https://ollama.com", "http://192.168.1.5:11434", "http://127.0.0.1.evil.com"):
            with self.subTest(url), self.assertRaises(classify.ClassifierError):
                classify.LocalModel(url, "tiny")

    def test_cloud_models_are_refused(self):
        source = self.write("in.csv", [["ID", "Observation"], ["A1", "crane"]])
        for tag in ({"name": "big:120b-cloud"}, {"name": "big:latest", "remote_host": "https://ollama.com"}):
            FakeOllama.tags = [tag]
            self.assertEqual(self.run_tool(source, model=tag["name"])[0], 2)
        self.assertEqual(FakeOllama.chats, [])

    def test_bad_input_is_explained(self):
        cases = [[["ID", "Text?"], ["A1", "x"]], [["ID", "Observation"], ["A1", "x"], ["A1", "y"]], [["ID", "Observation"]]]
        for rows in cases:
            self.assertEqual(self.run_tool(self.write("in.csv", rows))[0], 2)
            self.assertIn("Error:", self.log.getvalue())

    def test_excel_encoding_and_line_breaks_survive(self):
        text = "Caf\u00e9 crane\nsecond line, with comma"
        _, rows = self.run_tool(self.write("in.csv", [["ID", "Observation"], ["A1", text]], "cp1252"))
        self.assertEqual(rows[0]["Observation"], text)


class EvaluateTest(unittest.TestCase):
    def test_missing_and_failed_answers_count_as_wrong(self):
        rows = [{"Observation ID": i, "Observation": "", "Justification": "", "Hazard category": c}
                for i, c in (("1", "Electrical"), ("2", "ERROR"))]
        pairs = evaluate.compare(rows, {"1": "electrical", "2": "Electrical", "3": "Electrical"})
        self.assertEqual([p["Correct"] for p in pairs], ["yes", "no", "no"])

    def test_interval_for_400_observations(self):
        low, high = evaluate.interval(320, 400)
        self.assertAlmostEqual(low, 0.758, places=3)
        self.assertAlmostEqual(high, 0.836, places=3)


if __name__ == "__main__":
    unittest.main()
