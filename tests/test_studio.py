"""Offline regression tests. No model, GUI, network or GPU required."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import requests

import app
import engine_bootstrap as engines
import runtime_manager as runtime


def response(body, status=200, **headers):
    result = requests.Response()
    result.status_code = status
    result.headers.update(headers)
    result._content = body if isinstance(body, bytes) else body.encode("utf-8")
    result._content_consumed = True
    return result


class RoutingTests(unittest.TestCase):
    def setUp(self):
        for name, state in [
            ("get_embedded_llama_status", {"online": True, "live_models": ["local"]}),
            ("get_colibri_status", {"online": False, "live_models": []}),
            ("get_ollama_status", {"online": False, "models": []}),
        ]:
            mock = patch.object(runtime, name, return_value=state)
            mock.start()
            self.addCleanup(mock.stop)

    def test_explicit_backend_never_falls_back(self):
        self.assertIsNone(runtime.resolve_auto_backend("ollama:qwen:7b"))
        self.assertIsNone(runtime.resolve_auto_backend("colibri:large"))
        self.assertIsNone(runtime.resolve_auto_backend("embedded:other"))
        self.assertEqual(runtime.resolve_auto_backend("auto")["model"], "local")

    def test_ollama_tag_is_preserved(self):
        with patch.object(runtime, "get_ollama_status", return_value={"online": True}):
            self.assertEqual(runtime.resolve_auto_backend("ollama:qwen:7b")["model"], "qwen:7b")

    def test_invalid_input_and_offline_engine(self):
        with app.app.test_client() as client, patch("app.requests.post") as post:
            for path in ("/api/chat/stream", "/v1/chat/completions"):
                self.assertEqual(client.post(path, json=["invalid"]).status_code, 400)
                payload = {"model": "ollama:qwen", "messages": [{"role": "user", "content": "Hi"}]}
                self.assertEqual(client.post(path, json=payload).status_code, 503)
            post.assert_not_called()


class StreamingTests(unittest.TestCase):
    def chat(self, upstream):
        with app.app.test_client() as client, \
                patch("app.resolve_auto_backend", return_value={"backend": "embedded", "model": "local"}), \
                patch("app._get_hw", return_value={"cpu": {}}), \
                patch("app.requests.post", return_value=upstream):
            r = client.post("/api/chat/stream", json={"messages": [{"role": "user", "content": "Hi"}]})
            return [json.loads(line[5:]) for line in r.get_data(as_text=True).splitlines()
                    if line.startswith("data:")]

    def test_utf8_and_reasoning(self):
        upstream = response('data: {"choices":[{"delta":{"reasoning_content":"पहले","content":"नमस्ते"}}]}\n\ndata: [DONE]\n\n')
        upstream.encoding = "ISO-8859-1"
        events = self.chat(upstream)
        self.assertEqual([e["type"] for e in events], ["meta", "thinking", "token", "done"])
        self.assertEqual(events[2]["text"], "नमस्ते")

    def test_truncated_empty_or_failed_stream_never_completes(self):
        for body in ('data: {"choices":[{"delta":{"content":"partial"}}]}\n\n',
                     'data: [DONE]\n\n', 'data: {"error":{"message":"busy"}}\n\n'):
            types = [e["type"] for e in self.chat(response(body))]
            self.assertEqual(types[-1], "error")
            self.assertNotIn("done", types)

    def test_failed_benchmarks_are_not_saved(self):
        with patch("runtime_manager.save_benchmark") as save:
            for body in ('{"error":"busy"}\n', '{"done":true}\n', '{"response":"partial"}\n'):
                with patch("runtime_manager.requests.post", return_value=response(body)):
                    self.assertFalse(runtime.benchmark_live_llm("ollama", "test", "hi")["ok"])
            save.assert_not_called()

    def test_valid_benchmark(self):
        data = '{"response":"Hello"}\n{"done":true,"eval_count":2,"eval_duration":1000000000}\n'
        with patch("runtime_manager.save_benchmark") as save, \
                patch("runtime_manager.requests.post", return_value=response(data)):
            result = runtime.benchmark_live_llm("ollama", "test", "hi")
            self.assertEqual(result["decode_tps"], 2.0)
            save.assert_called_once_with(result)


class DownloadTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "model.gguf"
        self.path.write_bytes(b"GGUFold")
        jobs = patch.object(engines, "_JOBS", {})
        jobs.start()
        self.addCleanup(jobs.stop)

    def download(self, upstream, url="https://example.com/model.gguf"):
        with patch("engine_bootstrap.requests.get", return_value=upstream) as get:
            engines._download_file(url, str(self.path), "job", "test")
            return get.call_args.kwargs["headers"]

    def partial(self):
        with self.assertRaises(RuntimeError):
            self.download(response(b"GGUF", **{"Content-Length": "7"}))
        self.assertEqual(self.path.read_bytes(), b"GGUFold")

    def test_resume(self):
        self.partial()
        headers = self.download(response(b"new", 206, **{"Content-Range": "bytes 4-6/7"}))
        self.assertEqual(headers["Range"], "bytes=4-")
        self.assertEqual(self.path.read_bytes(), b"GGUFnew")

    def test_different_source_does_not_reuse_partial(self):
        self.partial()
        headers = self.download(response(b"GGUFnew"), "https://example.org/model.gguf")
        self.assertNotIn("Range", headers)

    def test_invalid_ranges_and_bad_content_preserve_model(self):
        self.partial()
        for invalid in (response(b"abc", 206, **{"Content-Range": "bytes 3-5/6"}),
                        response(b"", 416), response(b"<html>error</html>")):
            with self.assertRaises(RuntimeError):
                self.download(invalid)
            self.assertEqual(self.path.read_bytes(), b"GGUFold")

    def test_duplicate_job_and_retry(self):
        self.assertTrue(engines._reserve_job("x", "resolving", "setup"))
        self.assertFalse(engines._reserve_job("x", "resolving", "setup"))
        engines._set_job("x", status="error", speed_mbs=10)
        self.assertTrue(engines._reserve_job("x", "resolving", "setup"))
        self.assertNotIn("speed_mbs", engines._JOBS["x"])
