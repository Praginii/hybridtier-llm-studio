import unittest
from unittest.mock import patch

import app
import native_api
import orchestrator as router


class Routes(unittest.TestCase):
    def setUp(self):
        self.emb = {"online":True, "live_models":["local.gguf"]}
        self.col = {"online":True, "live_models":["sparse"]}
        self.oll = {"online":True,"models":[{"name":"local:tiny","size_gb":.5}]}
        for attr in ("_rates","_failed"):
            mock = patch.object(router, attr, {})
            mock.start()
            self.addCleanup(mock.stop)

    def select(self, mode):
        return router.choose(mode,"native:qwen",self.emb,self.col,self.oll,3,[])

    def test_one_engine_per_request(self):
        self.assertEqual(self.select("auto")["backend"], "native")
        self.assertEqual(self.select("smart")["backend"], "colibri")
        router.observe("embedded","local.gguf",20,23)
        self.assertEqual(self.select("auto")["backend"], "embedded")
        router.observe("ollama","local:tiny",20,30)
        self.assertEqual(self.select("fast")["backend"], "ollama")
        router.failed("ollama","local:tiny")
        self.assertEqual(self.select("fast")["backend"], "embedded")
        self.assertIsNone(self.select("unknown"))

    def test_reject_cloud_broken_and_oversized(self):
        self.oll["models"] = [{"name":"abc:cloud","size_gb":1},
                              {"name":"remote","remote":True,"size_gb":1},
                              {"name":"broken","healthy":False,"size_gb":1},
                              {"name":"too-big","size_gb":24}]
        self.assertIsNone(router.choose("auto",None,{"online":False},{"online":False},self.oll,2,[]))

    def test_native_stream_and_openai(self):
        class Model:
            count = 2
            prompt_count = 8

            def generate(self,*args):
                yield "नम"
                yield "स्ते"

        with patch.object(native_api,"_model",Model()), patch.object(native_api,"_label","tiny"), \
                patch.object(app,"resolve_auto_backend",return_value={"backend":"native","model":"native:tiny"}):
            client=app.app.test_client()
            payload={"model":"auto","messages":[{"role":"user","content":"hi"}]}
            self.assertIn('"type": "done"',client.post("/api/chat/stream",json=payload).text)
            payload["model"]="hybridtier"
            path="/v1/chat/completions"
            result=client.post(path,json=payload)
            self.assertEqual(result.json["choices"][0]["message"]["content"],"नमस्ते")
            self.assertEqual(result.json["usage"]["total_tokens"],10)
            payload["stream"]=True
            self.assertIn("data: [DONE]",client.post(path,json=payload).text)
