import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock

import app
import engine_bootstrap as boot
import engine_control
import studio_v2
import turbo_manager as turbo


class Studio(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        data = patch.object(studio_v2, "DATA", self.tmp)
        data.start()
        self.addCleanup(data.stop)
        self.c = app.app.test_client()

    def test_history(self):
        payload = dict(prompt="नमस्ते", answer="Local result", model="qwen")
        id = self.c.post("/api/chats", json=payload).json["id"]
        url = "/api/chats/"+id
        self.assertEqual(self.c.get(url).json["turns"], [payload])
        self.assertEqual(self.c.patch(url, json={"title":"Local"}).status_code, 200)
        self.assertEqual(self.c.get("/api/chats?q=RESULT").json["chats"][0]["title"], "Local")
        self.c.delete(url)
        self.assertEqual(self.c.get(url).status_code, 404)
        self.assertEqual(self.c.post("/api/chats", json=dict(payload,id=id)).status_code, 404)

    def test_local_controls(self):
        for headers in [{"Origin":"https://example.org"},{"Host":"example.org"},{"Sec-Fetch-Site":"cross-site"}]:
            self.assertEqual(self.c.get("/api/chats",headers=headers).status_code,403)
        with patch.dict(os.environ, HYBRIDTIER_API_KEY="test"):
            self.assertEqual(self.c.get("/v1/models").status_code,401)
            self.assertEqual(self.c.post("/v1/chat/completions",json={},
                             headers={"Authorization":"Bearer test"}).status_code,400)

    def test_engine_digest(self):
        with self.assertRaises(RuntimeError):
            boot._asset({}, {"name":"a.zip"})
        info=boot._asset({}, {"name":"a.zip","browser_download_url":"https://example.org",
                               "digest":"sha256:"+"a"*64})
        self.assertEqual(info[-1],"a"*64)

    def test_download_controls(self):
        key = "model:test"
        with patch.object(boot,"_TASKS",{key:()}), patch.object(boot,"_JOBS",{key:{"status":"queued"}}), \
             patch.object(boot,"_QUEUE",boot.deque([key])), patch.object(boot,"_RUNNING",True):
            for action, state in (("pause","paused"),("resume","queued"),("cancel","cancelled")):
                self.assertEqual(boot.control_download(key,action)["status"],state)
            self.assertFalse(boot._QUEUE)

    def test_memory_modes(self):
        hw = {"gpu":{"vulkan_available":True},"cpu":{"logical_threads":4}}
        with patch("psutil.virtual_memory",return_value=SimpleNamespace(available=3*2**30)):
            low = engine_control.plan_launch(6*2**30,hw,{},{"mode":"low"})
            self.assertTrue(low["spills"])
            self.assertEqual(low["gpu_layers"],0)
            self.assertEqual(engine_control.plan_launch(512*2**20,hw,{},{"mode":"vulkan"})["gpu_layers"],4)
            with self.assertRaises(ValueError):
                engine_control.plan_launch(6*2**30,hw,{},{})

    def test_power_restore_skips_recycled_process(self):
        state=dict(turbo_active=True,original_guid="old",temporary="temp",
                   processes=[dict(pid=99,created=5,priority=32,affinity=[1])])
        with patch.object(turbo,"_run",return_value=(0,"")) as run, \
             patch.object(turbo,"STATE_FILE",str(self.tmp/"state.json")), \
             patch.object(turbo.psutil,"Process") as proc:
            proc.return_value.create_time.return_value=6
            self.assertTrue(turbo._restore(state)["ok"])
            proc.return_value.nice.assert_not_called()
            run.assert_called_with(["powercfg","/delete","temp"])

    def test_restart_limited(self):
        server = engine_control.Server(self.tmp)
        process=Mock()
        process.wait.return_value=1
        server.log=Mock()
        server.process=process
        server.state="online"
        with patch.object(server,"_spawn") as launch, patch("engine_control.time.sleep"):
            server._watch(process,["test"])
            server._watch(process,["test"])
            self.assertEqual(launch.call_count,1)
            self.assertIsNone(server.process)
