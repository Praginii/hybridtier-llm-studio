"""Bounded llama.cpp supervision and conservative dense-model launch budgets."""
import logging
import os
import socket
import subprocess
import threading
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

import psutil


def plan_launch(size, hw, gpu, body):
    """Allow for the OS, KV cache and runtime overhead. llama.cpp manages tensors."""
    available = psutil.virtual_memory().available // 2**20
    weights = (size + 2**20 - 1) // 2**20
    cpu = hw["cpu"]
    threads = max(1, min(int(body.get("threads") or cpu.get("recommended_threads") or 4),
                         int(cpu.get("logical_threads") or os.cpu_count() or 1)))
    mode = body.get("mode", "auto")
    if mode not in ("auto", "cpu", "low", "vulkan", "moe"):
        raise ValueError("Unknown placement mode")
    auto = body.get("gpu_layers") is None and mode not in ("cpu","low")
    discrete = hw["gpu"].get("has_discrete_gpu")
    layers = None if auto and discrete else max(0, min(200, int(body.get("gpu_layers") or 0)))
    if mode in ("cpu","low"):
        layers = 0
    elif mode == "vulkan" and not discrete:
        if not hw["gpu"].get("vulkan_available"):
            raise ValueError("No Vulkan device detected. Try CPU only.")
        layers = 4
    # Only credit measured dedicated memory when the engine controls offload.
    vram = max(0, (gpu.get("free_mib") or 0) - 1024) if layers is None else 0
    shared = max(0, available - min(1536, max(768, available // 4)))
    room = shared - max(0, weights - vram)
    low = mode == "low" or room < 1024
    ctx = max(512, min(int(body.get("ctx") or (2048 if low else 8192)), 16384))
    while ctx > 512 and room < 512 + ctx // 4:
        ctx //= 2
    ctx = max(512, ctx)
    spills = room < 512 + ctx // 4
    if spills and (mode not in ("low","moe") or shared < 768):
        raise ValueError("Not enough free RAM. Unload other models or choose Low RAM with at least 1.5 GiB free.")
    if spills:
        ctx = min(2048, max(512, (shared-512)*2))
    batch_threads = min(int(cpu.get("physical_cores") or threads),os.cpu_count() or 1)
    return dict(mode=mode, low=low, spills=spills, batch_threads=batch_threads,
                threads=threads,ctx=ctx,gpu_layers=layers,
                available_mib=available, usable_vram_mib=vram, weights_mib=weights)



class Server:
    """Own only the process started here. Stop invalidates outstanding restarts."""
    def __init__(self, data_dir):
        self.data = Path(data_dir)
        self.lock = threading.RLock()
        self.process = None
        self.model = None
        self.state = "stopped"
        self.restarts = 0
        self.config = {}
        self.log = logging.getLogger("hybridtier.engine")

    def _spawn(self, cmd):
        with socket.socket() as test:
            test.bind(("127.0.0.1", 8080))
        self.data.mkdir(parents=True, exist_ok=True)
        if not self.log.handlers:
            self.log.addHandler(RotatingFileHandler(self.data / "engine.log",
                                                    maxBytes=262144, backupCount=2))
            self.log.setLevel(logging.INFO)
            self.log.handlers[0].setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        self.process = subprocess.Popen(
            cmd, cwd=os.path.dirname(cmd[0]), stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.log.info("Launched llama-server pid=%d", self.process.pid)
        self.state = "loading"
        threading.Thread(target=self._watch, args=(self.process, cmd), daemon=True).start()

    def _watch(self, process, cmd):
        code = process.wait()
        with self.lock:
            if process is not self.process:
                return
            self.log.warning("llama-server exited with code %d", code)
            if self.state != "online" or self.restarts >= 1:
                self.state = f"Exited ({code}). Check the model and available memory."
                self.process = None
                self.model = None
                return
            self.state = "restarting"
            self.restarts += 1
        time.sleep(2)
        with self.lock:
            if self.process is process:
                try:
                    self._spawn(cmd)
                except OSError as exc:
                    self.state = str(exc)
                    self.log.error("Restart failed: %s", exc)
                    self.process = self.model = None

    def status(self, online):
        with self.lock:
            if online and self.process and self.process.poll() is None:
                self.state = "online"
            return dict(state=self.state, model=self.model, config=self.config, restarts=self.restarts)

    def start(self, exe, model, config):
        with self.lock:
            stopped = self.stop()
            if not stopped["ok"]:
                return stopped
            self.model = os.path.basename(model)
            self.config = config
            self.restarts = 0
            cmd = [exe, "-m", model, "--host", "127.0.0.1", "--port", "8080", "--no-webui",
                   "-c", str(config["ctx"]), "-t", str(config["threads"])]
            cmd.extend(["-tb", str(config["batch_threads"]), "-np", "1"])
            if config["low"]:
                cmd.extend(["-b", "128", "-ub", "64", "-ctk", "q8_0", "--no-repack",
                            "--cache-ram", "0"])
                # mmap is the default on CPU. Support both generations of the CLI.
                try:
                    help_text = subprocess.check_output(
                        [exe, "--help"], timeout=10, stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW",0))
                    if b"--load-mode" in help_text:
                        cmd.extend(["--load-mode","mmap"])
                    elif b"--mmap" in help_text:
                        cmd.append("--mmap")
                except (subprocess.SubprocessError, OSError):
                    pass
            if config["mode"] == "moe":
                cmd.append("--cpu-moe")
            if config["gpu_layers"] is None:
                cmd.extend(["--fit", "on", "--fit-target", "1024"])
            else:
                cmd.extend(["-ngl", str(config["gpu_layers"])])
            try:
                self._spawn(cmd)
            except OSError as exc:
                self.model = None
                self.state = str(exc)
                return {"ok": False, "error": str(exc)}
            return {"ok": True, "message": f"Loading {self.model} with {config['threads']} threads, "
                    f"{config['ctx']} context", "config": config}

    def stop(self):
        with self.lock:
            proc = self.process
            if proc and proc.poll() is None:
                try:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=3)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    return {"ok": False, "error": str(exc)}
            self.process = self.model = None
            self.state = "stopped"
            self.config = {}
            return {"ok": True, "message": "Built-in server stopped."}
