"""Choose one local generator per request. No prompts are retained here."""
import math
import threading
import time
from statistics import median
from collections import deque

_LOCK = threading.Lock()
_rates = {}
_failed = {}


def observe(backend, name, tokens, rate):
    if tokens >= 8 and 0 < rate < 5000 and math.isfinite(rate):
        with _LOCK:
            key = (backend, name)
            _rates.setdefault(key,deque(maxlen=5)).append(rate)
            _failed.pop(key,None)


def failed(backend, name):
    with _LOCK:
        _failed[backend,name] = time.monotonic()+30


def choose(mode, native, embedded, colibri, ollama, available_gb, benchmarks):
    choices = []
    with _LOCK:
        rates = {k:median(v) for k,v in _rates.items()}
        cooldown = dict(_failed)
    for bench in benchmarks:
        if not isinstance(bench,dict) or not bench.get("exact_token_count"):
            continue
        rate = bench.get("decode_tps")
        if isinstance(rate,(int,float)) and 0 < rate < 5000:
            rates.setdefault((bench.get("backend"),bench.get("model")),rate)

    def add(backend, name, resident=True, size=0):
        key = backend,name
        if not name or cooldown.get(key,0) > time.monotonic():
            return
        choices.append(dict(backend=backend,model=name,rate=rates.get(key,0),
                            resident=resident,size=size))

    if native:
        add("native",native)
    for backend, data in (("embedded",embedded),("colibri",colibri)):
        if data["online"]:
            for name in data["live_models"]:
                add(backend,name)
    if ollama["online"]:
        for item in ollama["models"]:
            name = item["name"]
            size = item.get("size_gb") or 0
            if not item.get("healthy",True) or "cloud" in name.lower() or item.get("remote"):
                continue
            resident = item.get("loaded",False)
            if not resident and (not size or size+.75 > available_gb):
                continue
            add("ollama", name, resident, size)
    if mode not in ("auto","fast","smart"):
        return next((item for item in choices if item["model"] == mode),None)
    if not choices:
        return None

    def rank(item):
        rate = item["rate"]
        ready = item["resident"]
        if mode=="smart":
            return (item["backend"]=="colibri",ready,item["size"],rate)
        if mode=="fast":
            return (rate>0,rate,ready,-item["size"])
        return (ready,rate>0,rate,item["backend"]=="native",-item["size"])

    return max(choices,key=rank)
