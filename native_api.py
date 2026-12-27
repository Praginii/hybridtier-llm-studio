"""Single active model, one generation at a time. No engine subprocess required."""
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path

import orchestrator

from flask import Blueprint, Response, jsonify, request
from engine_bootstrap import MODELS_DIR
from native_qwen import Qwen

native = Blueprint("native", __name__)
_lock = threading.Lock()
_model = None
_label = None
_cancel = threading.Event()


def catalog():
    items = {}
    for path in Path(MODELS_DIR).glob("*.gguf"):
        if path.is_file():
            items[path.name] = path
    root = Path(os.getenv("OLLAMA_MODELS") or Path.home()/".ollama"/"models")
    manifests = root/"manifests"/"registry.ollama.ai"/"library"
    for m in manifests.glob("qwen2*/*"):
        try:
            if not m.is_file() or m.stat().st_size > 1024**2:
                continue
            for layer in json.loads(m.read_text(encoding="utf-8"))["layers"]:
                digest = layer["digest"]
                if (layer["mediaType"] == "application/vnd.ollama.image.model"
                        and re.fullmatch("sha256:[0-9a-f]{64}",digest)):
                    file = root/"blobs"/digest.replace(":","-")
                    if file.is_file():
                        items[f"ollama/{m.parent.name}:{m.name}"] = file
        except (ValueError, KeyError, TypeError, OSError):
            continue
    return items


def recommend(items):
    candidates = []
    for name, path in items.items():
        try:
            with path.open("rb") as stream:
                header = stream.read(4096)
            if header.startswith(b"GGUF") and b"\x05\x00\x00\x00\x00\x00\x00\x00qwen2" in header and b"qwen2moe" not in header:
                candidates.append((path.stat().st_size,name))
        except OSError:
            continue
    return min(candidates)[1] if candidates else None


def active():
    return "native:"+_label if _label else None


@native.get("/api/native")
def status():
    model = _model
    if model and _lock.acquire(False):
        try:
            if model is _model:
                model.cache.rebalance()
        except MemoryError:
            pass
        finally:
            _lock.release()
    items = catalog()
    return jsonify(reused=getattr(model,"reused",0), models=sorted(items),
                   suggested=recommend(items) if not model else None, active=active(), busy=_lock.locked(),
                   threads=model.threads if model else None, stats=model.cache.stats() if model else {})


@native.post("/api/native/<action>")
def change(action):
    global _model, _label
    if action == "stop":
        _cancel.set()
        return jsonify(ok=True)
    if not _lock.acquire(False):
        return jsonify(ok=False,error="Engine busy. Stop generation first."),409
    try:
        if action == "unload":
            if _model:
                _model.close()
            _model = _label = None
            return jsonify(ok=True)
        body = request.get_json(silent=True) or {}
        name = body.get("name")
        if action != "load" or not isinstance(name,str) or name not in catalog():
            return jsonify(ok=False,error="Select an installed Qwen2 GGUF."),400
        ram = min(8192,max(32,int(body.get("ram",2048))))
        gpu = min(2048,max(0,int(body.get("gpu",128))))
        threads = max(0,min(os.cpu_count() or 1,int(body.get("threads",0))))
        if body.get("automatic"):
            # A single allowance for host weights and any shared GPU allocations.
            ram = 8192
            gpu = threads = 0
        replacement = Qwen(catalog()[name],ram,gpu,threads)
        if _model:
            _model.close()
        _model, _label = replacement, name
        return jsonify(ok=True,active=active(),stats=_model.cache.stats())
    except Exception as exc:
        return jsonify(ok=False,error=f"Cannot load model. {exc}"),400
    finally:
        _lock.release()


def load_default():
    """Called only with the native generation lock held."""
    global _model, _label
    items = catalog()
    name = recommend(items)
    if not name:
        raise ValueError("Download a Qwen2.5 Instruct GGUF first.")
    _model = Qwen(items[name],8192,0,0)
    _label = name


def completion(body, openai=False):
    model_id = body.get("model")
    def events():
        if not _lock.acquire(False):
            yield {"type":"error","error":"Native engine is busy."}
            return
        try:
            _cancel.clear()
            if model_id=="hybridtier" and _model is None:
                load_default()
            if _model is None or (model_id!="hybridtier" and active()!=model_id):
                raise ValueError("Load this model in Native engine first.")
            n = max(1,min(8192,int(body.get("max_tokens",256))))
            temperature = max(0,min(1.5,float(body.get("temperature",0.6))))
            meta = dict(backend="native",model=active())
            yield dict(type="meta",**meta)
            start, first, last = time.perf_counter(), None, None
            for chunk in _model.generate(body["messages"],n,temperature):
                if _cancel.is_set():
                    raise RuntimeError("Stopped")
                last = time.perf_counter()
                first = first or last
                if chunk:
                    yield dict(type="token",text=chunk)
            if first is None:
                raise ValueError("Model returned no tokens")
            end = time.perf_counter()
            tokens = _model.count
            rate = round(max(0,tokens-1)/max(last-first,.001),2)
            orchestrator.observe("native",active(),tokens,rate)
            yield dict(type="done",exact=True,tokens=tokens,ttft_ms=round((first-start)*1000),
                       decode_tps=rate,
                       total_s=round(end-start,2),prompt_tokens=_model.prompt_count,**meta)
        except Exception as exc:
            yield {"type":"error","error":str(exc)}
        finally:
            _lock.release()

    ref = dict(id="chatcmpl-"+uuid.uuid4().hex,created=int(time.time()),model=model_id)
    if openai and not body.get("stream"):
        words = []
        for e in events():
            if e["type"]=="error":
                return jsonify(error={"message":e["error"]}),400
            if e["type"]=="token":
                words.append(e["text"])
        usage = dict(prompt_tokens=e["prompt_tokens"],completion_tokens=e["tokens"],
                     total_tokens=e["tokens"]+e["prompt_tokens"])
        return jsonify(**ref,object="chat.completion",usage=usage,choices=[dict(index=0,
            message=dict(role="assistant",content="".join(words)),finish_reason="stop")])

    def stream():
        for e in events():
            if openai:
                kind = e["type"]
                if kind == "error":
                    e = {"error":{"message":e["error"]}}
                else:
                    delta = {"role":"assistant"} if kind=="meta" else (
                        {"content":e["text"]} if kind=="token" else {})
                    e = dict(**ref,object="chat.completion.chunk",choices=[dict(index=0,
                             delta=delta,finish_reason="stop" if kind=="done" else None)])
            yield "data: "+json.dumps(e,ensure_ascii=False)+"\n\n"
        if openai:
            yield "data: [DONE]\n\n"
    return Response(stream(),mimetype="text/event-stream")
