"""Runtime manager, live LLM benchmarker, and OpenAI-compatible auto-router.

Connects to real local engines installed on the user's machine:
  - Colibri (http://127.0.0.1:8000) via ../colibri/c/coli
  - Ollama  (http://127.0.0.1:11434)
  - Optional: llama-server / bmoe-server (BigMoeOnEdge) / openset-llm
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Any

import psutil
import requests

APP_DIR = (
    os.path.dirname(os.path.abspath(sys.executable))
    if getattr(sys, "frozen", False)
    else os.path.dirname(os.path.abspath(__file__))
)
WORKSPACE_DIR = os.path.dirname(APP_DIR)
COLIBRI_DIR = os.path.join(WORKSPACE_DIR, "colibri")
COLIBRI_CLI = os.path.join(COLIBRI_DIR, "c", "coli")
DATA_DIR = os.path.join(APP_DIR, "data")
BENCH_FILE = os.path.join(DATA_DIR, "benchmarks.json")

from engine_bootstrap import (
    EMBEDDED_LLAMA_URL,
    get_embedded_llama_status,
    COLIBRI_PORTABLE_DIR,
    _find_exe_recursive,
)

OLLAMA_URL = "http://127.0.0.1:11434"
COLIBRI_URL = "http://127.0.0.1:8000"


def _python_exe() -> str | None:
    if not getattr(sys, "frozen", False):
        return sys.executable
    return shutil.which("python") or shutil.which("python3")


def _ensure_data_dir() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)


def load_benchmarks() -> list[dict[str, Any]]:
    _ensure_data_dir()
    if not os.path.exists(BENCH_FILE):
        return []
    try:
        with open(BENCH_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def save_benchmark(entry: dict[str, Any]) -> None:
    _ensure_data_dir()
    items = load_benchmarks()
    items.insert(0, entry)
    items = items[:50]
    with open(BENCH_FILE, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)


def _check_http_json(url: str, timeout: float = 1.5) -> tuple[bool, Any]:
    try:
        r = requests.get(url, timeout=timeout)
        if r.status_code == 200:
            return True, r.json()
        return False, None
    except Exception:
        return False, None


def get_ollama_status() -> dict[str, Any]:
    exe = shutil.which("ollama")
    online, tags = _check_http_json(f"{OLLAMA_URL}/api/tags", timeout=1.2)
    models: list[dict[str, Any]] = []
    if online and isinstance(tags, dict):
        blobs_dir = os.path.join(os.path.expanduser("~"), ".ollama", "models", "blobs")
        manifests_dir = os.path.join(os.path.expanduser("~"), ".ollama", "models", "manifests")
        for m in tags.get("models", []):
            name = m.get("name", "")
            size_gb = round((m.get("size") or 0) / (1024**3), 2)
            healthy = True
            # Verify local model weight blob exists on disk (skip cloud models)
            if "cloud" not in name.lower() and os.path.isdir(manifests_dir):
                repo_part, tag_part = (name.split(":", 1) if ":" in name else (name, "latest"))
                if "/" not in repo_part:
                    repo_part = f"library/{repo_part}"
                mp = os.path.join(manifests_dir, "registry.ollama.ai", *repo_part.split("/"), tag_part)
                if os.path.isfile(mp):
                    try:
                        with open(mp, "r", encoding="utf-8") as mf:
                            mj = json.load(mf)
                        for layer in mj.get("layers", []):
                            if layer.get("mediaType") == "application/vnd.ollama.image.model":
                                digest = (layer.get("digest") or "").replace(":", "-")
                                if digest and not os.path.isfile(os.path.join(blobs_dir, digest)):
                                    healthy = False
                                break
                    except Exception:
                        pass
            models.append({
                "name": name,
                "size_gb": size_gb,
                "family": (m.get("details") or {}).get("family", ""),
                "quant": (m.get("details") or {}).get("quantization_level", ""),
                "healthy": healthy,
            })
    else:
        # Read local manifest folders even if server is stopped
        manifest_root = os.path.join(os.path.expanduser("~"), ".ollama", "models", "manifests")
        if os.path.isdir(manifest_root):
            for dirpath, _, filenames in os.walk(manifest_root):
                for fn in filenames:
                    rel = os.path.relpath(os.path.join(dirpath, fn), manifest_root).replace("\\", "/")
                    parts = rel.split("/")
                    if len(parts) >= 3:
                        ns = "" if parts[1] == "library" else f"{parts[1]}/"
                        models.append({
                            "name": f"{ns}{parts[2]}:{parts[-1]}",
                            "size_gb": None,
                            "family": "local manifest",
                            "quant": "",
                            "healthy": True,
                        })
    return {
        "installed": bool(exe),
        "exe": exe,
        "online": online,
        "url": OLLAMA_URL,
        "models": models,
    }


def _colibri_cli():
    return _find_exe_recursive(COLIBRI_PORTABLE_DIR, "coli") or COLIBRI_CLI


def get_colibri_status() -> dict[str, Any]:
    cli = _colibri_cli()
    present = os.path.isfile(cli)
    online, models_data = _check_http_json(f"{COLIBRI_URL}/v1/models", timeout=1.2)
    parsed: dict[str, str] = {}
    download_pct = None
    download_text = ""

    if present:
        py_exe = _python_exe()
        if py_exe:
            try:
                res = subprocess.run(
                    [py_exe, cli, "status"],
                    cwd=os.path.dirname(cli),
                    capture_output=True,
                    text=True,
                    timeout=6,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                for line in (res.stdout or "").splitlines():
                    m = re.match(r"^(\w+)\s+(.+)$", line.strip())
                    if m:
                        parsed[m.group(1)] = m.group(2).strip()
            except Exception:
                pass

    install_val = parsed.get("install", "")
    pct_match = re.search(r"(\d+(?:\.\d+)?)%", install_val)
    if pct_match:
        download_pct = float(pct_match.group(1))
        download_text = install_val

    # Live model shard check as backup/extra precision
    q36_dir = os.path.join(os.path.expanduser("~"), "colibri-models", "qwen36-35b")
    shards_done = 0
    shards_gb = 0.0
    if os.path.isdir(q36_dir):
        for fn in os.listdir(q36_dir):
            if fn.startswith("model-") and fn.endswith(".safetensors"):
                shards_done += 1
                try:
                    shards_gb += os.path.getsize(os.path.join(q36_dir, fn)) / (1024**3)
                except OSError:
                    pass

    return {
        "installed": present,
        "dir": os.path.dirname(cli),
        "online": online,
        "url": COLIBRI_URL,
        "model": parsed.get("model", "None"),
        "engine": parsed.get("engine", "None"),
        "install_status": install_val or ("ready" if shards_done >= 40 else "not installed"),
        "download_pct": download_pct,
        "download_text": download_text,
        "server_state": parsed.get("server", "online" if online else "stopped"),
        "shards_done": shards_done,
        "shards_total": 40 if shards_done > 0 else 0,
        "shards_gb": round(shards_gb, 2),
        "live_models": [m.get("id", "") for m in (models_data or {}).get("data", [])] if online and isinstance(models_data, dict) else [],
    }


def detect_all_runtimes() -> dict[str, Any]:
    return {
        "embedded": get_embedded_llama_status(),
        "ollama": get_ollama_status(),
        "colibri": get_colibri_status(),
        "extras": {
            "llama_server": shutil.which("llama-server") or shutil.which("llama-cli"),
            "bigmoeonedge": shutil.which("bmoe-server"),
            "openset_llm": shutil.which("openset-llm"),
        },
        "router_url": "http://127.0.0.1:5055/v1",
    }


def start_ollama_server() -> dict[str, Any]:
    exe = shutil.which("ollama")
    if not exe:
        return {"ok": False, "error": "Ollama executable not found on PATH."}
    st = get_ollama_status()
    if st["online"]:
        return {"ok": True, "message": "Ollama is already running."}
    try:
        kwargs: dict[str, Any] = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "stdin": subprocess.DEVNULL,
        }
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        subprocess.Popen([exe, "serve"], **kwargs)
        for _ in range(12):
            time.sleep(0.5)
            ok, _ = _check_http_json(f"{OLLAMA_URL}/api/tags", timeout=1.0)
            if ok:
                return {"ok": True, "message": "Ollama server started on 127.0.0.1:11434."}
        return {"ok": True, "message": "Ollama launch requested; it may still be initializing."}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def colibri_action(action: str) -> dict[str, Any]:
    cli = _colibri_cli()
    if not os.path.isfile(cli):
        return {"ok": False, "error": "Install portable Colibri with its coli launcher first."}
    if action not in ("start", "stop", "status"):
        return {"ok": False, "error": f"Unsupported action: {action}"}
    py_exe = _python_exe()
    if not py_exe:
        return {"ok": False, "error": "Python interpreter not found to invoke colibri/c/coli."}
    try:
        if action == "start":
            res = subprocess.run(
                [py_exe, cli, "start", "--background"],
                cwd=os.path.dirname(cli),
                capture_output=True,
                text=True,
                timeout=30,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        else:
            res = subprocess.run(
                [py_exe, cli, action],
                cwd=os.path.dirname(cli),
                capture_output=True,
                text=True,
                timeout=20,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        return {
            "ok": res.returncode == 0,
            "output": (res.stdout or res.stderr or "").strip(),
            "error": (res.stderr or res.stdout or "Colibri failed. Run its model setup first.").strip() if res.returncode else None,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def resolve_auto_backend(requested_model: str = "auto") -> dict[str, Any] | None:
    """Select the best live backend for the OpenAI-compatible auto-router."""
    # An explicit backend is a constraint. Never send its prompt elsewhere.
    prefix, separator, name = requested_model.strip().partition(":")
    if prefix == "embedded" and separator:
        emb = get_embedded_llama_status()
        if not emb["online"]:
            return None
        name = name or emb.get("active_model") or next(iter(emb["live_models"]), "")
        if not name or (emb["live_models"] and name not in emb["live_models"]):
            return None
        return {"backend": "embedded", "base_url": EMBEDDED_LLAMA_URL, "model": name}
    if prefix == "colibri" and separator:
        col = get_colibri_status()
        if not col["online"] or not name:
            return None
        return {"backend": "colibri", "base_url": COLIBRI_URL, "model": name}
    if prefix == "ollama" and separator:
        oll = get_ollama_status()
        if not oll["online"] or not name:
            return None
        return {"backend": "ollama", "base_url": OLLAMA_URL, "model": name}

    emb = get_embedded_llama_status()
    col = get_colibri_status()
    oll = get_ollama_status()
    if requested_model == "smart" and col["online"] and col["live_models"]:
        return {"backend": "colibri", "base_url": COLIBRI_URL, "model": col["live_models"][0]}

    if requested_model == "fast":
        if emb["online"] and emb["live_models"]:
            return {"backend": "embedded", "base_url": EMBEDDED_LLAMA_URL, "model": emb["live_models"][0]}
        if oll["online"] and oll["models"]:
            # Pick smallest healthy local non-cloud model for max tokens/sec
            local = [
                m for m in oll["models"]
                if "cloud" not in m["name"].lower() and m.get("healthy", True) and (m["size_gb"] or 0) > 0
            ]
            local.sort(key=lambda m: m["size_gb"] or 999)
            if local:
                return {"backend": "ollama", "base_url": OLLAMA_URL, "model": local[0]["name"]}

    # Default auto strategy: Embedded built-in llama-server -> Colibri -> fastest healthy non-VL Ollama model
    if emb["online"] and emb["live_models"]:
        return {"backend": "embedded", "base_url": EMBEDDED_LLAMA_URL, "model": emb["live_models"][0]}
    if col["online"] and col["live_models"]:
        return {"backend": "colibri", "base_url": COLIBRI_URL, "model": col["live_models"][0]}
    if oll["online"] and oll["models"]:
        local = [m for m in oll["models"] if "cloud" not in m["name"].lower() and m.get("healthy", True)]
        if local:
            # Prefer non-vision / non-thinking chat models for snappy interactive chat
            non_vl = [m for m in local if "-vl" not in m["name"].lower() and "vl:" not in m["name"].lower()]
            chosen = non_vl[0] if non_vl else local[0]
            return {"backend": "ollama", "base_url": OLLAMA_URL, "model": chosen["name"]}
    return None


def iter_generation(response: requests.Response, backend: str):
    """Read Ollama NDJSON or OpenAI SSE, including errors sent after HTTP 200."""
    # requests can otherwise return bytes or guess Latin-1 for text/event-stream.
    response.encoding = "utf-8"
    finished = False
    for line in response.iter_lines(decode_unicode=True):
        if not line.strip():
            continue
        if backend != "ollama":
            if not line.startswith("data:"):
                continue
            line = line[5:].strip()
            if line == "[DONE]":
                return
        data = json.loads(line)
        error = data.get("error")
        if error:
            if isinstance(error, dict):
                error = error.get("message") or error
            raise RuntimeError(str(error))
        yield data
        if backend == "ollama":
            if data.get("done"):
                return
        else:
            choices = data.get("choices") or []
            if choices and choices[0].get("finish_reason"):
                finished = True
    if not finished:
        raise RuntimeError("Generation stream closed before completion.")


def benchmark_live_llm(backend: str, model: str, prompt: str, max_tokens: int = 128) -> dict[str, Any]:
    """Stream a real chat completion and measure TTFT, decode tok/s, and RAM delta."""
    if backend == "ollama":
        url = f"{OLLAMA_URL}/api/generate"
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": True,
            "options": {"num_predict": max_tokens},
        }
    elif backend == "colibri":
        url = f"{COLIBRI_URL}/v1/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "max_tokens": max_tokens,
        }
    elif backend == "embedded":
        url = f"{EMBEDDED_LLAMA_URL}/v1/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "max_tokens": max_tokens,
        }
    else:
        return {"ok": False, "error": f"Unknown backend: {backend}"}

    ram_before = psutil.virtual_memory().used / (1024**3)
    ram_peak = ram_before
    t_start = time.perf_counter()
    t_first = None
    chunks: list[str] = []
    eval_count = None
    eval_duration_ns = None

    try:
        with requests.post(url, json=payload, stream=True, timeout=180) as r:
            if r.status_code != 200:
                return {"ok": False, "error": f"HTTP {r.status_code}: {r.text[:300]}"}
            for data in iter_generation(r, backend):
                if backend == "ollama":
                    txt = data.get("response") or ""
                    if data.get("done"):
                        eval_count = data.get("eval_count")
                        eval_duration_ns = data.get("eval_duration")
                else:
                    delta = (data.get("choices") or [{}])[0].get("delta") or {}
                    txt = delta.get("content") or ""
                if txt:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(txt)
                now_ram = psutil.virtual_memory().used / (1024**3)
                if now_ram > ram_peak:
                    ram_peak = now_ram
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

    t_end = time.perf_counter()
    output_text = "".join(chunks)
    if not output_text.strip():
        return {"ok": False, "error": "No answer generated. Increase the token limit or try another model."}
    total_s = max(t_end - t_start, 1e-4)
    ttft_ms = round(((t_first or t_end) - t_start) * 1000.0, 0)
    decode_s = max(t_end - (t_first or t_start), 1e-4)

    if eval_count and eval_duration_ns:
        tokens = int(eval_count)
        tps = round(tokens / max(eval_duration_ns / 1e9, 1e-4), 2)
    else:
        # Approximate token count only when backend doesn't return exact usage
        tokens = max(1, len(output_text.split()))
        tps = round(tokens / decode_s, 2)

    entry = {
        "ok": True,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "backend": backend,
        "model": model,
        "ttft_ms": ttft_ms,
        "decode_tps": tps,
        "tokens": tokens,
        "total_s": round(total_s, 2),
        "ram_delta_gb": round(max(0.0, ram_peak - ram_before), 2),
        "exact_token_count": bool(eval_count and eval_duration_ns),
        "preview": output_text[:280],
    }
    save_benchmark(entry)
    return entry
