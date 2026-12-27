"""Unified All-Engines Hub for HybridTier LLM Studio.

Discovers and aggregates every local LLM runtime & model cache on the system
into one single control center:
  - Ollama (live models + blob integrity + unload RAM + remove broken manifests)
  - Colibri (live download shards + start/stop server)
  - Hugging Face Hub cache (~/.cache/huggingface/hub)
  - LM Studio (~/.lmstudio/models)
  - Jan (~/jan/models)
  - External CLI engines (llama-server, BigMoeOnEdge/bmoe-server, openset-llm)
"""

from __future__ import annotations

import os
import shutil
import subprocess
from typing import Any

import requests

from engine_bootstrap import list_local_gguf_models
from runtime_manager import OLLAMA_URL, get_colibri_status, get_ollama_status


def _dir_size_gb(path: str) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return round(total / (1024**3), 2)


def scan_huggingface_cache() -> list[dict[str, Any]]:
    root = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    items: list[dict[str, Any]] = []
    if not os.path.isdir(root):
        return items
    for name in sorted(os.listdir(root)):
        if not name.startswith("models--"):
            continue
        full = os.path.join(root, name)
        if not os.path.isdir(full):
            continue
        # Measure blobs/ once when present to avoid double-counting snapshot links/copies
        blobs_dir = os.path.join(full, "blobs")
        measure_dir = blobs_dir if os.path.isdir(blobs_dir) else full
        repo = name[len("models--"):].replace("--", "/")
        items.append({
            "repo": repo,
            "size_gb": _dir_size_gb(measure_dir),
            "path": full,
        })
    return items


def scan_gguf_folder(folder: str, label: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not os.path.isdir(folder):
        return items
    for root, _, files in os.walk(folder):
        for fn in files:
            if fn.lower().endswith(".gguf"):
                fp = os.path.join(root, fn)
                try:
                    sz = round(os.path.getsize(fp) / (1024**3), 2)
                except OSError:
                    sz = 0.0
                items.append({"name": fn, "size_gb": sz, "source": label, "path": fp})
    return items


def get_unified_hub() -> dict[str, Any]:
    oll = get_ollama_status()
    col = get_colibri_status()
    hf = scan_huggingface_cache()
    lmstudio = scan_gguf_folder(os.path.join(os.path.expanduser("~"), ".lmstudio", "models"), "LM Studio")
    jan = scan_gguf_folder(os.path.join(os.path.expanduser("~"), "jan", "models"), "Jan")

    extras = [
        {"id": "llama_cpp", "name": "llama.cpp (llama-server / llama-cli)", "path": shutil.which("llama-server") or shutil.which("llama-cli")},
        {"id": "bigmoeonedge", "name": "BigMoeOnEdge (bmoe-server)", "path": shutil.which("bmoe-server")},
        {"id": "openset_llm", "name": "openset-llm (Ternary 27B CPU)", "path": shutil.which("openset-llm")},
        {"id": "lm_studio", "name": "LM Studio", "path": os.path.join(os.path.expanduser("~"), ".lmstudio") if os.path.isdir(os.path.join(os.path.expanduser("~"), ".lmstudio")) else None},
        {"id": "jan", "name": "Jan Desktop", "path": os.path.join(os.path.expanduser("~"), "jan") if os.path.isdir(os.path.join(os.path.expanduser("~"), "jan")) else None},
    ]

    # Loaded models currently consuming RAM in Ollama
    ollama_loaded: list[dict[str, Any]] = []
    if oll["online"]:
        try:
            r = requests.get(f"{OLLAMA_URL}/api/ps", timeout=1.5)
            if r.status_code == 200:
                for m in (r.json() or {}).get("models", []):
                    ollama_loaded.append({
                        "name": m.get("name", ""),
                        "ram_gb": round((m.get("size") or 0) / (1024**3), 2),
                    })
        except Exception:
            pass

    built_in_ggufs = list_local_gguf_models()
    total_local_gb = 0.0
    for m in oll["models"]:
        if m.get("healthy", True) and m.get("size_gb"):
            total_local_gb += float(m["size_gb"])
    total_local_gb += float(col.get("shards_gb") or 0.0)
    for h in hf:
        total_local_gb += float(h.get("size_gb") or 0.0)
    for g in lmstudio + jan + built_in_ggufs:
        total_local_gb += float(g.get("size_gb") or 0.0)

    return {
        "total_cached_gb": round(total_local_gb, 2),
        "built_in_models": built_in_ggufs,
        "ollama": {**oll, "loaded_in_ram": ollama_loaded},
        "colibri": col,
        "huggingface_cache": hf,
        "other_ggufs": lmstudio + jan,
        "external_engines": extras,
    }


def ollama_unload_model(model: str) -> dict[str, Any]:
    try:
        r = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": model, "keep_alive": 0},
            timeout=10,
        )
        return {"ok": r.status_code == 200, "message": f"Unloaded {model} from RAM"}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def ollama_remove_model(model: str) -> dict[str, Any]:
    exe = shutil.which("ollama")
    if not exe:
        return {"ok": False, "error": "ollama executable not found"}
    try:
        res = subprocess.run(
            [exe, "rm", model],
            capture_output=True,
            text=True,
            timeout=15,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        return {
            "ok": res.returncode == 0,
            "message": (res.stdout or res.stderr or f"Removed {model}").strip(),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
