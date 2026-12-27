"""Self-contained Portable Engine & GGUF Model Manager for HybridTier LLM Studio.

Downloads and manages official portable Windows binaries directly inside:
  hybrid_llm_studio/engines/llama_cpp/   (llama-server.exe: Vulkan + CPU AVX2, ~30 MB)
  hybrid_llm_studio/engines/colibri/     (Colibri MoE NVMe streaming, ~22 MB)
  hybrid_llm_studio/models/              (Direct resumable GGUF downloads from HF)

Zero external installs, zero winget, zero PATH modification required.
"""

from __future__ import annotations

import atexit
from collections import deque

from engine_control import Server
import hashlib
import os
import re
import sys
import threading
import time
import zipfile
from typing import Any

import requests

APP_DIR = (
    os.path.dirname(os.path.abspath(sys.executable))
    if getattr(sys, "frozen", False)
    else os.path.dirname(os.path.abspath(__file__))
)
ENGINES_DIR = os.path.join(APP_DIR, "engines")
LLAMA_DIR = os.path.join(ENGINES_DIR, "llama_cpp")
COLIBRI_PORTABLE_DIR = os.path.join(ENGINES_DIR, "colibri")
MODELS_DIR = os.path.join(APP_DIR, "models")

EMBEDDED_LLAMA_URL = "http://127.0.0.1:8080"

STARTER_GGUF_MODELS: tuple[dict[str, Any], ...] = (
    {
        "id": "qwen25-0.5b-q4",
        "name": "Qwen 2.5 0.5B Instruct (Q4_K_M)",
        "size_label": "~0.40 GB",
        "filename": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "url": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "tag": "Instant test · Any PC",
    },
    {
        "id": "qwen25-3b-q4",
        "name": "Qwen 2.5 3B Instruct (Q4_K_M)",
        "size_label": "~1.93 GB",
        "filename": "qwen2.5-3b-instruct-q4_k_m.gguf",
        "url": "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
        "tag": "Best fast Hindi/English chat",
    },
    {
        "id": "mistral-nemo-12b-abliterated-q4",
        "name": "Mistral-NeMo 12B Abliterated (Q4_K_M)",
        "size_label": "~7.48 GB",
        "filename": "Mistral-Nemo-Instruct-2407-abliterated.Q4_K_M.gguf",
        "url": "https://huggingface.co/QuantFactory/Mistral-NeMo-Instruct-2407-abliterated-GGUF/resolve/main/Mistral-Nemo-Instruct-2407-abliterated.Q4_K_M.gguf",
        "tag": "Uncensored · 16 GB RAM",
    },
)

# Background job state
_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}
SERVER = Server(os.path.join(APP_DIR, "data"))
atexit.register(SERVER.stop)
_QUEUE = deque()
_TASKS = {}
_RUNNING = False


def _ensure_dirs() -> None:
    os.makedirs(LLAMA_DIR, exist_ok=True)
    os.makedirs(COLIBRI_PORTABLE_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)


def _find_exe_recursive(root: str, target_name: str) -> str | None:
    if not os.path.isdir(root):
        return None
    target_low = target_name.lower()
    for dirpath, _, files in os.walk(root):
        for fn in files:
            if fn.lower() == target_low:
                return os.path.join(dirpath, fn)
    return None


def find_portable_llama_server() -> str | None:
    return _find_exe_recursive(LLAMA_DIR, "llama-server.exe")


def find_portable_colibri() -> str | None:
    for cand in ("qwen36.exe", "colibri.exe", "coli.exe"):
        hit = _find_exe_recursive(COLIBRI_PORTABLE_DIR, cand)
        if hit:
            return hit
    return None


def list_local_gguf_models() -> list[dict[str, Any]]:
    _ensure_dirs()
    out: list[dict[str, Any]] = []
    for fn in sorted(os.listdir(MODELS_DIR)):
        if fn.lower().endswith(".gguf"):
            fp = os.path.join(MODELS_DIR, fn)
            try:
                sz_gb = round(os.path.getsize(fp) / (1024**3), 2)
            except OSError:
                sz_gb = 0.0
            out.append({"name": fn, "size_gb": sz_gb, "path": fp})
    return out


def is_embedded_llama_online() -> bool:
    try:
        r = requests.get(f"{EMBEDDED_LLAMA_URL}/health", timeout=1.0)
        if r.status_code == 200:
            return True
    except Exception:
        pass
    try:
        r = requests.get(f"{EMBEDDED_LLAMA_URL}/v1/models", timeout=1.0)
        return r.status_code == 200
    except Exception:
        return False


def get_embedded_llama_status() -> dict[str, Any]:
    exe = find_portable_llama_server()
    online = is_embedded_llama_online()
    models: list[str] = []
    if online:
        try:
            r = requests.get(f"{EMBEDDED_LLAMA_URL}/v1/models", timeout=1.2)
            if r.status_code == 200:
                data = r.json() or {}
                models = [m.get("id", "") for m in data.get("data", [])]
        except Exception:
            pass
    managed = SERVER.status(online)
    if not models and online and managed["model"]:
        models = [managed["model"]]
    return {
        "installed": bool(exe),
        "exe": exe,
        "online": online,
        "url": EMBEDDED_LLAMA_URL,
        "active_model": managed["model"] if online else None,
        "managed": managed,
        "live_models": models,
    }


def _set_job(job_id: str, **updates: Any) -> None:
    with _LOCK:
        cur = _JOBS.get(job_id, {})
        if cur.get("status") in ("pausing", "cancelling") and updates.get("status") == "downloading":
            return
        cur.update(updates)
        cur["updated_at"] = time.strftime("%H:%M:%S")
        _JOBS[job_id] = cur


def _reserve_job(job_id: str, status: str, label: str) -> bool:
    with _LOCK:
        if _JOBS.get(job_id, {}).get("status") in ("resolving", "downloading", "extracting", "paused", "queued", "pausing", "cancelling", "verifying"):
            return False
        _JOBS[job_id] = {"status": status, "label": label, "pct": 0,
                         "updated_at": time.strftime("%H:%M:%S")}
        return True


class Interrupted(Exception):
    pass


def _checkpoint(job_id, verifying=False):
    with _LOCK:
        job = _JOBS.get(job_id, {})
        if job.get("status") in ("pausing", "cancelling"):
            raise Interrupted
        if verifying:
            job["status"] = "verifying"


def _digest(path):
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def _download_file(url: str, dest_path: str, job_id: str, label: str, expected=None) -> None:
    # Two repositories can have the same basename. Keep their partial files separate.
    source = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    part_path = f"{dest_path}.{source}.part"
    headers = {"User-Agent": "HybridTier-LLM/1.0", "Accept-Encoding": "identity"}
    downloaded = os.path.getsize(part_path) if os.path.exists(part_path) else 0
    if downloaded > 0:
        headers["Range"] = f"bytes={downloaded}-"

    with requests.get(url, stream=True, headers=headers, timeout=60, allow_redirects=True) as r:
        if r.status_code == 416:
            # A stale or oversized partial file is not proof of completion.
            if downloaded:
                os.remove(part_path)
            raise RuntimeError("Server rejected the saved offset. Retry for a fresh download.")
        if r.status_code not in (200, 206):
            raise RuntimeError(f"HTTP {r.status_code} downloading {label}")
        if r.status_code == 206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", ""))
            if not match:
                raise RuntimeError("Missing or invalid Content-Range.")
            start, end, total = map(int, match.groups())
            if start != downloaded or not start <= end < total:
                raise RuntimeError("Invalid resume offset or range.")
            mode = "ab"
        else:
            mode = "wb"
            downloaded = 0
            length = r.headers.get("Content-Length")
            total = int(length) if length is not None else None

        t0 = time.perf_counter()
        bytes_since = 0
        with open(part_path, mode) as f:
            for chunk in r.iter_content(chunk_size=1024 * 512):
                _checkpoint(job_id)
                if not chunk:
                    continue
                if r.status_code == 206 and downloaded + len(chunk) > end + 1:
                    raise RuntimeError("Received more data than the requested range.")
                f.write(chunk)
                downloaded += len(chunk)
                bytes_since += len(chunk)
                elapsed = max(time.perf_counter() - t0, 1e-3)
                speed_mbs = (bytes_since / (1024**2)) / elapsed
                pct = round((downloaded / total) * 100.0, 1) if total else None
                _set_job(
                    job_id,
                    status="downloading",
                    label=label,
                    downloaded_mb=round(downloaded / (1024**2), 1),
                    total_mb=round(total / (1024**2), 1) if total else None,
                    pct=pct,
                    speed_mbs=round(speed_mbs, 2),
                )
    _checkpoint(job_id, verifying=True)
    if not downloaded or (total is not None and downloaded != total):
        raise RuntimeError(f"Incomplete download ({downloaded} of {total} bytes). Retry to resume.")
    if dest_path.lower().endswith(".gguf"):
        with open(part_path, "rb") as f:
            valid = f.read(4) == b"GGUF"
        if not valid:
            os.remove(part_path)
            raise RuntimeError("The server did not return a GGUF model.")
    if expected and _digest(part_path) != expected:
        os.remove(part_path)
        raise RuntimeError("SHA-256 mismatch. Existing file was kept.")
    os.replace(part_path, dest_path)


def _asset(rel, asset):
    digest = asset.get("digest") or ""
    if not re.fullmatch(r"sha256:[a-fA-F0-9]{64}", digest):
        raise RuntimeError("Release has no SHA-256 digest. Engine installation stopped.")
    if not re.fullmatch(r"[\w.-]+\.zip", asset["name"], re.I):
        raise RuntimeError("Invalid archive name.")
    return rel.get("tag_name", ""), asset["name"], asset["browser_download_url"], digest[7:].lower()


def _resolve_llama_windows_asset() -> tuple[str, str, str, str]:
    """Find latest official llama.cpp Windows Vulkan x64 zip."""
    rels = requests.get(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15",
        headers={"User-Agent": "HybridTier-LLM/1.0"},
        timeout=15,
    ).json()
    for rel in rels:
        for asset in rel.get("assets", []):
            name = asset.get("name", "")
            if re.match(r"llama-.*-bin-win-vulkan-x64\.zip$", name, re.I):
                return _asset(rel, asset)
    raise RuntimeError("Could not find Windows Vulkan zip in recent llama.cpp releases.")


def _resolve_colibri_windows_asset() -> tuple[str, str, str, str]:
    """Find latest official Colibri Windows x86_64 release zip."""
    rel = requests.get(
        "https://api.github.com/repos/JustVugg/colibri/releases/latest",
        headers={"User-Agent": "HybridTier-LLM/1.0"},
        timeout=15,
    ).json()
    for asset in rel.get("assets", []):
        name = asset.get("name", "")
        if re.match(r"colibri-.*-windows-x86_64\.zip$", name, re.I):
            return _asset(rel, asset)
    raise RuntimeError("Could not find Windows x86_64 zip in latest Colibri release.")


def install_portable_engine_async(engine_id: str) -> dict[str, Any]:
    if engine_id not in ("llama_cpp", "colibri"):
        return {"ok": False, "error": f"Unknown engine: {engine_id}"}
    job_id = f"engine:{engine_id}"
    if not _reserve_job(job_id, "resolving", f"Resolving latest {engine_id}…"):
        return {"ok": True, "job_id": job_id, "message": f"{engine_id} installation is already running."}

    def worker() -> None:
        try:
            _ensure_dirs()
            if engine_id == "llama_cpp":
                tag, name, url, digest = _resolve_llama_windows_asset()
                dest_dir = LLAMA_DIR
            else:
                tag, name, url, digest = _resolve_colibri_windows_asset()
                dest_dir = COLIBRI_PORTABLE_DIR

            zip_path = os.path.join(ENGINES_DIR, name)
            _download_file(url, zip_path, job_id, f"{engine_id} {tag} ({name})", digest)
            _set_job(job_id, status="extracting", label=f"Extracting {name}…", pct=99.0)
            dest_real = os.path.realpath(dest_dir)
            with zipfile.ZipFile(zip_path, "r") as zf:
                for member in zf.infolist():
                    target_path = os.path.realpath(os.path.join(dest_dir, member.filename))
                    if not target_path.startswith(dest_real + os.sep) and target_path != dest_real:
                        raise RuntimeError(f"Unsafe zip entry blocked: {member.filename}")
                zf.extractall(dest_dir)
            try:
                os.remove(zip_path)
            except OSError:
                pass
            _set_job(job_id, status="done", label=f"Installed {engine_id} {tag}", pct=100.0, tag=tag)
        except Exception as exc:
            _set_job(job_id, status="error", error=str(exc), label=f"Failed: {exc}")

    threading.Thread(target=worker, daemon=True).start()
    return {"ok": True, "job_id": job_id, "message": f"Started portable {engine_id} setup inside app folder."}


def download_gguf_async(model_id: str | None = None, custom_url: str | None = None, custom_name: str | None = None, expected=None) -> dict[str, Any]:
    _ensure_dirs()
    url = None
    filename = None
    label = None

    if expected is not None and (not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{64}", expected)):
        return {"ok": False, "error": "Invalid SHA-256."}
    if model_id:
        match = next((m for m in STARTER_GGUF_MODELS if m["id"] == model_id), None)
        if not match:
            return {"ok": False, "error": f"Unknown starter model: {model_id}"}
        url = match["url"]
        filename = match["filename"]
        label = match["name"]
    elif custom_url:
        if not isinstance(custom_url, str) or (custom_name and not isinstance(custom_name, str)):
            return {"ok": False, "error": "Invalid download parameters."}
        url = custom_url.strip()
        if not url.lower().startswith("https://"):
            return {"ok": False, "error": "Use an HTTPS download URL."}
        filename = (custom_name or os.path.basename(url.split("?")[0]) or "model.gguf").strip()
        filename = re.sub(r"[^a-zA-Z0-9._-]", "_", filename)
        if not filename.lower().endswith(".gguf"):
            filename += ".gguf"
        label = filename
    else:
        return {"ok": False, "error": "Provide a starter model_id or custom_url."}

    dest_path = os.path.join(MODELS_DIR, filename)
    job_id = f"model:{os.path.normcase(filename)}"
    if not _reserve_job(job_id, "queued", label):
        return {"ok": True, "job_id": job_id, "message": f"{filename} is already in the queue."}
    with _LOCK:
        _TASKS[job_id] = (url, dest_path, job_id, label, expected)
        _enqueue(job_id)
    return {"ok": True, "job_id": job_id, "message": f"Queued {filename}."}


def _enqueue(key):
    global _RUNNING
    _QUEUE.append(key)
    if not _RUNNING:
        _RUNNING = True
        threading.Thread(target=_worker, daemon=True).start()


def _worker():
    global _RUNNING
    while True:
        with _LOCK:
            if not _QUEUE:
                _RUNNING = False
                return
            key = _QUEUE.popleft()
            job = _JOBS[key]
            task = _TASKS[key]
            job.update(status="downloading", error=None)
        try:
            _download_file(*task)
            state, error = "done", None
        except Interrupted:
            state, error = "paused", None
        except Exception as exc:
            state, error = "error", str(exc)
        with _LOCK:
            if job["status"] == "cancelling":
                state, error = "cancelled", None
            elif job["status"] == "pausing":
                state, error = "paused", None
            job.update(status=state, error=error)
            if state == "done":
                job.update(pct=100, path=task[1], verified=bool(task[4]))
            if state in ("done", "cancelled"):
                del _TASKS[key]


def control_download(key, action):
    with _LOCK:
        if not isinstance(key, str) or key not in _TASKS:
            return {"ok": False, "error": "No such pending download."}
        job = _JOBS[key]
        status = job["status"]
        if action == "resume" and status in ("paused", "error"):
            job.update(status="queued", error=None)
            _enqueue(key)
        elif action in ("pause", "cancel") and status == "downloading":
            job["status"] = "pausing" if action == "pause" else "cancelling"
        elif action in ("pause", "cancel") and status in ("queued", "paused", "error"):
            if status == "queued":
                _QUEUE.remove(key)
            job["status"] = "paused" if action == "pause" else "cancelled"
            job["error"] = None
            if action == "cancel":
                del _TASKS[key]
        else:
            return {"ok": False, "error": "Action unavailable for this transfer."}
        return {"ok": True, "status": job["status"]}


def start_embedded_llama(model_path, hw, gpu, options):
    from engine_control import plan_launch
    exe = find_portable_llama_server()
    if not exe:
        return {"ok": False, "error": "Install the portable llama.cpp engine first."}
    path = os.path.realpath(os.path.join(MODELS_DIR, model_path))
    if not path.lower().endswith(".gguf") or not os.path.isfile(path):
        return {"ok": False, "error": "Select an existing GGUF model."}
    try:
        config = plan_launch(os.path.getsize(path), hw, gpu, options)
        return SERVER.start(exe, path, config)
    except (OSError, TypeError, ValueError, OverflowError) as exc:
        return {"ok": False, "error": str(exc)}


def stop_embedded_llama():
    return SERVER.stop()


def search_hf_gguf_models(query: str, limit: int = 12) -> dict[str, Any]:
    """Search Hugging Face Hub live for open-source GGUF models."""
    q = (query or "").strip() or "qwen2.5 gguf"
    if "gguf" not in q.lower():
        search_q = f"{q} gguf"
    else:
        search_q = q
    try:
        r = requests.get(
            "https://huggingface.co/api/models",
            params={
                "search": search_q,
                "filter": "gguf",
                "sort": "downloads",
                "direction": "-1",
                "limit": max(5, min(limit, 30)),
            },
            headers={"User-Agent": "HybridTier-LLM/1.0"},
            timeout=12,
        )
        if r.status_code != 200:
            return {"ok": False, "error": f"Hugging Face HTTP {r.status_code}"}
        items = []
        for m in (r.json() or []):
            repo_id = m.get("id") or m.get("modelId") or ""
            if not repo_id:
                continue
            items.append({
                "repo_id": repo_id,
                "downloads": int(m.get("downloads") or 0),
                "likes": int(m.get("likes") or 0),
                "pipeline_tag": m.get("pipeline_tag") or "text-generation",
                "gated": bool(m.get("gated", False)),
            })
        return {"ok": True, "query": q, "models": items}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def list_hf_repo_ggufs(repo_id: str, total_ram_gb: float = 16.0) -> dict[str, Any]:
    """List downloadable .gguf files inside any Hugging Face repo with sizes & RAM fit."""
    repo_id = (repo_id or "").strip().strip("/")
    if not repo_id or "/" not in repo_id:
        return {"ok": False, "error": "Invalid Hugging Face repo ID (expected owner/repo)."}
    try:
        # ?blobs=true returns all repo files (including nested subdirs) with exact sizes in one call
        r = requests.get(
            f"https://huggingface.co/api/models/{repo_id}",
            params={"blobs": "true"},
            headers={"User-Agent": "HybridTier-LLM/1.0"},
            timeout=12,
        )
        if r.status_code != 200:
            return {"ok": False, "error": f"Hugging Face HTTP {r.status_code} for {repo_id}"}
        safe_ram = max(2.0, total_ram_gb - max(3.5, total_ram_gb * 0.25))
        files = []
        for entry in ((r.json() or {}).get("siblings") or []):
            path = entry.get("rfilename") or ""
            if not path.lower().endswith(".gguf"):
                continue
            size_bytes = int(entry.get("size") or (entry.get("lfs") or {}).get("size") or 0)
            size_gb = round(size_bytes / (1024**3), 2)
            # Check fit against RAM
            if size_gb <= safe_ram * 0.72:
                fit = "OPTIMAL"
            elif size_gb <= safe_ram:
                fit = "TIGHT"
            else:
                fit = "TOO-BIG"
            dl_url = f"https://huggingface.co/{repo_id}/resolve/main/{path}"
            files.append({
                "filename": os.path.basename(path),
                "repo_path": path,
                "sha256": (entry.get("lfs") or {}).get("sha256"),
                "size_gb": size_gb,
                "fit": fit,
                "url": dl_url,
            })
        files.sort(key=lambda x: x["size_gb"])
        return {"ok": True, "repo_id": repo_id, "safe_ram_gb": round(safe_ram, 1), "files": files}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def delete_local_gguf(filename: str) -> dict[str, Any]:
    name = os.path.basename((filename or "").strip())
    if not name or not name.lower().endswith(".gguf"):
        return {"ok": False, "error": "Invalid GGUF filename."}
    fp = os.path.join(MODELS_DIR, name)
    if not os.path.isfile(fp):
        return {"ok": False, "error": f"Not found: {name}"}
    try:
        os.remove(fp)
        return {"ok": True, "message": f"Deleted {name}"}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def get_bootstrap_status() -> dict[str, Any]:
    with _LOCK:
        jobs_copy = {key: job.copy() for key, job in _JOBS.items()}
    return {
        "engines_dir": ENGINES_DIR,
        "models_dir": MODELS_DIR,
        "llama_cpp": get_embedded_llama_status(),
        "colibri_portable": {
            "installed": bool(find_portable_colibri()),
            "exe": find_portable_colibri(),
            "dir": COLIBRI_PORTABLE_DIR,
        },
        "local_ggufs": list_local_gguf_models(),
        "starter_catalog": list(STARTER_GGUF_MODELS),
        "jobs": jobs_copy,
    }
