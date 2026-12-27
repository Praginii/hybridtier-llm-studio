"""HybridTier LLM Studio — Flask server & OpenAI-compatible hybrid auto-router.

Serves:
  - Interactive 4-tier hybrid dashboard on http://127.0.0.1:5055
  - Live hardware telemetry & optional unbuffered NVMe benchmark API
  - Model placement planner + custom model swap-trap calculator
  - Runtime controls (Colibri + Ollama) & real token/sec benchmarker
  - OpenAI-compatible auto-router at http://127.0.0.1:5055/v1/chat/completions
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import webbrowser

import requests
from flask import Flask, Response, jsonify, render_template, request, stream_with_context

from engine_bootstrap import (
    EMBEDDED_LLAMA_URL,
    delete_local_gguf,
    download_gguf_async,
    get_bootstrap_status,
    install_portable_engine_async,
    list_hf_repo_ggufs,
    search_hf_gguf_models,
    start_embedded_llama,
    stop_embedded_llama,
)
from engine_hub import get_unified_hub, ollama_remove_model, ollama_unload_model
from hardware_probe import probe_all, run_disk_read_benchmark
from planner import build_plan, compute_custom_plan
from runtime_manager import (
    APP_DIR,
    COLIBRI_URL,
    OLLAMA_URL,
    benchmark_live_llm,
    colibri_action,
    detect_all_runtimes,
    iter_generation,
    load_benchmarks,
    resolve_auto_backend,
    start_ollama_server,
)
import native_api
import orchestrator
from studio_v2 import api, gpu_sample
from turbo_manager import enable_turbo_mode, get_turbo_status, restore_default_mode

_RES_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
app = Flask(
    __name__,
    template_folder=os.path.join(_RES_DIR, "templates"),
    static_folder=os.path.join(_RES_DIR, "static"),
)

app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
app.register_blueprint(api)
app.register_blueprint(native_api.native)


def _safe_int(val, default: int, lo: int | None = None, hi: int | None = None) -> int:
    try:
        v = int(val)
    except (TypeError, ValueError):
        v = default
    if lo is not None:
        v = max(lo, v)
    if hi is not None:
        v = min(hi, v)
    return v


def _safe_float(val, default: float, lo: float | None = None, hi: float | None = None) -> float:
    try:
        v = float(val)
    except (TypeError, ValueError):
        v = default
    if lo is not None:
        v = max(lo, v)
    if hi is not None:
        v = min(hi, v)
    return v

# Cache last live disk benchmark in memory (and persist to data/disk_bench.json)
_DISK_BENCH_FILE = os.path.join(APP_DIR, "data", "disk_bench.json")
_DISK_BENCH: dict | None = None
_HW_CACHE: dict | None = None
_HW_CACHE_TS: float = 0.0
_CACHE_LOCK = threading.Lock()


def _load_saved_disk_bench() -> dict | None:
    global _DISK_BENCH
    if _DISK_BENCH is not None:
        return _DISK_BENCH
    if os.path.exists(_DISK_BENCH_FILE):
        try:
            with open(_DISK_BENCH_FILE, "r", encoding="utf-8") as f:
                _DISK_BENCH = json.load(f)
                return _DISK_BENCH
        except Exception:
            pass
    return None


def _get_hw(force: bool = False) -> dict:
    global _HW_CACHE, _HW_CACHE_TS
    with _CACHE_LOCK:
        if force or _HW_CACHE is None or (time.time() - _HW_CACHE_TS) > 8.0:
            _HW_CACHE = probe_all()
            _HW_CACHE_TS = time.time()
        return _HW_CACHE


@app.get("/favicon.ico")
def favicon():
    return "", 204


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/hardware")
def api_hardware():
    force = request.args.get("refresh") == "1"
    hw = _get_hw(force=force)
    disk_bench = _load_saved_disk_bench()
    return jsonify({"hardware": hw, "disk_bench": disk_bench})


@app.route("/api/plan")
def api_plan():
    hw = _get_hw()
    disk_bench = _load_saved_disk_bench()
    measured_bw = disk_bench.get("read_gbs") if (disk_bench and disk_bench.get("ok")) else None
    return jsonify(build_plan(hw, measured_disk_gbs=measured_bw))


@app.route("/api/custom-plan", methods=["POST"])
def api_custom_plan():
    body = request.get_json(silent=True) or {}
    hw = _get_hw()
    disk_bench = _load_saved_disk_bench()
    measured_bw = disk_bench.get("read_gbs") if (disk_bench and disk_bench.get("ok")) else None
    result = compute_custom_plan(
        hw=hw,
        total_params_b=_safe_float(body.get("total_params_b"), 27.0, 0.5, 1000.0),
        active_params_b=_safe_float(body.get("active_params_b"), 3.0, 0.5, 1000.0),
        bits_per_weight=_safe_float(body.get("bits_per_weight"), 4.5, 1.0, 16.0),
        is_moe=bool(body.get("is_moe", False)),
        use_naive_swap=bool(body.get("use_naive_swap", False)),
        measured_disk_gbs=measured_bw,
    )
    return jsonify(result)


@app.route("/api/benchmark/disk", methods=["POST"])
def api_disk_bench():
    global _DISK_BENCH
    body = request.get_json(silent=True) or {}
    size_mb = _safe_int(body.get("size_mb"), 128, 32, 512)
    res = run_disk_read_benchmark(size_mb=size_mb)
    if res.get("ok"):
        _DISK_BENCH = res
        os.makedirs(os.path.dirname(_DISK_BENCH_FILE), exist_ok=True)
        with open(_DISK_BENCH_FILE, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    return jsonify(res)


@app.route("/api/runtimes")
def api_runtimes():
    return jsonify(detect_all_runtimes())


@app.route("/api/hub")
def api_hub():
    return jsonify(get_unified_hub())


@app.route("/api/ollama/unload", methods=["POST"])
def api_ollama_unload():
    body = request.get_json(silent=True) or {}
    model = (body.get("model") or "").strip()
    if not model:
        return jsonify({"ok": False, "error": "Missing model name"}), 400
    return jsonify(ollama_unload_model(model))


@app.route("/api/ollama/remove", methods=["POST"])
def api_ollama_remove():
    body = request.get_json(silent=True) or {}
    model = (body.get("model") or "").strip()
    if not model:
        return jsonify({"ok": False, "error": "Missing model name"}), 400
    return jsonify(ollama_remove_model(model))


@app.route("/api/turbo/status")
def api_turbo_status():
    return jsonify(get_turbo_status(_get_hw()))


@app.route("/api/turbo/enable", methods=["POST"])
def api_turbo_enable():
    body = request.get_json(silent=True) or {}
    hw = _get_hw()
    pin_p = bool(body.get("pin_p_cores", False))
    p_count = int(hw["cpu"].get("p_cores") or 4)
    return jsonify(enable_turbo_mode(pin_p_cores=pin_p, p_core_count=p_count))


@app.route("/api/turbo/restore", methods=["POST"])
def api_turbo_restore():
    return jsonify(restore_default_mode())


@app.route("/api/bootstrap/status")
def api_bootstrap_status():
    return jsonify(get_bootstrap_status())


@app.route("/api/bootstrap/install/<engine_id>", methods=["POST"])
def api_bootstrap_install(engine_id: str):
    return jsonify(install_portable_engine_async(engine_id))


@app.route("/api/bootstrap/download-model", methods=["POST"])
def api_bootstrap_download_model():
    body = request.get_json(silent=True) or {}
    return jsonify(download_gguf_async(
        model_id=body.get("model_id"),
        custom_url=body.get("url"),
        custom_name=body.get("filename"),
        expected=body.get("sha256"),
    ))


@app.route("/api/embedded/start", methods=["POST"])
def api_embedded_start():
    body = request.get_json(silent=True) or {}
    model = body.get("model_path")
    if not isinstance(model, str) or not model.strip():
        return jsonify(ok=False, error="Select a GGUF model first."), 400
    return jsonify(start_embedded_llama(model.strip(), _get_hw(), gpu_sample(), body))


@app.route("/api/embedded/stop", methods=["POST"])
def api_embedded_stop():
    return jsonify(stop_embedded_llama())


@app.route("/api/models/search")
def api_models_search():
    q = request.args.get("q", "qwen2.5")
    limit = _safe_int(request.args.get("limit"), 12, 5, 30)
    return jsonify(search_hf_gguf_models(q, limit=limit))


@app.route("/api/models/files")
def api_models_files():
    repo = request.args.get("repo", "")
    hw = _get_hw()
    return jsonify(list_hf_repo_ggufs(repo, total_ram_gb=float(hw["memory"]["total_gb"])))


@app.route("/api/models/delete", methods=["POST"])
def api_models_delete():
    body = request.get_json(silent=True) or {}
    return jsonify(delete_local_gguf(body.get("filename", "")))


@app.route("/api/ollama/start", methods=["POST"])
def api_ollama_start():
    return jsonify(start_ollama_server())


@app.route("/api/colibri/<action>", methods=["POST"])
def api_colibri_action(action: str):
    return jsonify(colibri_action(action))


@app.route("/api/benchmarks")
def api_benchmarks():
    return jsonify({"benchmarks": load_benchmarks()})


@app.route("/api/benchmark/llm", methods=["POST"])
def api_benchmark_llm():
    body = request.get_json(silent=True) or {}
    backend = (body.get("backend") or "ollama").strip()
    model = (body.get("model") or "").strip()
    prompt = (body.get("prompt") or "Explain in 3 short sentences how hybrid CPU, RAM, and NVMe streaming speeds up local LLMs.").strip()
    max_tokens = _safe_int(body.get("max_tokens"), 128, 16, 512)
    if not model:
        return jsonify({"ok": False, "error": "Please select a model."}), 400
    return jsonify(benchmark_live_llm(backend, model, prompt, max_tokens=max_tokens))


@app.route("/api/chat/stream", methods=["POST"])
def api_chat_stream():
    """Real-time SSE streaming chat endpoint with live TTFT & tok/s telemetry."""
    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict) or not isinstance(body.get("model", "auto"), str):
        return jsonify({"error": "Expected a JSON object with a string model."}), 400
    requested = body.get("model", "auto").strip() or "auto"
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
        return jsonify({"error": "Expected a non-empty messages array of objects."}), 400
    max_tokens = _safe_int(body.get("max_tokens"), 768, 1, 8192)
    temperature = _safe_float(body.get("temperature"), 0.6, 0.0, 1.5)
    allow_think = bool(body.get("think", False))

    if requested == "hybridtier" or requested.startswith("native:"):
        return native_api.completion(body)
    target = resolve_auto_backend(requested)
    if not target:
        return jsonify({"error": "Requested model unavailable. Check the selected engine or choose auto."}), 503

    if target["backend"] == "native":
        return native_api.completion(dict(body, model=target["model"]))
    backend = target["backend"]
    model = target["model"]
    rec_threads = min(os.cpu_count() or 4, int((_HW_CACHE or {}).get("cpu", {}).get("recommended_threads") or 4))

    def event_stream():
        def sse(obj: dict) -> str:
            return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

        yield sse({"type": "meta", "backend": backend, "model": model})
        t0 = time.perf_counter()
        t_first = None
        eval_count = None
        eval_duration_ns = None
        approx_chars = 0

        try:
            if backend == "ollama":
                url = f"{OLLAMA_URL}/api/chat"
                payload = {
                    "model": model,
                    "messages": messages,
                    "stream": True,
                    "think": allow_think,
                    "keep_alive": "10m",
                    "options": {
                        "num_predict": max_tokens,
                        "temperature": temperature,
                        "num_ctx": 2048 if max_tokens <= 1024 else min(12288, max_tokens + 2048),
                        "num_thread": rec_threads,
                    },
                }
            else:
                url = f"{EMBEDDED_LLAMA_URL}/v1/chat/completions" if backend == "embedded" else f"{COLIBRI_URL}/v1/chat/completions"
                payload = {
                    "model": model,
                    "messages": messages,
                    "stream": True,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }

            with requests.post(url, json=payload, stream=True, timeout=240) as r:
                if r.status_code != 200:
                    if r.status_code >= 500:
                        orchestrator.failed(backend,model)
                    yield sse({"type": "error", "error": f"HTTP {r.status_code}: {r.text[:300]}"})
                    return
                for data in iter_generation(r, backend):
                    if backend == "ollama":
                        msg = data.get("message") or {}
                        thinking = msg.get("thinking")
                        if data.get("done"):
                            eval_count = data.get("eval_count")
                            eval_duration_ns = data.get("eval_duration")
                    else:
                        msg = (data.get("choices") or [{}])[0].get("delta") or {}
                        thinking = msg.get("reasoning_content") or msg.get("reasoning")
                    for kind, chunk in (("thinking", thinking), ("token", msg.get("content"))):
                        if chunk:
                            if t_first is None:
                                t_first = time.perf_counter()
                            approx_chars += len(chunk)
                            yield sse({"type": kind, "text": chunk})

            if not approx_chars:
                yield sse({"type": "error", "error": "The model returned no text."})
                return
            t_end = time.perf_counter()
            ttft_ms = round(((t_first or t_end) - t0) * 1000.0, 0)
            decode_s = max(t_end - (t_first or t0), 1e-4)
            if eval_count and eval_duration_ns:
                tokens = int(eval_count)
                tps = round(tokens / max(eval_duration_ns / 1e9, 1e-4), 2)
                exact = True
            else:
                tokens = max(1, approx_chars // 4)
                tps = round(tokens / decode_s, 2)
                exact = False

            if exact:
                orchestrator.observe(backend, model, tokens, tps)
            yield sse({
                "type": "done",
                "backend": backend,
                "model": model,
                "ttft_ms": ttft_ms,
                "decode_tps": tps,
                "tokens": tokens,
                "exact": exact,
                "total_s": round(t_end - t0, 2),
            })
        except Exception as exc:
            if isinstance(exc, requests.RequestException):
                orchestrator.failed(backend,model)
            yield sse({"type": "error", "error": str(exc)})

    return Response(
        stream_with_context(event_stream()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/report.md")
def api_export_report():
    hw = _get_hw()
    disk_bench = _load_saved_disk_bench()
    measured_bw = disk_bench.get("read_gbs") if (disk_bench and disk_bench.get("ok")) else None
    plan = build_plan(hw, measured_disk_gbs=measured_bw)
    benches = load_benchmarks()

    lines = [
        "# HybridTier LLM — System-Specific Architecture Report",
        "",
        f"Generated: `{hw['timestamp']}`  |  Host: `{hw['hostname']}`  |  Tier: **{hw['hw_tier']}**",
        "",
        "## 1. Live Hardware Baseline",
        f"- **CPU:** {hw['cpu']['name']} ({hw['cpu']['physical_cores']}C / {hw['cpu']['logical_threads']}T"
        + (f" — {hw['cpu']['p_cores']}P + {hw['cpu']['e_cores']}E hybrid" if hw["cpu"]["is_hybrid"] else "")
        + f", AVX2={hw['cpu']['avx2']}, AVX-512={hw['cpu']['avx512']})",
        f"- **RAM:** {hw['memory']['total_gb']} GB {hw['memory']['type']} "
        + (f"@ {hw['memory']['configured_mts']} MT/s, {hw['memory']['bus_width_bits']}-bit" if hw["memory"]["configured_mts"] else "")
        + f" — Peak **{hw['memory']['peak_bandwidth_gbs']} GB/s** (Effective: {hw['memory']['effective_bandwidth_gbs']} GB/s)",
        f"- **GPU:** "
        + (", ".join(f"{g['name']} ({'Discrete' if g['discrete'] else 'Integrated/Shared'}, {g['backend'].upper()})" for g in hw["gpu"]["devices"]) or "CPU Only"),
        f"- **Vulkan:** {'Available' if hw['gpu']['vulkan_available'] else 'Not detected'}",
        f"- **Storage:** {hw['storage']['drive']} ({hw['storage']['media_type']} / {hw['storage']['bus_type']}), "
        f"**{hw['storage']['free_gb']} GB free** / {hw['storage']['total_gb']} GB total | Pagefile: {hw['storage']['pagefile_allocated_gb']} GB",
    ]
    if disk_bench and disk_bench.get("ok"):
        lines.append(
            f"- **Measured NVMe Read:** **{disk_bench['read_gbs']} GB/s** "
            f"(Write: {disk_bench['write_gbs']} GB/s, Unbuffered={disk_bench['unbuffered']})"
        )

    lines += [
        "",
        "## 2. 4-Tier Adaptive Placement Strategy",
        "Instead of OS pagefile swapping (which causes dense-model thrashing and SSD wear), HybridTier assigns weights explicitly by tier:",
        "1. **Tier 0 (Discrete VRAM, if present):** Full dense layers + hot experts + KV cache.",
        "2. **Tier 1 (System RAM, bandwidth-bound):** 100% resident small/medium dense models (Q4_K_M), ternary 27B models (Bonsai ~6 GB), or MoE dense trunks + learned LRU expert cache.",
        "3. **Tier 2 (Integrated GPU via Vulkan):** Offloads dense/attention/hot-expert slices when benchmarked faster than CPU-only (avoids SYCL/OpenVINO overhead on Intel UHD).",
        "4. **Tier 3 (NVMe App-Level Streaming):** Streams cold sparse MoE experts on demand (Colibri / BigMoeOnEdge / llama.cpp `O_DIRECT`). Never uses OS swap for dense overflow.",
        "",
        "## 3. Model Placement Matrix (Estimates vs. Hardware)",
        "| Model | Arch | Size | Verdict | Backend | Est. Decode (tok/s)* | RAM Dense / Cache | NVMe Stream | Swap Overflow |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m in plan["models"]:
        p = m["placement"]
        lines.append(
            f"| {m['name']} | {m['architecture'].upper()} | {m['disk_gb']} GB | **{m['fit']}** | "
            f"{m['recommended_backend']} | {m['est_tps_low']}–{m['est_tps_high']} | "
            f"{p['ram_dense_gb']}/{p['ram_cache_gb']} GB | {p['nvme_stream_gb']} GB | {p['swap_overflow_gb']} GB |"
        )
    lines.append("")
    lines.append("*Estimated decode ranges are physics-based bandwidth ceilings, not measured benchmarks.*")

    if benches:
        lines += [
            "",
            "## 4. Measured Live Benchmarks",
            "| Time | Backend | Model | TTFT (ms) | Decode (tok/s) | Tokens | RAM Δ (GB) |",
            "|---|---|---|---|---|---|---|",
        ]
        for b in benches[:15]:
            lines.append(
                f"| {b['timestamp']} | {b['backend']} | {b['model']} | {b['ttft_ms']} | **{b['decode_tps']}** | {b['tokens']} | {b['ram_delta_gb']} |"
            )

    md = "\n".join(lines) + "\n"
    return Response(
        md,
        mimetype="text/markdown; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=HybridTier_Architecture_Report.md"},
    )


# ---------------------------------------------------------------------------
# OpenAI-Compatible Hybrid Auto-Router (/v1/models, /v1/chat/completions)
# ---------------------------------------------------------------------------
@app.route("/v1/models")
def openai_models():
    models = [
        {"id": "hybridtier", "object": "model", "owned_by": "hybridtier"},
        {"id": "auto", "object": "model", "owned_by": "hybridtier"},
        {"id": "fast", "object": "model", "owned_by": "hybridtier"},
        {"id": "smart", "object": "model", "owned_by": "hybridtier"},
    ]
    local = native_api.active()
    if local:
        models.append({"id": local, "object": "model", "owned_by": "hybridtier"})
    rt = detect_all_runtimes()
    if rt.get("embedded", {}).get("online"):
        for m in rt["embedded"]["live_models"]:
            models.append({"id": f"embedded:{m}", "object": "model", "owned_by": "embedded-llama"})
    for m in rt["colibri"]["live_models"]:
        models.append({"id": f"colibri:{m}", "object": "model", "owned_by": "colibri"})
    if rt["ollama"]["online"]:
        for m in rt["ollama"]["models"]:
            models.append({"id": f"ollama:{m['name']}", "object": "model", "owned_by": "ollama"})
    return jsonify({"object": "list", "data": models})


@app.route("/v1/chat/completions", methods=["POST"])
def openai_chat_completions():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("model", "auto"), str):
        return jsonify({"error": {"message": "Invalid chat request.", "type": "invalid_request_error"}}), 400
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
        return jsonify({"error": {"message": "Expected a non-empty messages array of objects.",
                                  "type": "invalid_request_error"}}), 400
    req_model = payload.get("model", "auto").strip() or "auto"
    if req_model == "hybridtier" or req_model.startswith("native:"):
        return native_api.completion(payload, openai=True)
    target = resolve_auto_backend(req_model)
    if not target:
        return jsonify({
            "error": {
                "message": "Requested model unavailable. Check the selected engine or choose auto.",
                "type": "server_error",
            }
        }), 503

    if target["backend"] == "native":
        return native_api.completion(dict(payload, model=target["model"]), openai=True)
    forward_payload = dict(payload)
    forward_payload["model"] = target["model"]
    upstream_url = (
        f"{EMBEDDED_LLAMA_URL}/v1/chat/completions"
        if target["backend"] == "embedded"
        else f"{COLIBRI_URL}/v1/chat/completions"
        if target["backend"] == "colibri"
        else f"{OLLAMA_URL}/v1/chat/completions"
    )
    stream = bool(payload.get("stream", False))

    try:
        upstream = requests.post(upstream_url, json=forward_payload, stream=stream, timeout=180)
        if not stream or not upstream.ok:
            return Response(
                upstream.content,
                status=upstream.status_code,
                content_type=upstream.headers.get("Content-Type", "application/json"),
                headers={"X-HybridTier-Backend": target["backend"], "X-HybridTier-Model": target["model"]},
            )

        def generate():
            with upstream:
                for chunk in upstream.iter_content(chunk_size=None):
                    if chunk:
                        yield chunk

        return Response(
            stream_with_context(generate()),
            status=upstream.status_code,
            content_type="text/event-stream",
            headers={"X-HybridTier-Backend": target["backend"], "X-HybridTier-Model": target["model"]},
        )
    except Exception as exc:
        return jsonify({"error": {"message": f"Upstream {target['backend']} error: {exc}"}}), 502


def main():
    port = int(os.environ.get("HYBRIDTIER_PORT", "5055"))
    no_browser = os.environ.get("HYBRIDTIER_NO_BROWSER") == "1"
    url = f"http://127.0.0.1:{port}"
    print(f"HybridTier LLM Studio running at {url}")
    print(f"OpenAI-Compatible Auto-Router:   {url}/v1")
    if not no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
