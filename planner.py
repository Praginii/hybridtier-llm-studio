"""4-Tier Hybrid Placement Planner for HybridTier LLM.

Decides optimal execution engine, memory tier placement (VRAM -> iGPU Vulkan ->
System RAM -> Hot Expert Cache -> NVMe Expert Streaming), threading strategy,
context limit, and physics-based theoretical throughput ceiling for any model
on the probed machine.

Explicitly avoids OS swap/pagefile thrashing by treating NVMe SSD solely as an
app-level sparse MoE expert streaming tier.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    architecture: str  # "dense" | "moe" | "ternary"
    total_params_b: float
    active_params_b: float
    quant_label: str
    bits_per_weight: float
    disk_gb: float
    dense_gb: float  # Always-active trunk/attention/embeddings/shared experts
    engine: str  # "colibri" | "ollama" | "openset-llm" | "bitnet.cpp" | "llama.cpp" | "airllm"
    engine_label: str
    category: str  # "fast" | "balanced" | "smart-cpu" | "moe-stream" | "uncensored" | "anti-pattern"
    tags: tuple[str, ...]
    command: str
    notes: str
    uncensored: bool = False
    supports_vulkan_igpu: bool = False
    supports_lookup_drafts: bool = False
    min_ram_gb: float = 4.0


MODEL_CATALOG: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="bonsai-27b-ptq1",
        name="PrismML Bonsai 27B (PTQ1_0 Ternary)",
        architecture="ternary",
        total_params_b=27.0,
        active_params_b=27.0,
        quant_label="Ternary ~1.76-bit",
        bits_per_weight=1.76,
        disk_gb=5.95,
        dense_gb=5.95,
        engine="openset-llm",
        engine_label="openset-llm / bitnet-style CPU",
        category="smart-cpu",
        tags=("27B", "Ternary", "RAM-Resident", "No-Swap"),
        command="openset-llm --model Bonsai-27B-PTQ1_0.gguf --threads {threads} --ctx 4096",
        notes="Fits a full 27B model completely inside 16 GB RAM (~6 GB) with zero SSD lag.",
        min_ram_gb=10.0,
    ),
    ModelSpec(
        id="bitnet-b158-2b",
        name="BitNet b1.58 2B-4T",
        architecture="ternary",
        total_params_b=2.0,
        active_params_b=2.0,
        quant_label="1.58-bit Ternary",
        bits_per_weight=1.58,
        disk_gb=1.2,
        dense_gb=1.2,
        engine="bitnet.cpp",
        engine_label="microsoft/BitNet (bitnet.cpp)",
        category="fast",
        tags=("Fastest CPU", "1.58-bit", "Low-Power"),
        command="python run_inference.py -m models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf -t {threads}",
        notes="Replaces float multiplies with additions; highest raw CPU tokens/sec.",
        min_ram_gb=4.0,
    ),
    ModelSpec(
        id="qwen25-3b-q4",
        name="Qwen 2.5 3B Instruct (Q4_K_M)",
        architecture="dense",
        total_params_b=3.0,
        active_params_b=3.0,
        quant_label="Q4_K_M (~4.5-bit)",
        bits_per_weight=4.5,
        disk_gb=2.0,
        dense_gb=2.0,
        engine="ollama",
        engine_label="Ollama / llama.cpp",
        category="fast",
        tags=("Instant Chat", "Multilingual", "RAM-Resident"),
        command="ollama run qwen2.5:3b",
        notes="Ultra-responsive daily assistant in Hindi/English; tiny RAM footprint.",
        supports_vulkan_igpu=True,
        min_ram_gb=4.0,
    ),
    ModelSpec(
        id="qwen25-abliterated-7b",
        name="Qwen 2.5 7B Abliterated (Q4_K_M)",
        architecture="dense",
        total_params_b=7.6,
        active_params_b=7.6,
        quant_label="Q4_K_M (~4.5-bit)",
        bits_per_weight=4.5,
        disk_gb=4.7,
        dense_gb=4.7,
        engine="ollama",
        engine_label="Ollama / llama.cpp",
        category="uncensored",
        tags=("Uncensored", "Coding", "Hindi/English"),
        command="ollama run huihui_ai/qwen2.5-abliterated:7b",
        notes="Zero-refusal coding & reasoning model that fits comfortably inside 16 GB RAM.",
        uncensored=True,
        supports_vulkan_igpu=True,
        min_ram_gb=8.0,
    ),
    ModelSpec(
        id="dolphin-llama3-8b",
        name="Dolphin Llama 3 8B (Q4_K_M)",
        architecture="dense",
        total_params_b=8.0,
        active_params_b=8.0,
        quant_label="Q4_K_M (~4.5-bit)",
        bits_per_weight=4.5,
        disk_gb=4.9,
        dense_gb=4.9,
        engine="ollama",
        engine_label="Ollama / llama.cpp",
        category="uncensored",
        tags=("Uncensored", "All-Rounder", "Zero-Refusal"),
        command="ollama run dolphin-llama3",
        notes="Popular uncensored all-rounder; smooth decode with zero SSD reads.",
        uncensored=True,
        supports_vulkan_igpu=True,
        min_ram_gb=8.0,
    ),
    ModelSpec(
        id="mistral-nemo-abliterated-12b",
        name="Mistral-NeMo 12B Abliterated (Q4_K_M)",
        architecture="dense",
        total_params_b=12.2,
        active_params_b=12.2,
        quant_label="Q4_K_M (~4.5-bit)",
        bits_per_weight=4.5,
        disk_gb=7.48,
        dense_gb=7.48,
        engine="ollama",
        engine_label="Ollama / llama.cpp",
        category="uncensored",
        tags=("Uncensored", "128K ctx", "Creative"),
        command="ollama run hf.co/QuantFactory/Mistral-NeMo-Instruct-2407-abliterated-GGUF:Q4_K_M",
        notes="Dense 12B model; close heavy browsers first to stay out of Windows pagefile.",
        uncensored=True,
        supports_vulkan_igpu=True,
        min_ram_gb=12.0,
    ),
    ModelSpec(
        id="qwen36-35b",
        name="Qwen3.6-35B-A3B (Colibri int4-gs64)",
        architecture="moe",
        total_params_b=35.0,
        active_params_b=3.0,
        quant_label="int4-gs64",
        bits_per_weight=4.5,
        disk_gb=23.1,
        dense_gb=3.5,
        engine="colibri",
        engine_label="Colibri (Pure-C MoE + Vulkan)",
        category="moe-stream",
        tags=("35B MoE", "3B Active", "NVMe Stream", "Vulkan iGPU"),
        command="python colibri/c/coli setup --model qwen36-35b",
        notes="Flagship hybrid demo: 3.5 GB dense trunk in RAM/iGPU + routed experts cached & streamed from NVMe.",
        supports_vulkan_igpu=True,
        supports_lookup_drafts=True,
        min_ram_gb=10.0,
    ),
    ModelSpec(
        id="qwen3-coder-30b",
        name="Qwen3-Coder-30B-A3B (Colibri)",
        architecture="moe",
        total_params_b=30.0,
        active_params_b=3.0,
        quant_label="int4-gs64",
        bits_per_weight=4.5,
        disk_gb=19.0,
        dense_gb=3.2,
        engine="colibri",
        engine_label="Colibri / BigMoeOnEdge",
        category="moe-stream",
        tags=("Coding", "30B MoE", "NVMe Stream", "Vulkan"),
        command="python colibri/c/coli setup --model qwen3-coder-30b",
        notes="High-accuracy local coding MoE; lookup drafts accelerate code edits.",
        supports_vulkan_igpu=True,
        supports_lookup_drafts=True,
        min_ram_gb=8.0,
    ),
    ModelSpec(
        id="olmoe-7b",
        name="OLMoE-7B (Open-Weights MoE)",
        architecture="moe",
        total_params_b=7.0,
        active_params_b=1.3,
        quant_label="int8 / Q4",
        bits_per_weight=8.0,
        disk_gb=7.0,
        dense_gb=1.6,
        engine="colibri",
        engine_label="Colibri / llama.cpp",
        category="fast",
        tags=("7B MoE", "1.3B Active", "Open-Weights"),
        command="python colibri/c/coli chat --model <olmoe-dir>",
        notes="Very fast MoE model — all experts fit inside 16 GB RAM for blazing speed.",
        supports_vulkan_igpu=True,
        min_ram_gb=8.0,
    ),
    ModelSpec(
        id="deepseek-v4-flash-reap",
        name="DeepSeek V4 Flash REAP 150B (MoE)",
        architecture="moe",
        total_params_b=150.0,
        active_params_b=14.0,
        quant_label="FP4 / int4",
        bits_per_weight=4.5,
        disk_gb=85.0,
        dense_gb=11.0,
        engine="colibri",
        engine_label="Colibri / llama.cpp O_DIRECT",
        category="moe-stream",
        tags=("150B MoE", "Frontier", "NVMe Stream"),
        command="python colibri/c/coli setup --model deepseek-v4-flash-reap",
        notes="Extreme NVMe streaming showcase: feasible on 16 GB RAM + fast NVMe, but slow decode.",
        min_ram_gb=15.0,
    ),
    ModelSpec(
        id="llama-70b-fp16-swap",
        name="Llama 70B FP16 via AirLLM / OS Swap",
        architecture="dense",
        total_params_b=70.0,
        active_params_b=70.0,
        quant_label="FP16 (16-bit)",
        bits_per_weight=16.0,
        disk_gb=140.0,
        dense_gb=140.0,
        engine="airllm",
        engine_label="AirLLM / OS Pagefile (Anti-Pattern)",
        category="anti-pattern",
        tags=("Swap-Trap", "Slow", "Demo-Only"),
        command="# Not recommended for interactive chat",
        notes="Demonstrates why full-dense SSD/swap streaming fails: reads ~140 GB per single token!",
        min_ram_gb=4.0,
    ),
)


def compute_placement(spec: ModelSpec, hw: dict[str, Any], measured_disk_gbs: float | None = None) -> dict[str, Any]:
    """Compute exact 4-tier memory placement and theoretical tok/s ceiling."""
    cpu = hw["cpu"]
    mem = hw["memory"]
    gpu = hw["gpu"]
    st = hw["storage"]

    total_ram = float(mem["total_gb"])
    # Reserve safe headroom for OS + desktop apps (~4.0 GB on 16 GB, scales slightly)
    os_reserve_gb = round(max(3.5, min(6.0, total_ram * 0.25)), 1)
    safe_ram_budget = round(max(1.5, total_ram - os_reserve_gb), 1)
    # Also show current live available RAM
    live_ram_budget = round(max(1.0, float(mem["available_gb"]) - 0.8), 1)

    ram_bw_peak = float(mem["peak_bandwidth_gbs"])
    ram_bw_eff = float(mem["effective_bandwidth_gbs"])
    disk_bw = float(measured_disk_gbs or st["expected_read_gbs"] or 2.5)
    free_disk = float(st["free_gb"])
    has_dgpu = bool(gpu["has_discrete_gpu"])
    dgpu_vram = max(0.0, float(gpu["best_vram_gb"]) - 0.6) if has_dgpu else 0.0
    vk_ready = bool(gpu["vulkan_available"])

    # Context KV cache overhead estimate (moderate 4096 ctx)
    kv_gb = round(max(0.25, min(1.8, spec.total_params_b * 0.025 if spec.architecture != "moe" else 0.45)), 2)

    vram_gb = 0.0
    igpu_vulkan_gb = 0.0
    ram_dense_gb = 0.0
    ram_cache_gb = 0.0
    nvme_stream_gb = 0.0
    swap_overflow_gb = 0.0

    warnings: list[str] = []
    tips: list[str] = []

    if spec.engine == "airllm":
        # Deliberate anti-pattern: layer-wise streaming of dense model from disk
        ram_dense_gb = min(safe_ram_budget, 3.0)
        nvme_stream_gb = round(max(0.0, spec.disk_gb - ram_dense_gb), 2)
        warnings.append(
            "ANTI-PATTERN: Dense model streams every weight from SSD per single token -> unusable chat speed & high SSD wear."
        )
    elif spec.architecture == "moe":
        # Tier 0: Discrete GPU VRAM holds dense trunk + hot experts
        if has_dgpu and dgpu_vram > 0:
            vram_gb = round(min(dgpu_vram, spec.disk_gb), 2)
            rem = max(0.0, spec.disk_gb - vram_gb)
            ram_dense_gb = round(min(max(0.0, spec.dense_gb - vram_gb), safe_ram_budget), 2)
            rem_ram = max(0.0, safe_ram_budget - ram_dense_gb - kv_gb)
            ram_cache_gb = round(min(max(0.0, rem - ram_dense_gb), rem_ram), 2)
            nvme_stream_gb = round(max(0.0, spec.disk_gb - vram_gb - ram_dense_gb - ram_cache_gb), 2)
        else:
            # APU / Integrated GPU + CPU hybrid (Colibri path!)
            ram_dense_gb = round(min(spec.dense_gb, safe_ram_budget), 2)
            if vk_ready and spec.supports_vulkan_igpu and total_ram >= 12:
                # Note: iGPU shares physical RAM; show slice assigned to Vulkan compute
                igpu_vulkan_gb = round(min(ram_dense_gb, float(gpu["igpu_shared_budget_gb"])), 2)
                ram_dense_gb = round(max(0.0, spec.dense_gb - igpu_vulkan_gb), 2)
            used_for_dense = ram_dense_gb + igpu_vulkan_gb + kv_gb
            rem_ram = max(0.0, safe_ram_budget - used_for_dense)
            expert_pool = max(0.0, spec.disk_gb - spec.dense_gb)
            ram_cache_gb = round(min(expert_pool, rem_ram), 2)
            nvme_stream_gb = round(max(0.0, expert_pool - ram_cache_gb), 2)
    else:
        # Dense or ternary model: MUST fit in VRAM + RAM, otherwise OS swap trap!
        if has_dgpu and dgpu_vram > 0:
            vram_gb = round(min(dgpu_vram, spec.disk_gb), 2)
            rem = round(max(0.0, spec.disk_gb - vram_gb), 2)
            ram_dense_gb = round(min(rem, safe_ram_budget), 2)
            swap_overflow_gb = round(max(0.0, rem - ram_dense_gb), 2)
        else:
            ram_dense_gb = round(min(spec.disk_gb, safe_ram_budget), 2)
            if vk_ready and spec.supports_vulkan_igpu and spec.disk_gb <= safe_ram_budget * 0.85:
                igpu_vulkan_gb = round(min(spec.disk_gb * 0.65, float(gpu["igpu_shared_budget_gb"])), 2)
                ram_dense_gb = round(max(0.0, spec.disk_gb - igpu_vulkan_gb), 2)
            swap_overflow_gb = round(max(0.0, spec.disk_gb - (ram_dense_gb + igpu_vulkan_gb)), 2)

    # Calculate theoretical physics-based decode speed (tok/s)
    # Active bytes read per generated token:
    active_gb = (spec.active_params_b * spec.bits_per_weight) / 8.0
    # Slight overhead factor for activations/KV/attention
    active_gb = max(0.25, active_gb * 1.12)

    if spec.engine == "airllm":
        # Reads almost entire model from SSD every token
        raw_tps = disk_bw / max(spec.disk_gb, 1.0)
        est_low, est_high = round(raw_tps * 0.25, 3), round(raw_tps * 0.75, 3)
        speed_basis = f"SSD-bound: reads ~{spec.disk_gb:.0f} GB/tok across {disk_bw:.1f} GB/s NVMe"
    elif swap_overflow_gb > 0.5:
        # OS swap thrashing kills decode speed
        ram_time = max(0.0, active_gb - swap_overflow_gb) / max(ram_bw_eff, 1.0)
        swap_time = swap_overflow_gb / max(disk_bw * 0.45, 0.2)
        tps = 1.0 / max(ram_time + swap_time, 1e-4)
        est_low, est_high = round(tps * 0.4, 2), round(tps * 0.9, 2)
        speed_basis = f"OS Swap Thrash: ~{swap_overflow_gb:.1f} GB spills to pagefile"
        warnings.append(
            f"Model overflows safe RAM budget ({safe_ram_budget} GB) by ~{swap_overflow_gb:.1f} GB -> OS pagefile thrashing!"
        )
    elif spec.architecture == "moe":
        # Estimate expert cache hit rate based on fraction of experts resident in RAM/VRAM
        expert_total = max(0.1, spec.disk_gb - spec.dense_gb)
        resident_experts = ram_cache_gb + max(0.0, vram_gb - spec.dense_gb)
        hit_rate = min(1.0, resident_experts / expert_total)
        # Warm LRU cache beats random hit rate substantially (zipfian routing locality)
        effective_hit = min(0.98, hit_rate ** 0.55) if resident_experts > 0.5 else 0.0
        active_experts_gb = max(0.2, active_gb - (spec.dense_gb * 0.28))
        bytes_from_ram = (spec.dense_gb * 0.28) + active_experts_gb * effective_hit
        bytes_from_ssd = active_experts_gb * (1.0 - effective_hit)
        # Effective per-token time
        compute_bw = (ram_bw_eff * 3.5) if (has_dgpu and vram_gb >= spec.disk_gb * 0.8) else ram_bw_eff
        t_tok = (bytes_from_ram / max(compute_bw, 1.0)) + (bytes_from_ssd / max(disk_bw * 0.6, 0.2))
        if vk_ready and spec.supports_vulkan_igpu and not has_dgpu:
            t_tok *= 0.85  # modest iGPU compute overlap credit for hybrid attention/dense
        # Lookup drafts give small free speedup on code/repeats
        base_tps = 1.0 / max(t_tok, 1e-4)
        est_low, est_high = round(base_tps * 0.45, 2), round(base_tps * 0.90, 2)
        speed_basis = (
            f"Est. ~{int(effective_hit*100)}% warm expert RAM hit rate; "
            f"~{bytes_from_ssd:.2f} GB/tok from {disk_bw:.1f} GB/s NVMe"
        )
    else:
        # 100% resident in RAM or VRAM
        if has_dgpu and vram_gb >= spec.disk_gb * 0.9:
            # Conservative discrete GPU BW heuristic (user can benchmark real tok/s!)
            gpu_bw = 260.0
            base_tps = gpu_bw / active_gb
            speed_basis = f"VRAM-resident on discrete GPU (~{active_gb:.2f} GB active/tok)"
        else:
            # Ternary models avoid FP multiplies and achieve higher effective BW utilization
            eff_factor = 1.15 if spec.architecture == "ternary" else 1.0
            # Include small fixed per-token CPU scheduling/embedding/sampling overhead (~12 ms)
            # so tiny models don't show unrealistic pure-bandwidth ceilings (>100 tok/s on laptops).
            t_tok = (active_gb / max(ram_bw_eff * eff_factor, 1.0)) + 0.012
            base_tps = 1.0 / max(t_tok, 1e-4)
            speed_basis = (
                f"RAM-resident ({spec.quant_label}): ~{active_gb:.2f} GB/tok "
                f"over {ram_bw_eff:.1f} GB/s effective RAM BW"
            )
        est_low, est_high = round(base_tps * 0.45, 1), round(base_tps * 0.85, 1)

    # Fit verdict
    disk_needed_gb = round(spec.disk_gb + 12.0, 1)
    if spec.engine == "airllm":
        fit = "SWAP-TRAP"
        fit_score = 10
    elif free_disk < spec.disk_gb + 2.0:
        fit = "NO-DISK"
        fit_score = 5
        warnings.append(f"Needs {spec.disk_gb:.1f} GB free disk, but {st['drive']} has {free_disk:.1f} GB free.")
    elif swap_overflow_gb > 0.5:
        fit = "SWAP-TRAP"
        fit_score = 20
    elif spec.architecture == "moe" and total_ram < spec.min_ram_gb:
        fit = "NO-RAM"
        fit_score = 25
        warnings.append(f"Minimum RAM is {spec.min_ram_gb:.0f} GB (this machine has {total_ram:.1f} GB).")
    elif spec.architecture == "moe" and nvme_stream_gb > 0:
        if spec.disk_gb > 50:
            fit = "SLOW-STREAM"
            fit_score = 52
            tips.append("Expect slow but functional decode; close browsers so RAM caches maximum experts.")
        else:
            fit = "HYBRID-GOOD"
            fit_score = 82
            tips.append("Warm the expert history (.coli_usage) over a few turns for faster decode.")
    elif (ram_dense_gb + igpu_vulkan_gb) > live_ram_budget and spec.architecture != "moe":
        fit = "TIGHT"
        fit_score = 72
        tips.append(f"Close background apps first ({mem['available_gb']:.1f} GB currently free).")
    else:
        fit = "OPTIMAL"
        fit_score = 96 if spec.architecture in ("ternary", "dense") else 92

    if spec.disk_gb > 0 and free_disk < disk_needed_gb and fit != "NO-DISK":
        warnings.append(f"Low post-download disk headroom ({free_disk - spec.disk_gb:.1f} GB left).")

    if cpu["is_hybrid"]:
        tips.append(
            f"Hybrid CPU detected ({cpu['p_cores']}P + {cpu['e_cores']}E): benchmark -t {cpu['p_cores']} vs -t {cpu['physical_cores']}."
        )
    if vk_ready and not has_dgpu and spec.supports_vulkan_igpu:
        tips.append("Use Vulkan backend (skip SYCL/OpenVINO on Intel UHD).")
    if spec.supports_lookup_drafts:
        tips.append("Keep COLI_LOOKUP=1 enabled for free draft speedups on code & repeated text.")

    recommended_backend = (
        "CUDA" if (has_dgpu and gpu["best_backend"] == "cuda")
        else "ROCm" if (has_dgpu and gpu["best_backend"] == "rocm")
        else "Vulkan + CPU" if (vk_ready and spec.supports_vulkan_igpu)
        else "CPU (AVX2)"
    )

    # Optimal context length suggestion based on RAM headroom
    if total_ram >= 32:
        rec_ctx = 8192
    elif total_ram >= 14 and fit in ("OPTIMAL", "HYBRID-GOOD"):
        rec_ctx = 4096
    else:
        rec_ctx = 2048

    return {
        **asdict(spec),
        "command": spec.command.format(threads=cpu["recommended_threads"]),
        "fit": fit,
        "fit_score": fit_score,
        "recommended_backend": recommended_backend,
        "recommended_threads": cpu["recommended_threads"],
        "recommended_ctx": rec_ctx,
        "est_tps_low": est_low,
        "est_tps_high": est_high,
        "speed_basis": speed_basis,
        "is_estimate": True,
        "placement": {
            "vram_gb": vram_gb,
            "igpu_vulkan_gb": igpu_vulkan_gb,
            "ram_dense_gb": ram_dense_gb,
            "ram_cache_gb": ram_cache_gb,
            "kv_cache_gb": kv_gb,
            "nvme_stream_gb": nvme_stream_gb,
            "swap_overflow_gb": swap_overflow_gb,
            "os_reserve_gb": os_reserve_gb,
            "total_model_gb": spec.disk_gb,
        },
        "warnings": warnings,
        "tips": tips,
    }


def build_plan(hw: dict[str, Any], measured_disk_gbs: float | None = None) -> dict[str, Any]:
    results = [compute_placement(m, hw, measured_disk_gbs) for m in MODEL_CATALOG]
    results.sort(key=lambda r: (r["fit_score"], r["est_tps_high"]), reverse=True)

    # Pick top recommendation per use-case
    def _best(predicate):
        matches = [r for r in results if predicate(r) and r["fit"] not in ("NO-DISK", "NO-RAM", "SWAP-TRAP")]
        return matches[0]["id"] if matches else None

    recommendations = {
        "fastest": _best(lambda r: r["category"] == "fast"),
        "smartest_no_swap": _best(lambda r: r["architecture"] == "ternary" and r["total_params_b"] >= 20),
        "best_moe_hybrid": _best(lambda r: r["architecture"] == "moe" and r["total_params_b"] >= 25),
        "best_uncensored": _best(lambda r: r["uncensored"]),
    }

    return {
        "hardware_tier": hw["hw_tier"],
        "ram_peak_gbs": hw["memory"]["peak_bandwidth_gbs"],
        "ram_effective_gbs": hw["memory"]["effective_bandwidth_gbs"],
        "disk_read_gbs": measured_disk_gbs or hw["storage"]["expected_read_gbs"],
        "disk_measured": measured_disk_gbs is not None,
        "recommendations": recommendations,
        "models": results,
    }


def compute_custom_plan(
    hw: dict[str, Any],
    total_params_b: float,
    active_params_b: float,
    bits_per_weight: float,
    is_moe: bool,
    use_naive_swap: bool = False,
    measured_disk_gbs: float | None = None,
) -> dict[str, Any]:
    total_params_b = max(0.5, min(float(total_params_b), 1000.0))
    bits_per_weight = max(1.0, min(float(bits_per_weight), 16.0))
    active_params_b = total_params_b if not is_moe else max(0.5, min(float(active_params_b), total_params_b))

    # Realistic disk footprint (weights + ~8% metadata/scales/embeddings overhead)
    disk_gb = round((total_params_b * bits_per_weight / 8.0) * 1.08, 2)
    if is_moe:
        dense_gb = round(max(1.2, min(disk_gb * 0.25, (active_params_b * bits_per_weight / 8.0) * 2.2)), 2)
        arch = "moe"
        engine = "airllm" if use_naive_swap else "colibri"
        engine_label = "OS Swap / AirLLM" if use_naive_swap else "Colibri / BigMoeOnEdge / llama.cpp O_DIRECT"
    elif bits_per_weight <= 2.1:
        dense_gb = disk_gb
        arch = "ternary"
        engine = "airllm" if use_naive_swap else "openset-llm"
        engine_label = "OS Swap / AirLLM" if use_naive_swap else "openset-llm / bitnet.cpp"
    else:
        dense_gb = disk_gb
        arch = "dense"
        engine = "airllm" if use_naive_swap else "ollama"
        engine_label = "OS Swap / AirLLM" if use_naive_swap else "Ollama / llama.cpp"

    spec = ModelSpec(
        id="custom",
        name=f"Custom {total_params_b:g}B {'MoE' if is_moe else 'Dense'} ({bits_per_weight:g}-bit)",
        architecture=arch,
        total_params_b=total_params_b,
        active_params_b=active_params_b,
        quant_label=f"{bits_per_weight:g}-bit custom",
        bits_per_weight=bits_per_weight,
        disk_gb=disk_gb,
        dense_gb=dense_gb,
        engine=engine,
        engine_label=engine_label,
        category="moe-stream" if is_moe else "fast",
        tags=("Custom",),
        command="# Custom configuration calculated for your live hardware",
        notes="Live physics-based tier placement using your CPU, RAM bandwidth, GPU, and NVMe stats.",
        supports_vulkan_igpu=True,
        min_ram_gb=max(4.0, dense_gb + 2.0),
    )
    return compute_placement(spec, hw, measured_disk_gbs)
