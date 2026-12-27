# HybridTier LLM — 4-Tier Adaptive Local LLM Architecture Report

## 1. Executive Summary
This upgraded report replaces naive OS-swap/pagefile offloading with a **4-Tier Adaptive Hybrid Placement Architecture** engineered for consumer laptops and workstations — seamlessly scaling across **CPU, System RAM, Integrated GPU (Vulkan), Discrete GPU (CUDA/ROCm), and NVMe SSD Streaming**.

Key correction from the initial draft:
> **OS swap/pagefile offloading for large dense models fails in practice** (severe page-fault thrashing, unreadable speed, and high SSD write wear). Instead, NVMe SSDs should only be used as an **explicit, application-level sparse MoE expert streaming tier** (read-only), while dense/ternary models must remain 100% resident in RAM/VRAM.

---

## 2. Verified Hardware Baseline (Reference System)
- **CPU:** 13th Gen Intel Core i5-13420H (8 physical cores / 12 logical threads — `4P + 4E` hybrid, `AVX2`, no `AVX-512`)
- **System RAM:** 16 GB **LPDDR5** (`8 × 16-bit = 128-bit bus`, configured `4800 MT/s`) → **`76.8 GB/s` theoretical peak bandwidth** (~86% of desktop dual-channel DDR5-5600's `89.6 GB/s`)
- **GPU:** Intel UHD Graphics (Integrated, **Vulkan 1.4**, shared system RAM)
- **Storage:** Micron `MTFDKCD512QFM-1BD1AABLA` 512 GB NVMe SSD (Healthy)

---

## 3. Core 4-Tier Hybrid Architecture

```mermaid
flowchart LR
  Req["OpenAI /v1 Request"] --> Router["HybridTier Auto-Router"]
  Router --> T0["Tier 0: Discrete GPU VRAM<br/>(CUDA / ROCm — if present)"]
  Router --> T1["Tier 1: System RAM (76.8 GB/s)<br/>Dense Q4 / Ternary 27B / MoE Trunk + Hot Cache"]
  Router --> T2["Tier 2: iGPU via Vulkan<br/>Dense Prefill + Hot Expert Slice"]
  T1 --> T3["Tier 3: NVMe SSD (Read-Only Stream)<br/>Cold MoE Experts (No OS Swap!)"]
```

### Placement Rules by Model Class
| Model Class | Recommended Tier & Engine | Why It Works |
|---|---|---|
| **Fast Dense (≤ 8B–12B Q4_K_M)** | Tier 1 RAM (+ Vulkan) via **Ollama / `llama.cpp` / `ik_llama.cpp`** | Zero SSD reads per token; smooth latency |
| **Ternary Ultra-Dense (27B ~6 GB)** | Tier 1 RAM via **`openset-llm`** (`PrismML Bonsai 27B`) / **`bitnet.cpp`** | Fits full 27B model in 16 GB RAM with zero swap bottleneck |
| **Sparse MoE (30B–150B)** | Tier 1 Dense Trunk + Hot Cache + Tier 2 Vulkan + Tier 3 NVMe via **Colibri**, **`BigMoeOnEdge`**, or **`llama.cpp` `O_DIRECT`** | Only ~3B–14B active parameters read per token instead of full model |
| **Dense Overflow (> RAM, e.g. 70B FP16)** | **Anti-pattern (AirLLM / OS Pagefile)** | Reads ~140 GB per single token — hard bandwidth wall (`0.01–0.5 tok/s`) |

---

## 4. Bandwidth Physics (Why RAM Speed Sets Your Ceiling)
During CPU token decode, every active weight must be read from memory once per token:

$$\text{Max Theoretical tok/s} \approx \frac{\text{Effective Memory Bandwidth (GB/s)}}{\text{Active Weights Read per Token (GB)}}$$

- **NVMe SSD is ~20× slower than LPDDR5** (`~3–7 GB/s` vs `76.8 GB/s`), so reading full dense models from disk per token collapses throughput.
- **MoE + Ternary bypass this wall:** Sparse MoE cuts active weights ~10× (e.g., `35B total → 3B active`), while Ternary cuts weight size ~2.5–3× below 4-bit (`27B → ~5.95 GB`).

---

## 5. Practical Optimization Checklist
1. **Use `Vulkan` on Intel UHD** — avoid heavy SYCL/OpenVINO runtimes on low-EU integrated graphics.
2. **Tune hybrid CPU threads** — benchmark P-cores (`-t 4`) vs physical cores (`-t 8`) instead of blindly using all 12 logical threads.
3. **Preserve free RAM** — closing background browsers increases MoE expert cache hit rate and eliminates SSD reads.
4. **Enable Prompt-Lookup / Speculative Drafting** — e.g., `COLI_LOOKUP=1` (on by default in Colibri) for code edits and repeated structure.
5. **Use app-level streaming (`Colibri` / `llama.cpp --moe-cache-io-threads`)** — never rely on Windows pagefile expansion for model weights.

---

## 6. Included Application (`hybrid_llm_studio/`)
- **`hardware_probe.py`** — Live CPU/hybrid topology, LPDDR/DDR bandwidth math, GPU/Vulkan detection, disk health, and Windows `FILE_FLAG_NO_BUFFERING` NVMe read benchmark.
- **`planner.py`** — 4-tier placement engine, swap-trap detector, and custom model calculator.
- **`runtime_manager.py`** — Live integration with **Colibri** (`:8000`) & **Ollama** (`:11434`), real streaming `tok/s` & `TTFT` benchmarker, and OpenAI-compatible auto-router (`/v1/chat/completions`).
- **`app.py` + Web UI** — Interactive dashboard on `http://127.0.0.1:5055` with one-click Markdown report export (`/api/report.md`).
