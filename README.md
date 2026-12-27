# HybridTier LLM Studio

A self-contained, open-source **4-Tier Adaptive Local LLM Studio** for Windows (with cross-platform Python fallback) that unifies **CPU + System RAM + GPU (CUDA/ROCm/Vulkan) + NVMe SSD Streaming** — without slow OS pagefile thrashing.

> **Why HybridTier?** Naive OS swap/pagefile offloading for large dense models causes severe page-fault thrashing and SSD wear. HybridTier models actual hardware bandwidth, keeps dense/ternary weights resident in RAM/VRAM, uses **Vulkan** on integrated GPUs, and reserves **NVMe SSD strictly for sparse MoE expert streaming**.

---

## Key Features

- **💬 Live Streaming Chat Panel** — Real-time SSE token streaming with collapsible **Thinking** support (prevents blank responses on reasoning models), P-core thread tuning, multi-turn history, Stop button, and live `TTFT` / `tok/s` telemetry.
- **🧩 All Engines Hub (Zero External Install)** — Auto-fetches portable Windows builds directly inside `engines/`:
  - **Portable `llama.cpp` (Vulkan + CPU AVX2)** — Runs any `.gguf` model directly on `:8080`.
  - **Portable `Colibri` (MoE NVMe Streaming)** — Runs frontier sparse MoE models without compiling.
  - Also auto-discovers existing **Ollama** (with missing-blob detection, RAM unload & cleanup), **Hugging Face Hub cache**, **LM Studio**, **Jan**, `BigMoeOnEdge`, and `openset-llm`.
- **🌐 Live Open-Source Model Store** — Search **any** GGUF model on Hugging Face Hub (`Qwen`, `Llama`, `Mistral`, `DeepSeek-R1`, `Gemma`, `Phi`, `Bonsai`, abliterated/uncensored variants), inspect every quantization (including nested subdirectories via `?blobs=true`) with automatic **`OPTIMAL` / `TIGHT` / `TOO-BIG`** RAM-fit badges, and download with resumable progress bars.
- **⚡ Safe Turbo & OC Feasibility Guard** — Reversible OS-level performance optimization:
  - Switches Windows power plan to **High / Ultimate Performance** and sets AC CPU throttle floor/ceiling to `100%` (with exact 1-click **Restore Default**).
  - Elevates active LLM processes to **`HIGH` priority** and optionally pins Intel hybrid **P-cores**.
  - Transparent hardware disclosure: explains why locked mobile CPU multipliers and soldered LPDDR5 timings cannot be safely clock/voltage-overclocked from user-space Windows apps.
- **📊 4-Tier Placement Matrix & Custom Model Calculator** — Live hardware probing (P/E hybrid core topology, AVX2/AVX-512, LPDDR/DDR `GB/s` bandwidth calculation, Vulkan/CUDA/ROCm detection, Windows `FILE_FLAG_NO_BUFFERING` direct NVMe read benchmark) + physics-based decode ceiling estimator & swap-trap detector.
- **🔌 OpenAI-Compatible Hybrid Auto-Router** — Point Aider, Continue, Cline, or any OpenAI client to `http://127.0.0.1:5055/v1` with models `auto`, `fast`, or `smart`.
- **🖥️ Standalone Native Desktop Window** — Built-in `PyQt6-WebEngine` desktop shell (`desktop_app.py`) — no browser tab required.

---

## Architecture

```mermaid
flowchart LR
  Req["OpenAI /v1 & Live Chat"] --> Router["HybridTier Auto-Router"]
  Router --> T0["Tier 0: Discrete GPU VRAM (CUDA / ROCm)"]
  Router --> T1["Tier 1: System RAM (Dense Q4 / Ternary / MoE Trunk + Hot Cache)"]
  Router --> T2["Tier 2: iGPU via Vulkan (Prefill & Hot Expert Slice)"]
  T1 --> T3["Tier 3: NVMe SSD (App-Level Read-Only MoE Streaming — No OS Swap)"]
```

See [ARCHITECTURE_REPORT.md](ARCHITECTURE_REPORT.md) for full bandwidth equations and design details.

---

## Quick Start (Windows)

```bat
git clone https://github.com/Praginii/hybridtier-llm-studio.git
cd hybridtier-llm-studio
Setup_HybridTier.bat
```

`Setup_HybridTier.bat` verifies Python 3.10+, installs dependencies, creates local folders (`engines/`, `models/`, `data/`), creates a Desktop shortcut, and launches the standalone desktop app.

### Launch Options
- **Native Desktop App:** `Start_HybridTier_Desktop.bat` (`python desktop_app.py`)
- **Web Dashboard Only:** `Start_HybridTier.bat` (`python app.py` → `http://127.0.0.1:5055`)
- **Build Standalone `.exe`:** `Build_EXE.bat` (PyInstaller `--onedir` → `dist\HybridTier_LLM\HybridTier_LLM.exe`)

---

## Upstream Credits & Ecosystem

HybridTier LLM Studio integrates cleanly with open-source projects from the local AI community:
- [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) — Portable CPU/Vulkan GGUF inference server
- [`JustVugg/colibri`](https://github.com/JustVugg/colibri) — Pure-C NVMe-streaming MoE engine
- [`Hugging Face Hub`](https://huggingface.co/) — Open-source GGUF model discovery and downloads

## Security & Safety Notes
- Zip extraction validates member paths against Zip-Slip traversal.
- Portable binaries (`engines/`) and model weights (`models/`) are **not** committed to Git; they are fetched directly from official upstream releases on demand.
- Turbo Mode uses documented Windows `powercfg` and process priority APIs only — no unsigned kernel drivers, MSR hacks, or BIOS writes.

## License
[MIT License](LICENSE)
