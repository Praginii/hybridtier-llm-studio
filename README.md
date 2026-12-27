# HybridTier Studio 2.0 · Windows preview

Run a local text model on a PC with or without a dedicated GPU. HybridTier Native reads supported GGUF weights directly. It does not need an Ollama service, llama.cpp server, or paid API. It uses existing model weights and does not train a new foundation model.

## पहली बार कैसे चलाएँ

1. GitHub Actions में सफल **Studio tests** रन खोलें और **HybridTier-Studio-2-Windows-x64** डाउनलोड करें। ZIP खोलकर Setup चलाएँ। यह प्रीव्यू अभी कोड-साइन नहीं है।
2. **Chat → Start on this PC** दबाएँ। अगर Qwen2.5 पहले से मौजूद है तो ऐप उसे पढ़ सकता है। नहीं मिलने पर **Download & start** लगभग 400 MB के मॉडल के लिए आपकी सहमति माँगेगा।
3. अपना सवाल लिखकर **Send** दबाएँ। **Stop** से जवाब रोकें। **New chat** से नई बातचीत शुरू करें।
4. कम RAM में छोटा मॉडल चुनें। **Native engine → CPU only** बिना GPU चलता है। Intel UHD को आज़माने के लिए **OpenCL** चुनें और एक ही सवाल से गति मिलाएँ। बड़ी फ़ाइल के लिए **Engines & downloads → Low RAM** आज़माया जा सकता है। डिस्क से हर टोकन पर वज़न पढ़ना धीमा पड़ सकता है।

## Quick start

Use the Windows installer artifact from a successful branch build, or run `Setup_HybridTier.bat` with Python 3.10+ installed. For source use a dedicated Python environment and install `requirements.txt`. Start `python desktop_app.py` or `python app.py`. With the web server the default address is http://127.0.0.1:5055. Desktop uses an available port if 5055 is already occupied.

The first model download requires internet. Local inference works offline. The app can also discover Qwen2 GGUF blobs from the local Ollama library. Model files and chat data are not distributed in the installer. Model licenses apply separately.

## Choosing a generator

| Chat option | Behavior |
| --- | --- |
| HybridTier Native | In-process Qwen2 engine. Loads the smallest detected compatible candidate on first use. |
| Auto | Selects one local engine per request. Prefers resident models, then recorded speed and Native on ties. |
| Fast | Prefers observed throughput. Cold Ollama models must fit the free RAM estimate. |
| Smart | Prefers a running Colibri model when available. |
| Specific model | Restricts delivery to that model and backend. |

The shared router considers HybridTier Native, llama.cpp, Ollama and Colibri. It never combines partial replies or replays a failed prompt on a different backend. Explicit cloud models in Ollama can send data off the PC. Automatic choices exclude cloud tags and remote entries. Recorded rates are a heuristic and may be based on different prompts. No benchmark runs in the background.

## Native engine

- Dense Qwen2 and Qwen2.5 Instruct, single GGUF v3 file, GPT-2 style byte BPE with Qwen chat markers. Supported tensor types are F32, F16, Q4_0, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K and Q6_K. Unsupported architectures, multimodal input and MoE need another engine.
- The decoder implements RMS normalization, RoPE, grouped-query causal attention, SwiGLU, prefix reuse and incremental UTF-8 output. It processes one conversation at a time. Context including output is capped at the smaller of the model limit, 8192 tokens and a 256 MiB KV allowance.
- Tile caching uses a single adaptive memory budget. Windows, tokenization, activations, the driver and KV memory have separate overhead. OpenCL shares the tile allowance. CPU workers and a file read-ahead thread continue without a GPU. If RAM falls, the cache evicts older tiles. A severely constrained system can still run out of memory.
- Accelerated Windows builds include an optional C++ AVX2/F16C/FMA single-token matrix kernel. Unsupported CPUs use NumPy. OpenCL is opt-in and may be slower for small models. Native counters report completed projections and bytes requested from files, including OS cache hits. NVIDIA GPU utilization is separate. Hardware placement diagrams are estimates.
- Use **Native engine → Unload** to release weights and the prefix cache. Large dense models can be much slower than compact ones on limited RAM. Use a modern portable llama.cpp for other GGUF architectures. Low RAM requests CPU file mapping, smaller batches and a quantized key cache. MoE mode keeps experts on the host. Colibri needs its Python CLI and a configured model.

## API and local data

Set `HYBRIDTIER_API_KEY` before launch to require a Bearer token on `/v1`. Keep the dashboard bound to loopback. The dashboard APIs are intended for the trusted local user. Chat history is plaintext SQLite in `data/chats.sqlite3`. Disable **Save chats on this PC** before a private session. Only completed turns are saved. Rename, search, export and delete are in the chat sidebar.

```python
import requests
result = requests.post("http://127.0.0.1:5055/v1/chat/completions", json={
    "model": "hybridtier", "messages": [{"role": "user", "content": "What is 2+2?"}],
    "temperature": 0, "max_tokens": 32
}, timeout=300)
result.raise_for_status()
print(result.json()["choices"][0]["message"]["content"])
```

Portable engine ZIPs require published SHA-256 digests. Model downloads verify SHA-256 when the store supplies one, otherwise they check size and GGUF magic. Cancel retains the partial file for a later retry. The live queue is in memory. The built-in server retries once after an unexpected exit following a successful health check. See `data/engine.log`. Check updates opens the GitHub release for manual review. Turbo creates a temporary plan. Use Restore before uninstalling. Existing power plans are not rewritten by v2.

## Development

```text
python -m unittest discover -s tests -v
node --test tests/chat.test.js
```

Set `HYBRIDTIER_TEST_GGUF` to a local Qwen2 Instruct file to run the optional model test. On x64 Windows with Visual C++ build tools, run `build_cpu.bat` before testing the optional kernel. On Linux use `g++ -O3 -mavx2 -mfma -mf16c -fopenmp -shared -fPIC native_cpu.cpp -o libht_cpu.so`. Use `Build_EXE.bat` and Inno Setup 6 with `installer.iss` for a Windows bundle.

Design references include [llama.cpp](https://github.com/ggml-org/llama.cpp), [Ollama](https://github.com/ollama/ollama), [Colibri](https://github.com/JustVugg/colibri), [llama-swap](https://github.com/mostlygeek/llama-swap), and [Hugging Face](https://huggingface.co). Optional runtimes retain their respective licenses.

[MIT license](LICENSE)
