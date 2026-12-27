"""Bounded GGUF v3 reader for the native Qwen2 runtime."""
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import ctypes
import codecs
from pathlib import Path
import time
from collections import OrderedDict
import numpy as np
import psutil
import regex
from threadpoolctl import threadpool_limits

MIB = 1024**2

# values/block, bytes/block
BLOCKS = {0:(1,4), 1:(1,2), 2:(32,18), 6:(32,22), 7:(32,24), 8:(32,34), 12:(256,144), 13:(256,176), 14:(256,210)}


def read_index(f):
    limit = os.fstat(f.fileno()).st_size

    def number(fmt):
        return struct.unpack("<"+fmt, f.read(struct.calcsize("<"+fmt)))[0]

    def checked(n, max_size):
        if n > max_size or f.tell() > 96 * 1024**2:
            raise ValueError("GGUF header too large")
        return n

    def value(kind, nested=False):
        if kind == 8:
            return f.read(checked(number("Q"), 4 * 1024**2)).decode("utf-8")
        if kind == 9 and not nested:
            t = number("I")
            count = checked(number("Q"), 1000000)
            return [value(t, True) for _ in range(count)]
        if kind in (0,1,2,3,4,5,6,7,10,11,12):
            return number("BbHhIif?xxQqd"[kind])
        raise ValueError("Unsupported GGUF field")

    if f.read(4) != b"GGUF" or number("I") != 3:
        raise ValueError("Expected GGUF v3")
    count = checked(number("Q"), 50000)
    fields = checked(number("Q"), 10000)
    meta, index = {}, {}
    for _ in range(fields):
        key = value(8)
        meta[key] = value(number("I"))
    for _ in range(count):
        key = value(8)
        shape = tuple(number("Q") for _ in range(checked(number("I"), 4)))[::-1]
        kind, offset = number("I"), number("Q")
        if kind not in BLOCKS or len(shape) not in (1, 2):
            raise ValueError(f"Unsupported GGUF tensor {key}, type {kind}")
        n, size = BLOCKS[kind]
        if not all(0 < x <= 300000 for x in shape) or shape[-1] % n:
            raise ValueError("Invalid tensor dimensions")
        stride = shape[-1] // n * size
        index[key] = shape, kind, offset, stride
    align = int(meta.get("general.alignment", 32))
    if not 0 < align <= 65536:
        raise ValueError("Invalid alignment")
    base = (f.tell()+align-1)//align*align
    for k, (shape, kind, offset, stride) in index.items():
        if base + offset + stride * (shape[0] if len(shape)==2 else 1) > limit:
            raise ValueError(f"Truncated tensor {k}")
        index[k] = shape, kind, base+offset, stride
    return meta, index


def decode(buf, kind):
    """Expand a bounded tile. GGML packs quantized bits in groups, not per row."""
    if kind in (0, 1):
        return np.frombuffer(buf, dtype="<f4" if kind == 0 else "<f2").astype("f", copy=False)
    b = np.frombuffer(buf, dtype="u1").reshape(-1, BLOCKS[kind][1])
    def fp(i):
        return b[:, i:i+2].view("<f2").astype("f")
    if kind == 8:
        return fp(0)*b[:, 2:].view("i1")
    if kind in (2, 6, 7):
        lo = b[:, -16:]
        q = np.concatenate([lo & 15, lo >> 4], axis=1)
        if kind != 2:
            high = np.unpackbits(b[:, -20:-16], axis=1, bitorder="little")
            q |= high << 4
        if kind == 7:
            return fp(0)*q + fp(2)
        return fp(0)*(q.astype("i1") - (8 if kind == 2 else 16))
    if kind == 14:
        lo = b[:, :128].reshape(-1,2,64)
        hi = b[:, 128:192].reshape(-1,2,1,32)
        q = np.concatenate([lo & 15, lo >> 4], axis=-1).reshape(-1,2,4,32)
        q |= ((hi >> np.array([0,2,4,6],"u1")[:,None]) & 3) << 4
        scales = b[:,192:208].view("i1") * fp(208)
        return (q.view("i1").reshape(-1,16,16)-32)*scales[:,:,None]
    if kind not in (12,13):
        raise ValueError("Unsupported tensor encoding")
    a, m, h = b[:,4:8], b[:,8:12], b[:,12:16]
    scale = np.concatenate([a&63, (h&15) | ((a>>6)<<4)], axis=1)*fp(0)
    bias = np.concatenate([m&63, (h>>4) | ((m>>6)<<4)], axis=1)*fp(2)
    low = b[:, -128:].reshape(-1,4,32)
    q = np.concatenate([low & 15, low >> 4], axis=2).reshape(-1,8,32)
    if kind == 13:
        q |= ((b[:,None,16:48] >> np.arange(8,dtype="u1")[:,None]) & 1) << 4
    return scale[:,:,None]*q - bias[:,:,None]


def cpu_kernel():
    """Optional AVX2 + FMA + F16C kernel. Never depend on it for portability."""
    try:
        if int(np.__version__.split(".")[0]) >= 2:
            from numpy._core._multiarray_umath import __cpu_features__ as caps
        else:
            from numpy.core._multiarray_umath import __cpu_features__ as caps
        if not all(caps.get(flag) for flag in ("AVX2","FMA3","F16C")):
            return None
        file = Path(__file__).with_name("ht_cpu.dll" if os.name == "nt" else "libht_cpu.so")
        fn = ctypes.CDLL(str(file)).ht_project
        fn.argtypes = [ctypes.c_char_p,ctypes.c_void_p,ctypes.c_void_p]+[ctypes.c_int]*4
        fn.restype = None
        return fn
    except (OSError, ImportError, AttributeError):
        return None


class TierCache:
    """Hot tiles use one shared budget, even when the GPU reports unified memory."""
    def __init__(self, f, index, ram_mib, gpu_mib, threads=1):
        self.f, self.index = f, index
        self.kernel, self.threads = cpu_kernel(),threads
        self.fast_calls = 0
        self.maximum = ram_mib*MIB
        self.gpu_max = min(self.maximum, gpu_mib*MIB)
        self.gpu = None
        self.warning = ""
        self.cache = OrderedDict()
        self.used = self.device = self.read = self.hits = self.evictions = 0
        self.cpu_calls = self.gpu_calls = self.last_check = 0
        self.limit = 0
        if self.gpu_max:
            try:
                from native_opencl import GPU
                self.gpu = GPU()
            except (RuntimeError, OSError, AttributeError) as exc:
                self.warning = str(exc)
        self.reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gguf-read")
        self.io_lock = Lock()
        self.read_seconds = 0.0
        self.prefetches = 0
        self.rebalance()

    def rebalance(self):
        now = time.monotonic()
        if now-self.last_check < .3:
            return
        self.last_check = now
        available = psutil.virtual_memory().available
        # Reserve space for Windows, activations and other programs. Include the
        # resident tile bytes in the estimate so a full cache doesn't oscillate.
        capacity = self.used + available
        reserve = min(1536*MIB,max(768*MIB,capacity//4))
        self.limit = min(self.maximum, max(0, capacity - reserve))
        while self.used > self.limit:
            self.evict(next(iter(self.cache)))
        if available < 400*MIB:
            raise MemoryError("Too little memory. Close other apps and try again.")

    def evict(self, key):
        arr, handle, size = self.cache.pop(key)
        if handle is not None:
            self.gpu.release(handle)
            self.device -= size
        self.used -= size
        self.evictions += 1

    def close(self):
        self.reader.shutdown(wait=True, cancel_futures=True)
        while self.cache:
            self.evict(next(iter(self.cache)))
        if self.gpu:
            self.gpu.close()
            self.gpu = None

    def read_block(self, name, start, rows):
        shape, kind, pos, stride = self.index[name]
        with self.io_lock:
            t = time.perf_counter()
            self.f.seek(pos+stride*start)
            block = self.f.read(stride*rows)
            self.read_seconds += time.perf_counter() - t
        if len(block) != stride*rows:
            raise ValueError("Model changed during inference")
        self.read += len(block)
        return block

    def read_rows(self, name, start, rows):
        shape, kind, *_ = self.index[name]
        return decode(self.read_block(name,start,rows), kind).reshape(rows, shape[-1])

    def linear(self, name, x):
        rows, width = self.index[name][0]
        if x.shape[1] != width:
            raise ValueError(f"Invalid input for {name}")
        tile = max(1, 4*MIB//(width*4))
        out = np.empty((len(x), rows), "f")
        pending = None
        kind = self.index[name][1]
        fast = self.kernel is not None and kind in (2,6,7,8,12,13,14)
        if fast:
            x = np.ascontiguousarray(x,dtype="f")
        for i in range(0, rows, tile):
            self.rebalance()
            key = name, i
            n = min(tile, rows-i)
            block = pending.result() if pending else None
            pending = None
            if key not in self.cache and block is None:
                block = self.read_block(name,i,n)
            # Read ahead one tile during the current CPU/GPU projection.
            if i+tile < rows and (name,i+tile) not in self.cache:
                pending = self.reader.submit(self.read_block,name,i+tile,min(tile,rows-i-tile))
                self.prefetches += 1
            if key in self.cache:
                self.hits += 1
                self.cache.move_to_end(key)
                arr, handle, size = self.cache[key]
            else:
                size = n*width*4
                to_gpu = (self.gpu and self.device+size <= self.gpu_max and
                          self.used+size <= self.limit and size >= 256*1024)
                if fast and not to_gpu:
                    arr, handle, size = block, None, len(block)
                else:
                    arr, handle = decode(block,kind).reshape(n,width), None
                # Bypass on a full cache to avoid LRU thrashing in cyclic layer scans.
                if self.used+size <= self.limit:
                    if to_gpu:
                        try:
                            handle = self.gpu.upload(arr)
                            self.device += size
                            arr = None
                        except (RuntimeError, OSError) as exc:
                            self.warning = str(exc)
                            self.gpu_max = 0
                    self.cache[key] = arr, handle, size
                    self.used += size
                elif self.used+len(block) <= self.limit:
                    self.cache[key] = block, None, len(block)
                    self.used += len(block)
            if isinstance(arr,bytes):
                if fast and len(x)==1:
                    self.kernel(arr,x.ctypes.data,out[0,i:i+n].ctypes.data,n,width,kind,self.threads)
                    self.cpu_calls += 1
                    self.fast_calls += 1
                    continue
                arr = decode(arr,kind).reshape(n,width)
            if handle is not None:
                try:
                    out[:,i:i+n] = self.gpu.dot(handle,x,n)
                    self.gpu_calls += 1
                    continue
                except (RuntimeError, OSError) as exc:
                    self.warning = str(exc)
                    self.gpu_max = 0
                    self.evict(key)
                    arr = self.read_rows(name,i,n)
            out[:,i:i+n] = x @ arr.T
            self.cpu_calls += 1
        return out

    def stats(self):
        return dict(cache_mib=round(self.used/MIB,1), budget_mib=self.limit//MIB,
                    gpu_mib=round(self.device/MIB,1), file_read_mib=round(self.read/MIB,1),
                    hits=self.hits, evictions=self.evictions, cpu_calls=self.cpu_calls,
                    gpu_calls=self.gpu_calls, gpu=self.gpu.name if self.gpu else None,
                    warning=self.warning, prefetches=self.prefetches,
                    accelerated=self.kernel is not None, fast_calls=self.fast_calls,
                    read_mib_s=round(self.read/MIB/max(.001,self.read_seconds),1))


class BPE:
    pattern = regex.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")

    def __init__(self, meta):
        self.tokens = meta["tokenizer.ggml.tokens"]
        self.ids = {s:i for i,s in enumerate(self.tokens)}
        self.rank = {tuple(pair.split(" ")):i for i,pair in enumerate(meta["tokenizer.ggml.merges"])}
        raw = list(range(33,127))+list(range(161,173))+list(range(174,256))
        self.mapping = {i:chr(i) for i in raw}
        for j,i in enumerate(i for i in range(256) if i not in raw):
            self.mapping[i] = chr(256+j)
        self.inverse = {v:k for k,v in self.mapping.items()}

    def encode(self, text):
        result = []
        for word in self.pattern.findall(text):
            parts = [self.mapping[n] for n in word.encode()]
            if len(parts)>4096:
                raise ValueError("Input word too long")
            while len(parts)>1:
                pair = min(zip(parts,parts[1:]), key=lambda p:self.rank.get(p,1<<30))
                if pair not in self.rank:
                    break
                merged, j = [], 0
                while j < len(parts):
                    if tuple(parts[j:j+2]) == pair:
                        merged.append("".join(pair))
                        j += 2
                    else:
                        merged.append(parts[j])
                        j += 1
                parts = merged
            result.extend(self.ids[p] for p in parts)
        return result

    def chat(self, messages):
        ids = []
        for m in messages:
            role, content = m.get("role"), m.get("content")
            if role not in ("user","system","assistant") or not isinstance(content,str):
                raise ValueError("Native Qwen accepts text chat only")
            ids += [self.ids["<|im_start|>"]] + self.encode(role+"\n"+content)
            ids += [self.ids["<|im_end|>"]] + self.encode("\n")
        return ids+[self.ids["<|im_start|>"]]+self.encode("assistant\n")

    def piece(self, token):
        return bytes(self.inverse[c] for c in self.tokens[token])


def norm(x, weight, eps):
    return x * (1/np.sqrt(np.mean(x*x, axis=-1, keepdims=True)+eps)) * weight


def rotate(x, cos, sin):
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate([a*cos-b*sin, b*cos+a*sin], axis=-1)


def choose_threads():
    """Compare a representative prompt and decode workload on allowed CPU cores."""
    available = psutil.cpu_count(logical=False) or os.cpu_count() or 1
    try:
        available = min(available,len(psutil.Process().cpu_affinity()))
    except (AttributeError,psutil.Error):
        pass
    weights = np.ones((2048,896),"f")
    data = np.ones((16,896),"f")
    def measure(n):
        with threadpool_limits(limits=n,user_api="blas"):
            data @ weights.T
            times = []
            for _ in range(3):
                start = time.perf_counter()
                for _ in range(4):
                    data[:1] @ weights.T
                data @ weights.T
                times.append(time.perf_counter()-start)
            return sorted(times)[1]
    return min(sorted({1,min(2,available),min(4,available),available}),key=measure)


class Qwen:
    def __init__(self, path, ram_mib=1536, gpu_mib=128, threads=4):
        self.f = open(path, "rb")
        self.threads = threads or choose_threads()
        self.cache = None
        try:
            m, index = read_index(self.f)
            if m["general.architecture"] != "qwen2" or m["tokenizer.ggml.model"] != "gpt2":
                raise ValueError("Native engine supports dense Qwen2 / Qwen2.5 GGUF only")
            self.h, self.kv = m["qwen2.attention.head_count"], m["qwen2.attention.head_count_kv"]
            self.layers = m["qwen2.block_count"]
            self.width = m["qwen2.embedding_length"]
            self.eps = m["qwen2.attention.layer_norm_rms_epsilon"]
            if not (0 < self.layers <= 96 and 0 < self.kv <= self.h <= 128 and
                    self.h % self.kv == 0 and 0 < self.width <= 8192 and self.width % (2*self.h) == 0):
                raise ValueError("Unsupported Qwen dimensions")
            self.d = self.width//self.h
            self.previous = []
            self.past = None
            self.max_ctx = min(8192,m["qwen2.context_length"],256*MIB//(8*self.layers*self.kv*self.d))
            self.freq = m["qwen2.rope.freq_base"] ** (-np.arange(0,self.d,2,dtype="f")/self.d)
            self.tokens = BPE(m)
            self.stop = {m["tokenizer.ggml.eos_token_id"],self.tokens.ids["<|im_end|>"],
                         self.tokens.ids.get("<|endoftext|>")}
            self.head = "output.weight" if "output.weight" in index else "token_embd.weight"
            self.cache = TierCache(self.f,index,ram_mib,gpu_mib,self.threads)
            self.small = {k:self.cache.read_rows(k,0,1)[0] for k,v in index.items() if len(v[0])==1}
        except Exception:
            self.close()
            raise

    def close(self):
        if self.cache:
            self.cache.close()
        self.f.close()

    def forward(self, ids, start, past, logits=True):
        n = len(ids)
        end = start+n
        pos = np.arange(start,end,dtype="f")[:,None,None]*self.freq
        cos, sin = np.cos(pos),np.sin(pos)
        mask = np.arange(end)[None,:] > np.arange(start,end)[:,None]
        x = np.vstack([self.cache.read_rows("token_embd.weight",i,1) for i in ids])
        for layer in range(self.layers):
            p = f"blk.{layer}."
            def project(key, data):
                return self.cache.linear(p+key+".weight", data)
            def attention(key, heads):
                a = project("attn_"+key, y)+self.small[p+"attn_"+key+".bias"]
                return a.reshape(n,heads,self.d)
            y = norm(x,self.small[p+"attn_norm.weight"],self.eps)
            q = rotate(attention("q", self.h),cos,sin).transpose(1,0,2)
            k,v = past[layer]
            k[start:end] = rotate(attention("k", self.kv),cos,sin)
            v[start:end] = attention("v", self.kv)
            # Grouped-query attention avoids materializing repeated KV heads.
            q = q.reshape(self.kv,-1,n,self.d)
            scores = (q @ k[:end].transpose(1,2,0)[:,None]) / np.float32(self.d**.5)
            scores[...,mask] = -np.inf
            scores -= scores.max(axis=-1,keepdims=True)
            np.exp(scores,out=scores)
            scores /= scores.sum(axis=-1,keepdims=True)
            z = scores @ v[:end].transpose(1,0,2)[:,None]
            x += project("attn_output", z.reshape(self.h,n,self.d).transpose(1,0,2).reshape(n,-1))
            y = norm(x,self.small[p+"ffn_norm.weight"],self.eps)
            gate = project("ffn_gate",y)
            y = gate/(1+np.exp(np.clip(-gate,-80,80))) * project("ffn_up",y)
            x += project("ffn_down",y)
        if logits:
            x = norm(x[-1:],self.small["output_norm.weight"],self.eps)
            return self.cache.linear(self.head,x)[0]

    def generate(self,messages,max_tokens,temperature=0):
        if sum(len(str(m.get("content",""))) for m in messages) > self.max_ctx*12:
            raise ValueError("Prompt is too long")
        ids = self.tokens.chat(messages)
        room = min(max_tokens, self.max_ctx-len(ids))
        if room <= 0:
            raise ValueError(f"Prompt exceeds the {self.max_ctx} token window. Start a new conversation.")
        # Reuse the longest matching token prefix, including across chat turns.
        # Recompute at least the last token so the output logits are current.
        prefix = 0
        if self.past is not None:
            for a,b in zip(ids[:-1], self.previous):
                if a != b:
                    break
                prefix += 1
        if self.past is None:
            self.past = np.empty((self.layers,2,self.max_ctx,self.kv,self.d),"f")
        past = self.past
        self.previous = ids[:prefix]
        self.reused = prefix
        self.prompt_count = len(ids)
        self.count = 0
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        with threadpool_limits(limits=self.threads, user_api="blas"):
            for i in range(prefix,len(ids),64):
                logits = self.forward(ids[i:i+64],i,past,i+64>=len(ids))
                self.previous.extend(ids[i:i+64])
            for i in range(room):
                if not np.isfinite(logits).all():
                    raise ValueError("Invalid logits. Check the GGUF file.")
                if temperature:
                    probs = np.exp((logits-logits.max())/temperature)
                    token = int(np.random.choice(len(logits),p=probs/probs.sum()))
                else:
                    token = int(np.argmax(logits))
                if token in self.stop:
                    break
                self.count += 1
                yield decoder.decode(self.tokens.piece(token))
                if i+1 < room:
                    logits = self.forward([token],len(ids)+i,past)
                    self.previous.append(token)
            tail = decoder.decode(b"",final=True)
            if tail:
                yield tail
