"""Real hardware probing for HybridTier LLM (Windows-first, cross-platform fallback).

Measures CPU topology (including Intel hybrid P/E-core heuristic), RAM capacity
and theoretical bandwidth (bus width x MT/s), GPUs (NVIDIA/AMD/Intel + Vulkan),
NVMe/SSD capacity & pagefile, and supports an optional unbuffered disk read test.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
from typing import Any

import psutil


def _run_cmd(cmd: list[str], timeout: int = 8) -> str:
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        return (res.stdout or "").strip()
    except Exception:
        return ""


def _ps_json(script: str, timeout: int = 10) -> Any:
    if os.name != "nt":
        return None
    raw = _run_cmd(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
        timeout=timeout,
    )
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def detect_cpu() -> dict[str, Any]:
    physical = psutil.cpu_count(logical=False) or 1
    logical = psutil.cpu_count(logical=True) or physical
    freq = psutil.cpu_freq()
    name = platform.processor() or "Unknown CPU"
    avx2 = False
    avx512 = False

    if os.name == "nt":
        info = _ps_json(
            "Get-CimInstance Win32_Processor | Select-Object -First 1 "
            "Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed | ConvertTo-Json"
        )
        if isinstance(info, dict):
            name = info.get("Name", name).strip()
            physical = int(info.get("NumberOfCores") or physical)
            logical = int(info.get("NumberOfLogicalProcessors") or logical)

        # Windows IsProcessorFeaturePresent feature flags
        try:
            kernel32 = ctypes.windll.kernel32
            # 40 = PF_AVX2_INSTRUCTIONS_AVAILABLE, 41 = PF_AVX512F_INSTRUCTIONS_AVAILABLE
            avx2 = bool(kernel32.IsProcessorFeaturePresent(40))
            avx512 = bool(kernel32.IsProcessorFeaturePresent(41))
        except Exception:
            pass
    else:
        cpuinfo_path = "/proc/cpuinfo"
        if os.path.exists(cpuinfo_path):
            try:
                with open(cpuinfo_path, "r", encoding="utf-8", errors="ignore") as f:
                    txt = f.read()
                for line in txt.splitlines():
                    if line.startswith("model name"):
                        name = line.split(":", 1)[1].strip()
                        break
                avx2 = " avx2 " in f" {txt} "
                avx512 = "avx512f" in txt
            except Exception:
                pass

    # Intel hybrid P-core / E-core detection heuristic:
    # Only P-cores have Hyper-Threading (2 logical threads per P-core),
    # while E-cores have 1 thread per core.
    # Therefore: P_cores = logical - physical, E_cores = physical - P_cores.
    is_hybrid = False
    p_cores = physical
    e_cores = 0
    if "Intel" in name and physical < logical < 2 * physical:
        candidate_p = logical - physical
        candidate_e = physical - candidate_p
        if candidate_p > 0 and candidate_e > 0:
            is_hybrid = True
            p_cores = candidate_p
            e_cores = candidate_e

    return {
        "name": name,
        "physical_cores": physical,
        "logical_threads": logical,
        "is_hybrid": is_hybrid,
        "p_cores": p_cores,
        "e_cores": e_cores,
        "recommended_threads": p_cores if is_hybrid and p_cores >= 4 else physical,
        "max_mhz": round(freq.max, 0) if freq and freq.max else None,
        "current_percent": psutil.cpu_percent(interval=0.1),
        "avx2": avx2,
        "avx512": avx512,
        "arch": platform.machine(),
    }


def detect_memory() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    total_gb = round(vm.total / (1024**3), 2)
    free_gb = round(vm.available / (1024**3), 2)
    used_gb = round((vm.total - vm.available) / (1024**3), 2)

    mem_type = "Unknown"
    configured_mts = None
    rated_mts = None
    total_bus_bits = None
    bandwidth_gbs = None
    bandwidth_estimated = True
    modules: list[dict[str, Any]] = []

    if os.name == "nt":
        raw = _ps_json(
            "Get-CimInstance Win32_PhysicalMemory | "
            "Select-Object DeviceLocator,Capacity,Speed,ConfiguredClockSpeed,SMBIOSMemoryType,DataWidth | "
            "ConvertTo-Json"
        )
        rows = raw if isinstance(raw, list) else ([raw] if isinstance(raw, dict) else [])
        smbios_map = {
            24: "DDR3",
            26: "DDR4",
            30: "LPDDR4",
            34: "DDR5",
            35: "LPDDR5",
        }
        if rows:
            bus_sum = 0
            for r in rows:
                cap_gb = round((r.get("Capacity") or 0) / (1024**3), 2)
                dw = int(r.get("DataWidth") or 0)
                bus_sum += dw
                s_type = smbios_map.get(int(r.get("SMBIOSMemoryType") or 0), "RAM")
                mem_type = s_type
                cfg = int(r.get("ConfiguredClockSpeed") or 0) or None
                spd = int(r.get("Speed") or 0) or None
                if cfg:
                    configured_mts = cfg
                if spd:
                    rated_mts = spd
                modules.append({
                    "slot": r.get("DeviceLocator", ""),
                    "size_gb": cap_gb,
                    "type": s_type,
                    "configured_mts": cfg,
                    "rated_mts": spd,
                    "data_width": dw,
                })
            # Cap sanity check: consumer laptops are 64-bit or 128-bit bus
            eff_mts = configured_mts or rated_mts
            if bus_sum > 0 and eff_mts:
                total_bus_bits = bus_sum
                bandwidth_gbs = round((bus_sum / 8.0) * (eff_mts / 1000.0), 1)
                bandwidth_estimated = False

    if bandwidth_gbs is None:
        # Conservative fallback estimate if SMBIOS is unavailable
        bandwidth_gbs = 45.0 if total_gb >= 16 else 25.0
        bandwidth_estimated = True

    # Practical usable RAM bandwidth for LLM CPU decode (typically ~65-80% of theoretical peak)
    effective_bw_gbs = round(bandwidth_gbs * 0.72, 1)

    return {
        "total_gb": total_gb,
        "available_gb": free_gb,
        "used_gb": used_gb,
        "percent_used": vm.percent,
        "type": mem_type,
        "configured_mts": configured_mts,
        "rated_mts": rated_mts,
        "bus_width_bits": total_bus_bits,
        "peak_bandwidth_gbs": bandwidth_gbs,
        "effective_bandwidth_gbs": effective_bw_gbs,
        "bandwidth_estimated": bandwidth_estimated,
        "modules": modules,
    }


def detect_gpus() -> dict[str, Any]:
    gpus: list[dict[str, Any]] = []
    has_discrete = False
    best_backend = "cpu"
    best_vram_gb = 0.0
    vulkan_info = ""

    # 1. NVIDIA via nvidia-smi (most reliable VRAM numbers)
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi:
        out = _run_cmd([
            nvsmi,
            "--query-gpu=name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ])
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                try:
                    total_gb = round(float(parts[1]) / 1024.0, 2)
                    free_gb = round(float(parts[2]) / 1024.0, 2)
                except ValueError:
                    total_gb, free_gb = 0.0, 0.0
                gpus.append({
                    "name": parts[0],
                    "vendor": "NVIDIA",
                    "discrete": True,
                    "vram_total_gb": total_gb,
                    "vram_free_gb": free_gb,
                    "backend": "cuda",
                    "shared_ram": False,
                })
                has_discrete = True
                if total_gb > best_vram_gb:
                    best_vram_gb = total_gb
                    best_backend = "cuda"

    # 2. Windows WMI video controllers (picks up Intel iGPU, AMD, etc.)
    if os.name == "nt":
        raw = _ps_json(
            "Get-CimInstance Win32_VideoController | "
            "Select-Object Name,AdapterRAM,DriverVersion | ConvertTo-Json"
        )
        rows = raw if isinstance(raw, list) else ([raw] if isinstance(raw, dict) else [])
        existing_names = {g["name"].lower() for g in gpus}
        for r in rows:
            name = (r.get("Name") or "").strip()
            if not name or name.lower() in existing_names:
                continue
            low = name.lower()
            is_nvidia = "nvidia" in low
            is_amd = "amd" in low or "radeon" in low
            is_intel = "intel" in low
            is_integrated = any(
                k in low for k in ("uhd", "iris", "hd graphics", "radeon(tm) graphics", "780m", "680m", "890m")
            )
            if is_intel and "arc" not in low:
                is_integrated = True
            discrete = (is_nvidia or is_amd or ("arc" in low)) and not is_integrated
            adapter_gb = round((r.get("AdapterRAM") or 0) / (1024**3), 2)
            # WMI caps AdapterRAM at ~4 GB for 64-bit cards; label carefully for iGPUs
            backend = "cuda" if is_nvidia else ("rocm" if (is_amd and discrete) else "vulkan")
            if discrete:
                has_discrete = True
                if adapter_gb > best_vram_gb:
                    best_vram_gb = adapter_gb
                    best_backend = backend
            gpus.append({
                "name": name,
                "vendor": "NVIDIA" if is_nvidia else ("AMD" if is_amd else ("Intel" if is_intel else "Other")),
                "discrete": discrete,
                "vram_total_gb": 0.0 if is_integrated else adapter_gb,
                "vram_free_gb": 0.0 if is_integrated else adapter_gb,
                "shared_ram": is_integrated,
                "backend": backend,
                "driver": r.get("DriverVersion", ""),
            })

    # 3. Check Vulkan presence
    vulkan_available = False
    vkinfo = shutil.which("vulkaninfo")
    if vkinfo:
        out = _run_cmd([vkinfo, "--summary"], timeout=6)
        if out and "apiVersion" in out:
            vulkan_available = True
            for line in out.splitlines():
                if "deviceName" in line or "apiVersion" in line:
                    vulkan_info += line.strip() + " | "
    elif os.name == "nt":
        # Windows ships vulkan-1.dll when GPU drivers support Vulkan
        vk_dll = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "System32", "vulkan-1.dll")
        vulkan_available = os.path.exists(vk_dll)
        if vulkan_available:
            vulkan_info = "vulkan-1.dll present (driver ready)"

    if not has_discrete and vulkan_available and gpus:
        best_backend = "vulkan"

    # Estimate safe shared-memory budget for an integrated GPU (~45% of RAM up to 8 GB on 16 GB)
    vm_total_gb = psutil.virtual_memory().total / (1024**3)
    igpu_budget_gb = round(min(vm_total_gb * 0.45, vm_total_gb - 6.0), 1) if (not has_discrete and vulkan_available and vm_total_gb >= 12) else 0.0

    return {
        "devices": gpus,
        "has_discrete_gpu": has_discrete,
        "vulkan_available": vulkan_available,
        "vulkan_summary": vulkan_info.strip(" |"),
        "best_backend": best_backend,
        "best_vram_gb": best_vram_gb,
        "igpu_shared_budget_gb": max(igpu_budget_gb, 0.0),
    }


def detect_storage(target_path: str | None = None) -> dict[str, Any]:
    path = target_path or os.path.expanduser("~")
    usage = shutil.disk_usage(path)
    total_gb = round(usage.total / (1024**3), 2)
    free_gb = round(usage.free / (1024**3), 2)
    used_gb = round(usage.used / (1024**3), 2)

    disks: list[dict[str, Any]] = []
    pagefile_gb = 0.0
    pagefile_used_gb = 0.0
    drive_type = "SSD"
    bus_type = "Unknown"

    if os.name == "nt":
        raw_disks = _ps_json(
            "Get-PhysicalDisk | Select-Object FriendlyName,MediaType,BusType,HealthStatus,Size | ConvertTo-Json"
        )
        rows = raw_disks if isinstance(raw_disks, list) else ([raw_disks] if isinstance(raw_disks, dict) else [])
        for d in rows:
            disks.append({
                "name": d.get("FriendlyName", "Disk"),
                "media_type": d.get("MediaType", "Unknown"),
                "bus_type": d.get("BusType", "Unknown"),
                "health": d.get("HealthStatus", "Unknown"),
                "size_gb": round((d.get("Size") or 0) / (1024**3), 1),
            })
        if disks:
            primary = next((d for d in disks if d["bus_type"] == "NVMe"), disks[0])
            drive_type = primary["media_type"]
            bus_type = primary["bus_type"]

        raw_pf = _ps_json(
            "Get-CimInstance Win32_PageFileUsage | "
            "Select-Object Name,AllocatedBaseSize,CurrentUsage,PeakUsage | ConvertTo-Json"
        )
        pf_rows = raw_pf if isinstance(raw_pf, list) else ([raw_pf] if isinstance(raw_pf, dict) else [])
        if pf_rows:
            pagefile_gb = round(sum((p.get("AllocatedBaseSize") or 0) for p in pf_rows) / 1024.0, 2)
            pagefile_used_gb = round(sum((p.get("CurrentUsage") or 0) for p in pf_rows) / 1024.0, 2)
    else:
        sw = psutil.swap_memory()
        pagefile_gb = round(sw.total / (1024**3), 2)
        pagefile_used_gb = round(sw.used / (1024**3), 2)

    # Heuristic expected NVMe sequential read bandwidth (until live benchmark runs)
    if bus_type == "NVMe":
        expected_read_gbs = 3.2
    elif drive_type == "SSD":
        expected_read_gbs = 0.5
    else:
        expected_read_gbs = 0.14

    return {
        "drive": os.path.splitdrive(os.path.abspath(path))[0] or path,
        "total_gb": total_gb,
        "used_gb": used_gb,
        "free_gb": free_gb,
        "media_type": drive_type,
        "bus_type": bus_type,
        "expected_read_gbs": expected_read_gbs,
        "pagefile_allocated_gb": pagefile_gb,
        "pagefile_used_gb": pagefile_used_gb,
        "physical_disks": disks,
    }


def run_disk_read_benchmark(target_dir: str | None = None, size_mb: int = 128) -> dict[str, Any]:
    """Safely writes a temp file and measures sequential read & write throughput.

    Uses Windows FILE_FLAG_NO_BUFFERING on read when available so OS RAM cache
    does not artificially inflate NVMe throughput numbers.
    """
    work_dir = target_dir or tempfile.gettempdir()
    os.makedirs(work_dir, exist_ok=True)
    tmp_path = os.path.join(work_dir, f".hybridtier_bench_{int(time.time())}.tmp")
    block_size = 4 * 1024 * 1024  # 4 MiB (sector-aligned)
    total_bytes = max(32, min(size_mb, 512)) * 1024 * 1024
    # Pseudo-random-ish incompressible block pattern without slow urandom loop
    chunk = (os.urandom(65536) * (block_size // 65536))
    unbuffered = False

    try:
        t0 = time.perf_counter()
        with open(tmp_path, "wb", buffering=0) as f:
            written = 0
            while written < total_bytes:
                f.write(chunk)
                written += len(chunk)
            f.flush()
            os.fsync(f.fileno())
        write_s = max(time.perf_counter() - t0, 1e-6)
        write_gbs = (total_bytes / (1024**3)) / write_s

        read_bytes = 0
        if os.name == "nt":
            try:
                GENERIC_READ = 0x80000000
                OPEN_EXISTING = 3
                FILE_FLAG_NO_BUFFERING = 0x20000000
                FILE_FLAG_SEQUENTIAL_SCAN = 0x08000000
                kernel32 = ctypes.windll.kernel32
                handle = kernel32.CreateFileW(
                    tmp_path,
                    GENERIC_READ,
                    1,  # FILE_SHARE_READ
                    None,
                    OPEN_EXISTING,
                    FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN,
                    None,
                )
                if handle != -1 and handle != ctypes.c_void_p(-1).value:
                    try:
                        # VirtualAlloc guarantees page-aligned buffer for NO_BUFFERING
                        kernel32.VirtualAlloc.restype = ctypes.c_void_p
                        buf = kernel32.VirtualAlloc(None, block_size, 0x3000, 0x04)
                        if buf:
                            try:
                                bytes_read = ctypes.c_ulong(0)
                                t1 = time.perf_counter()
                                while read_bytes < total_bytes:
                                    ok = kernel32.ReadFile(
                                        handle,
                                        ctypes.c_void_p(buf),
                                        block_size,
                                        ctypes.byref(bytes_read),
                                        None,
                                    )
                                    if not ok or bytes_read.value == 0:
                                        break
                                    read_bytes += bytes_read.value
                                read_s = max(time.perf_counter() - t1, 1e-6)
                                unbuffered = read_bytes > 0
                            finally:
                                kernel32.VirtualFree(ctypes.c_void_p(buf), 0, 0x8000)
                    finally:
                        kernel32.CloseHandle(handle)
            except Exception:
                unbuffered = False

        if not unbuffered:
            read_bytes = 0
            t1 = time.perf_counter()
            with open(tmp_path, "rb", buffering=0) as f:
                while True:
                    b = f.read(block_size)
                    if not b:
                        break
                    read_bytes += len(b)
            read_s = max(time.perf_counter() - t1, 1e-6)

        read_gbs = (read_bytes / (1024**3)) / read_s
        return {
            "ok": True,
            "size_mb": round(read_bytes / (1024**2), 1),
            "read_gbs": round(read_gbs, 2),
            "write_gbs": round(write_gbs, 2),
            "read_mbs": round(read_gbs * 1024, 0),
            "write_mbs": round(write_gbs * 1024, 0),
            "unbuffered": unbuffered,
            "note": (
                "Direct unbuffered NVMe read (FILE_FLAG_NO_BUFFERING)"
                if unbuffered
                else "Standard buffered read (may include OS page cache)"
            ),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass


def probe_all(target_dir: str | None = None) -> dict[str, Any]:
    cpu = detect_cpu()
    memory = detect_memory()
    gpu = detect_gpus()
    storage = detect_storage(target_dir)

    # Derive simple hardware tier label
    if gpu["has_discrete_gpu"] and gpu["best_vram_gb"] >= 16:
        hw_tier = "Workstation GPU Tier (VRAM + RAM + NVMe)"
    elif gpu["has_discrete_gpu"] and gpu["best_vram_gb"] >= 6:
        hw_tier = "Hybrid Discrete GPU Tier (VRAM + RAM + NVMe)"
    elif gpu["vulkan_available"] and memory["total_gb"] >= 14:
        hw_tier = "Unified APU / iGPU Hybrid Tier (CPU + Vulkan iGPU + LPDDR + NVMe)"
    else:
        hw_tier = "Pure CPU + RAM + SSD Tier"

    return {
        "os": f"{platform.system()} {platform.release()}",
        "hostname": platform.node(),
        "hw_tier": hw_tier,
        "cpu": cpu,
        "memory": memory,
        "gpu": gpu,
        "storage": storage,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
