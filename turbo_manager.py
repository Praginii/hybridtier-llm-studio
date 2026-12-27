"""Safe & reversible Performance / Turbo Manager for HybridTier LLM.

IMPORTANT ENGINEERING & SAFETY NOTE:
True hardware clock/voltage overclocking (CPU multiplier on locked Intel H-series
mobile CPUs, or soldered LPDDR5 timings/frequency from 4800 -> 6400 MT/s) CANNOT
be safely performed from Windows user-space without OEM BIOS/firmware support,
and forced register writes risk crashes, thermal damage, or bricking.

Instead, this module applies SAFE, documented, reversible OS-level optimizations
to unlock maximum real hardware performance during local LLM inference:
  1. Power Plan switching (Balanced <-> High / Ultimate Performance via powercfg)
  2. AC Processor Power throttling floor/ceiling (100% min/max on AC when Turbo ON)
  3. Active LLM process Priority elevation (High) & optional P-core affinity mask
  4. Top RAM consumers inspection (so user can free RAM safely for bigger models)
  5. One-click exact Restore of original Windows power scheme & process settings
"""

from __future__ import annotations

import json
import uuid
import threading
import os
import re
import subprocess
import sys
import time
from typing import Any

import psutil

APP_DIR = (
    os.path.dirname(os.path.abspath(sys.executable))
    if getattr(sys, "frozen", False)
    else os.path.dirname(os.path.abspath(__file__))
)
STATE_FILE = os.path.join(APP_DIR, "data", "turbo_state.json")

LLM_PROCESS_NAMES = {
    "ollama.exe",
    "ollama_llama_server.exe",
    "llama-server.exe",
    "llama-cli.exe",
    "qwen36.exe",
    "colibri.exe",
    "bmoe-server.exe",
    "openset-llm.exe",
}

GUID_HIGH_PERF = "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c"
GUID_BALANCED = "381b4222-f694-41f0-9685-ff5bb260df2e"
GUID_SUB_PROCESSOR = "54533251-82be-4824-96c1-47b60b740d00"
GUID_PROCTHROTTLEMIN = "893dee8e-2bef-41e0-89c6-b55d0929964c"
GUID_PROCTHROTTLEMAX = "bc5038f7-23e0-4960-96da-33abaf5935ec"


def _run(cmd: list[str], timeout: int = 8) -> tuple[int, str]:
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        return res.returncode, (res.stdout or res.stderr or "").strip()
    except Exception as exc:
        return 1, str(exc)


def _load_state() -> dict[str, Any]:
    if not os.path.exists(STATE_FILE):
        return {}
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_state(state: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
    with open(STATE_FILE+".tmp", "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(STATE_FILE+".tmp",STATE_FILE)


def get_power_schemes() -> dict[str, Any]:
    if os.name != "nt":
        return {"active_guid": None, "active_name": "N/A", "schemes": []}
    _, active_out = _run(["powercfg", "/getactivescheme"])
    m_active = re.search(r"([0-9a-fA-F\-]{36})\s*\(([^)]+)\)", active_out)
    active_guid = m_active.group(1).lower() if m_active else None
    active_name = m_active.group(2).strip() if m_active else "Unknown"

    _, list_out = _run(["powercfg", "/list"])
    schemes = []
    for line in list_out.splitlines():
        m = re.search(r"([0-9a-fA-F\-]{36})\s*\(([^)]+)\)(\s*\*?)", line)
        if m:
            schemes.append({
                "guid": m.group(1).lower(),
                "name": m.group(2).strip(),
                "active": bool(m.group(3).strip() == "*"),
            })
    return {"active_guid": active_guid, "active_name": active_name, "schemes": schemes}


def get_battery_status() -> dict[str, Any]:
    bat = psutil.sensors_battery()
    if bat is None:
        return {"has_battery": False, "plugged_in": True, "percent": None}
    return {
        "has_battery": True,
        "plugged_in": bool(bat.power_plugged),
        "percent": round(float(bat.percent), 0),
    }


def get_active_llm_processes() -> list[dict[str, Any]]:
    found = []
    for proc in psutil.process_iter(["pid", "name", "memory_info", "cpu_percent", "cmdline"]):
        try:
            name = (proc.info.get("name") or "").lower()
            cmd = " ".join(proc.info.get("cmdline") or []).lower()
            is_match = name in LLM_PROCESS_NAMES or (
                name == "python.exe" and ("colibri" in cmd or "coli " in cmd)
            )
            if not is_match:
                continue
            mem_mb = round((proc.info["memory_info"].rss if proc.info.get("memory_info") else 0) / (1024**2), 1)
            prio = None
            aff = None
            try:
                prio = int(proc.nice())
            except Exception:
                pass
            try:
                aff = proc.cpu_affinity()
            except Exception:
                pass
            found.append({
                "pid": proc.info["pid"],
                "name": proc.info.get("name"),
                "ram_mb": mem_mb,
                "priority": prio,
                "affinity_count": len(aff) if aff else None,
            })
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    found.sort(key=lambda x: x["ram_mb"], reverse=True)
    return found


def get_top_ram_hogs(limit: int = 8) -> list[dict[str, Any]]:
    agg: dict[str, dict[str, Any]] = {}
    for proc in psutil.process_iter(["pid", "name", "memory_info"]):
        try:
            name = proc.info.get("name") or "unknown"
            mb = (proc.info["memory_info"].rss if proc.info.get("memory_info") else 0) / (1024**2)
            if name not in agg:
                agg[name] = {"name": name, "ram_mb": 0.0, "count": 0}
            agg[name]["ram_mb"] += mb
            agg[name]["count"] += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    items = [
        {"name": v["name"], "ram_mb": round(v["ram_mb"], 0), "ram_gb": round(v["ram_mb"] / 1024.0, 2), "instances": v["count"]}
        for v in agg.values()
    ]
    items.sort(key=lambda x: x["ram_mb"], reverse=True)
    return items[:limit]


def get_oc_feasibility(hw: dict[str, Any]) -> dict[str, Any]:
    cpu_name = hw.get("cpu", {}).get("name", "")
    mem_type = hw.get("memory", {}).get("type", "")
    cfg_mts = hw.get("memory", {}).get("configured_mts")
    rated_mts = hw.get("memory", {}).get("rated_mts")
    is_mobile_locked = bool(re.search(r"i[3579]-\d+[HU]\b", cpu_name)) or ("-13420H" in cpu_name)
    is_unlocked_k = bool(re.search(r"i[3579]-\d+K[FX]?\b", cpu_name)) or ("HX" in cpu_name)

    return {
        "cpu_hardware_oc": "Unlocked (BIOS / XTU / Ryzen Master)" if is_unlocked_k else "Locked (OEM Mobile/Standard Multiplier)",
        "cpu_can_software_oc": is_unlocked_k,
        "ram_hardware_oc": (
            f"BIOS / Firmware only ({mem_type} configured {cfg_mts} MT/s vs rated {rated_mts} MT/s)"
            if (cfg_mts and rated_mts and rated_mts > cfg_mts)
            else f"BIOS XMP/EXPO only ({mem_type})"
        ),
        "ram_can_software_oc": False,
        "safe_tuning_supported": True,
        "notes": [
            "Safe OS Turbo Mode switches Windows power plan to High Performance, removes CPU throttling floor on AC, elevates active LLM priority to High, and pins Intel hybrid P-cores when requested.",
            (
                "This CPU has a locked multiplier; raw voltage/clock overclocking from Windows is NOT safe or supported. Check OEM software (e.g., Lenovo Vantage / BIOS Thermal Mode -> Performance) while plugged into AC."
                if is_mobile_locked
                else "Use official BIOS XMP/EXPO or vendor tuning tools for hardware clock/voltage overclocking."
            ),
        ],
    }


def get_turbo_status(hw: dict[str, Any]) -> dict[str, Any]:
    state = _load_state()
    power = get_power_schemes()
    battery = get_battery_status()
    vm = psutil.virtual_memory()

    return {
        "turbo_active": bool(state.get("turbo_active", False)),
        "original_guid": state.get("original_guid"),
        "original_name": state.get("original_name"),
        "last_changed": state.get("last_changed"),
        "last_actions": state.get("last_actions", []),
        "power": power,
        "battery": battery,
        "cpu_percent": psutil.cpu_percent(interval=0.1),
        "ram_free_gb": round(vm.available / (1024**3), 2),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "llm_processes": get_active_llm_processes(),
        "top_ram_hogs": get_top_ram_hogs(8),
        "oc_feasibility": get_oc_feasibility(hw),
    }


_turbo_lock = threading.Lock()


def enable_turbo_mode(pin_p_cores=False, p_core_count=4):
    with _turbo_lock:
        if os.name != "nt":
            return {"ok": False, "error": "Power plans require Windows."}
        if _load_state().get("turbo_active"):
            return {"ok": False, "error": "Restore the current session first."}
        power = get_power_schemes()
        if not power["active_guid"]:
            return {"ok": False, "error": "Could not capture the current power plan."}
        guid = str(uuid.uuid4())
        source = next((s["guid"] for s in power["schemes"] if s["guid"] == GUID_HIGH_PERF),
                      power["active_guid"])
        state = dict(turbo_active=True, original_guid=power["active_guid"],
                     original_name=power["active_name"], temporary=guid, processes=[],
                     last_changed=time.strftime("%Y-%m-%d %H:%M:%S"))
        warnings = []
        if not get_battery_status().get("plugged_in", True):
            warnings.append("On battery. Connect AC for full performance.")
        _save_state(state)
        if _run(["powercfg","/duplicatescheme",source,guid])[0]:
            _save_state({})
            return {"ok":False,"error":"Could not duplicate the power plan. No settings changed."}
        for setting in (GUID_PROCTHROTTLEMAX,GUID_PROCTHROTTLEMIN):
            if _run(["powercfg","/setacvalueindex",guid,GUID_SUB_PROCESSOR,setting,"100"])[0]:
                return _rollback(state)
        if _run(["powercfg","/setactive",guid])[0]:
            return _rollback(state)
        for info in get_active_llm_processes():
            try:
                p = psutil.Process(info["pid"])
                original = dict(pid=p.pid, created=p.create_time(), priority=int(p.nice()),
                                affinity=p.cpu_affinity())
                state["processes"].append(original)
                _save_state(state)
                p.nice(psutil.HIGH_PRIORITY_CLASS)
                if pin_p_cores:
                    p.cpu_affinity(original["affinity"][:max(1,2*p_core_count)])
            except (psutil.Error,OSError,ValueError) as exc:
                warnings.append(str(exc))
        actions = ["Temporary performance plan enabled"]
        state["last_actions"] = actions
        _save_state(state)
        return {"ok":True,"actions":actions,"warnings":warnings}


def _rollback(state):
    result = _restore(state)
    return {"ok":False,"error":"Performance plan setup failed. "+result.get("error","Rolled back.")}


def _restore(state):
    if not state.get("turbo_active"):
        return {"ok":True,"actions":["No active Turbo session"]}
    original = state.get("original_guid")
    if not original or _run(["powercfg","/setactive",original])[0]:
        return {"ok":False,"error":"Could not restore original plan. Retry Restore."}
    pending = []
    for old in state.get("processes",[]):
        try:
            p = psutil.Process(old["pid"])
            if p.create_time() == old["created"]:
                p.nice(old["priority"])
                p.cpu_affinity(old["affinity"])
        except psutil.NoSuchProcess:
            pass
        except (psutil.Error,OSError,ValueError):
            pending.append(old)
    temp = state.get("temporary")
    if temp and temp != original and not _run(["powercfg","/delete",temp])[0]:
        state.pop("temporary")
    state["processes"] = pending
    if pending or state.get("temporary"):
        _save_state(state)
        return {"ok":False,"error":"Original plan active. Some settings could not be restored. Retry Restore."}
    _save_state({})
    return {"ok":True,"actions":["Original plan and saved process settings restored"]}


def restore_default_mode():
    with _turbo_lock:
        return _restore(_load_state())
