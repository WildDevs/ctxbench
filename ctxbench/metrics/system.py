"""System profiling, high-frequency resource sampling and preflight checks.

Sampling runs in a background thread (default 20 Hz). On Linux/AMD the GPU is
read directly from sysfs (cheap, accurate); NVIDIA uses ``nvidia-smi``; macOS
falls back to host memory only (unified memory). Unavailable metrics are stored
as ``None`` with an explanatory ``reasons`` entry, never fabricated.
"""

from __future__ import annotations

import glob
import logging
import os
import platform
import re
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import psutil

from .. import __version__

log = logging.getLogger("ctxbench.system")

_MIB = 1e6  # we report MB as 1e6 bytes (decimal megabytes)


def _read_text(path: str | Path) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _read_int(path: str | Path) -> int | None:
    text = _read_text(path)
    if text is None:
        return None
    try:
        return int(text.split()[0])
    except (ValueError, IndexError):
        return None


def _read_float(path: str | Path) -> float | None:
    text = _read_text(path)
    if text is None:
        return None
    try:
        return float(text.split()[0])
    except (ValueError, IndexError):
        return None


def _run(cmd: list[str], timeout: float = 5.0) -> str | None:
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 and not proc.stdout.strip():
        return None
    return proc.stdout


# ---------------------------------------------------------------------------
# PCI / GPU discovery
# ---------------------------------------------------------------------------

def _pci_names() -> dict[str, str]:
    """Map PCI slot (e.g. '03:00.0') to a human-readable device name via lspci."""
    output = _run(["lspci", "-nn"], timeout=5)
    names: dict[str, str] = {}
    if not output:
        return names
    for line in output.splitlines():
        parts = line.split(" ", 1)
        if len(parts) != 2:
            continue
        slot, rest = parts[0], parts[1]
        if "]: " not in rest:
            continue
        _, name = rest.split("]: ", 1)
        name = re.sub(r"\s*\(rev [0-9a-fA-F]+\)\s*$", "", name).strip()
        name = re.sub(r"\s*\[[0-9a-fA-F]{4}:[0-9a-fA-F]{4}\]\s*$", "", name).strip()
        names.setdefault(slot, name)
    return names


def _amd_gpu_candidates() -> list[dict[str, Any]]:
    """Enumerate AMD GPUs exposing amdgpu sysfs memory counters."""
    names = _pci_names()
    gpus: list[dict[str, Any]] = []
    for card in sorted(glob.glob("/sys/class/drm/card[0-9]*")):
        dev = Path(card) / "device"
        total = _read_int(dev / "mem_info_vram_total")
        if total is None:
            continue
        pci_full = os.path.basename(os.path.realpath(dev))  # e.g. 0000:03:00.0
        slot = pci_full.split(":", 1)[-1] if pci_full.count(":") >= 2 else pci_full
        hwmon_dir = None
        for hw in sorted(glob.glob(str(dev / "hwmon" / "hwmon*"))):
            if Path(hw, "temp1_input").exists():
                hwmon_dir = Path(hw)
                break
        gpus.append(
            {
                "kind": "amd_sysfs",
                "name": names.get(slot) or f"AMD GPU ({pci_full})",
                "pci": pci_full,
                "vram_total_mb": round(total / _MIB, 1),
                "device_dir": str(dev),
                "hwmon_dir": str(hwmon_dir) if hwmon_dir else None,
                "card": card,
            }
        )
    return gpus


_NVIDIA_QUERY = "index,name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw,driver_version"


def _nvidia_gpus() -> list[dict[str, Any]]:
    """Enumerate NVIDIA GPUs via nvidia-smi, if present."""
    if not shutil.which("nvidia-smi"):
        return []
    output = _run(
        ["nvidia-smi", f"--query-gpu={_NVIDIA_QUERY}", "--format=csv,noheader,nounits"],
        timeout=8,
    )
    gpus: list[dict[str, Any]] = []
    if not output:
        return gpus
    for line in output.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8:
            continue
        try:
            index = int(parts[0])
        except ValueError:
            continue
        gpus.append(
            {
                "kind": "nvidia",
                "index": index,
                "name": parts[1],
                "vram_total_mb": _to_float(parts[2]),
                "pci": None,
                "driver_version": parts[7] if parts[7] and parts[7] != "[N/A]" else None,
            }
        )
    return gpus


def _to_float(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


class GpuMonitor:
    """Reads GPU counters (VRAM, utilisation, temperature, power) in one call."""

    def __init__(self, kind: str, index: int, spec: dict[str, Any]) -> None:
        self.kind = kind
        self.index = index
        self.spec = spec
        self.name: str = spec.get("name", "GPU")

    @classmethod
    def detect(cls, prefer_index: int | None = None) -> "GpuMonitor | None":
        nvidia = _nvidia_gpus()
        if nvidia:
            idx = 0
            if prefer_index is not None:
                for i, gpu in enumerate(nvidia):
                    if gpu.get("index") == prefer_index or i == prefer_index:
                        idx = i
                        break
            return cls("nvidia", int(nvidia[idx].get("index", idx)), nvidia[idx])
        amd = _amd_gpu_candidates()
        if amd:
            # Default: the device with the largest VRAM (discrete GPU, not the iGPU).
            amd_sorted = sorted(amd, key=lambda g: g.get("vram_total_mb") or 0, reverse=True)
            chosen = amd_sorted[0]
            if prefer_index is not None and 0 <= prefer_index < len(amd_sorted):
                chosen = amd_sorted[prefer_index]
            chosen = dict(chosen)
            chosen["index"] = amd.index(chosen) if chosen in amd else 0
            return cls("amd_sysfs", int(chosen.get("index", 0)), chosen)
        return None

    # --------------------------------------------------------------- sampling
    def read(self) -> dict[str, Any]:
        if self.kind == "amd_sysfs":
            dev = self.spec["device_dir"]
            total = _read_int(Path(dev) / "mem_info_vram_total")
            used = _read_int(Path(dev) / "mem_info_vram_used")
            result: dict[str, Any] = {
                "vram_total_mb": round(total / _MIB, 1) if total is not None else None,
                "vram_used_mb": round(used / _MIB, 1) if used is not None else None,
                "gpu_busy_pct": _read_int(Path(dev) / "gpu_busy_percent"),
                "gpu_temp_c": None,
                "gpu_temp_junction_c": None,
                "gpu_power_w": None,
            }
            hw = self.spec.get("hwmon_dir")
            if hw:
                edge = _read_int(Path(hw) / "temp1_input")
                junction = _read_int(Path(hw) / "temp2_input")
                power = _read_int(Path(hw) / "power1_average")
                result["gpu_temp_c"] = edge / 1000.0 if edge is not None else None
                result["gpu_temp_junction_c"] = junction / 1000.0 if junction is not None else None
                result["gpu_power_w"] = power / 1e6 if power is not None else None
            return result
        if self.kind == "nvidia":
            out = _run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                    "-i",
                    str(self.index),
                ],
                timeout=3,
            )
            if not out:
                return {}
            parts = [p.strip() for p in out.strip().splitlines()[0].split(",")]
            if len(parts) < 5:
                return {}
            return {
                "vram_used_mb": _to_float(parts[0]),
                "vram_total_mb": _to_float(parts[1]),
                "gpu_busy_pct": _to_float(parts[2]),
                "gpu_temp_c": _to_float(parts[3]),
                "gpu_temp_junction_c": None,
                "gpu_power_w": _to_float(parts[4]),
            }
        return {}

    # --------------------------------------------------------------- processes
    def list_processes(self) -> list[dict[str, Any]]:
        """Best-effort list of processes using the GPU: [{pid, name, vram_mb}]."""
        if self.kind == "nvidia":
            out = _run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,process_name,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                timeout=4,
            )
            procs: list[dict[str, Any]] = []
            if not out:
                return procs
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 3:
                    continue
                try:
                    pid = int(parts[0])
                except ValueError:
                    continue
                procs.append(
                    {
                        "pid": pid,
                        "name": os.path.basename(parts[1]),
                        "vram_mb": _to_float(parts[2]),
                    }
                )
            return procs
        if self.kind == "amd_sysfs":
            out = _run(["rocm-smi", "--showpids"], timeout=6)
            procs = []
            if not out:
                return procs
            for line in out.splitlines():
                if not line or line.startswith("=") or "PID" in line:
                    continue
                fields = [f.strip() for f in re.split(r"\t+|\s{2,}", line) if f.strip()]
                if len(fields) < 4 or not fields[0].isdigit():
                    continue
                pid = int(fields[0])
                name = fields[1]
                vram_bytes: int | None = None
                for token in fields[2:]:
                    if token.isdigit() and int(token) > 1024:
                        vram_bytes = int(token)
                        break
                procs.append(
                    {
                        "pid": pid,
                        "name": name,
                        "vram_mb": round(vram_bytes / _MIB, 1) if vram_bytes is not None else None,
                    }
                )
            return procs
        return []


# ---------------------------------------------------------------------------
# CPU power (RAPL) and temperature helpers
# ---------------------------------------------------------------------------

class RaplReader:
    """Reads CPU package energy from Linux powercap RAPL and derives watts."""

    def __init__(self) -> None:
        self.path: Path | None = None
        self.max_energy: int | None = None
        self.reason: str | None = None
        candidate = Path("/sys/class/powercap/intel-rapl:0")
        if candidate.exists():
            energy_file = candidate / "energy_uj"
            try:
                energy_file.read_text()
                self.path = energy_file
                max_range = _read_int(candidate / "max_energy_range_uj")
                self.max_energy = max_range if max_range and max_range > 0 else None
            except OSError as exc:
                self.reason = f"RAPL energy counter not readable ({exc.strerror or exc})"
        else:
            self.reason = "No RAPL powercap device found"
        self._last: tuple[float, int] | None = None

    @property
    def available(self) -> bool:
        return self.path is not None

    def read_watts(self) -> float | None:
        if self.path is None:
            return None
        energy = _read_int(self.path)
        if energy is None:
            return None
        now = time.perf_counter()
        result: float | None = None
        if self._last is not None:
            prev_t, prev_energy = self._last
            delta = energy - prev_energy
            if delta < 0:  # counter wrapped
                if self.max_energy:
                    delta += self.max_energy
                else:
                    delta = 0
            elapsed = now - prev_t
            if elapsed > 0 and delta >= 0:
                result = (delta / 1e6) / elapsed
        self._last = (now, energy)
        return result


def _cpu_temperature_c() -> tuple[float | None, str | None]:
    try:
        temps = psutil.sensors_temperatures(fahrenheit=False) or {}
    except (AttributeError, OSError):
        return None, "psutil sensors_temperatures unavailable"
    preferred = ("k10temp", "zenpower", "coretemp", "cpu_thermal", "acpitz")
    for chip in preferred:
        entries = temps.get(chip)
        if not entries:
            continue
        for entry in entries:
            if entry.label and entry.label.lower() in ("tctl", "package id 0", "package"):
                return entry.current, chip
        if entries:
            return entries[0].current, chip
    for chip, entries in temps.items():
        if entries and "nvme" not in chip and "amdgpu" not in chip:
            return entries[0].current, chip
    return None, "no CPU temperature sensor found"


def _cpu_frequency_mhz() -> float | None:
    try:
        freq = psutil.cpu_freq()
    except (AttributeError, OSError):
        return None
    if freq is None:
        return None
    return float(freq.current) if freq.current else None


def _cpu_freq_max_mhz() -> float | None:
    text = _read_text("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq")
    if text:
        try:
            return int(text) / 1000.0
        except ValueError:
            pass
    try:
        freq = psutil.cpu_freq()
        if freq is not None and freq.max:
            return float(freq.max)
    except (AttributeError, OSError):
        pass
    return None


def _cpu_governor() -> str | None:
    return _read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

class SystemSampler:
    """Samples host memory, GPU counters, power and process RSS in a thread."""

    def __init__(
        self,
        gpu: GpuMonitor | None,
        interval_s: float = 0.05,
        pids: list[int] | None = None,
    ) -> None:
        self.gpu = gpu
        self.interval_s = max(0.01, float(interval_s))
        self.pids = list(pids or [])
        self._samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._rapl = RaplReader()
        self._cpu_temp_chip: str | None = None
        self._cpu_temp_available = True
        self._procs: list[psutil.Process] = []
        for pid in self.pids:
            try:
                self._procs.append(psutil.Process(pid))
            except (psutil.Error, ValueError):
                continue
        self._started_at: float | None = None

    def _sample(self) -> dict[str, Any]:
        sample: dict[str, Any] = {"t": time.perf_counter()}
        try:
            vm = psutil.virtual_memory()
            sample["host_used_mb"] = round(vm.used / _MIB, 1)
            sample["host_available_mb"] = round(vm.available / _MIB, 1)
        except OSError:
            sample["host_used_mb"] = None
            sample["host_available_mb"] = None
        if self.gpu is not None:
            sample.update(self.gpu.read())
        sample["cpu_power_w"] = self._rapl.read_watts()
        if self._cpu_temp_available:
            temp, chip = _cpu_temperature_c()
            if temp is None:
                self._cpu_temp_available = temp is not None
            else:
                self._cpu_temp_chip = chip
            sample["cpu_temp_c"] = temp
        else:
            sample["cpu_temp_c"] = None
        sample["cpu_freq_mhz"] = _cpu_frequency_mhz()
        rss: float | None = None
        for proc in self._procs:
            try:
                rss = (rss or 0.0) + proc.memory_info().rss / _MIB
            except (psutil.Error, ValueError):
                continue
        sample["proc_rss_mb"] = round(rss, 1) if rss is not None else None
        return sample

    def start(self) -> None:
        self._samples = []
        self._stop.clear()
        self._started_at = time.perf_counter()
        self._samples.append(self._sample())
        self._thread = threading.Thread(target=self._run, name="ctxbench-sampler", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        next_t = time.perf_counter() + self.interval_s
        while not self._stop.is_set():
            delay = next_t - time.perf_counter()
            if delay > 0:
                if self._stop.wait(delay):
                    break
            self._samples.append(self._sample())
            next_t += self.interval_s
            if next_t < time.perf_counter():  # we fell behind; resynchronise
                next_t = time.perf_counter() + self.interval_s

    def stop(self) -> list[dict[str, Any]]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        return list(self._samples)


def _field_stats(samples: list[dict[str, Any]], key: str) -> dict[str, float] | None:
    vals = [float(s[key]) for s in samples if s.get(key) is not None]
    if not vals:
        return None
    return {
        "n": len(vals),
        "first": round(vals[0], 3),
        "last": round(vals[-1], 3),
        "mean": round(sum(vals) / len(vals), 3),
        "min": round(min(vals), 3),
        "max": round(max(vals), 3),
    }


def summarize_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate a sampler trace into baseline/peak/mean figures."""
    if not samples:
        return {"samples": 0, "sample_hz": None}
    duration = max(0.0, samples[-1]["t"] - samples[0]["t"])
    hz = (len(samples) - 1) / duration if duration > 0 else None
    fields = {
        "vram_used_mb": "vram",
        "host_used_mb": "host_used",
        "host_available_mb": "host_available",
        "proc_rss_mb": "proc_rss",
        "gpu_power_w": "gpu_power",
        "gpu_busy_pct": "gpu_busy",
        "gpu_temp_c": "gpu_temp",
        "gpu_temp_junction_c": "gpu_temp_junction",
        "cpu_power_w": "cpu_power",
        "cpu_temp_c": "cpu_temp",
        "cpu_freq_mhz": "cpu_freq",
        "vram_total_mb": "vram_total",
    }
    out: dict[str, Any] = {
        "samples": len(samples),
        "sample_hz": round(hz, 2) if hz is not None else None,
        "duration_s": round(duration, 4),
    }
    for key, prefix in fields.items():
        stats = _field_stats(samples, key)
        if stats is not None:
            out[f"{prefix}_baseline"] = stats["first"]
            out[f"{prefix}_peak"] = stats["max"]
            out[f"{prefix}_mean"] = stats["mean"]
            out[f"{prefix}_min"] = stats["min"]
    return out


# ---------------------------------------------------------------------------
# Static profile
# ---------------------------------------------------------------------------

def _distro_pretty() -> str:
    text = _read_text("/etc/os-release") or ""
    for line in text.splitlines():
        if line.startswith("PRETTY_NAME="):
            return line.split("=", 1)[1].strip().strip('"')
    return platform.platform()


def _rocm_version() -> str | None:
    version = _read_text("/opt/rocm/.info/version")
    if version:
        return version.splitlines()[0].strip()
    out = _run(["rocm-smi", "--version"], timeout=5)
    if out:
        match = re.search(r"ROCm(?: version)?[:\s]+([0-9][^\s]*)", out)
        if match:
            return match.group(1)
    return None


def collect_system_profile() -> dict[str, Any]:
    """Collect static system information for the report."""
    cpu_model = platform.processor() or None
    cpuinfo = _read_text("/proc/cpuinfo") or ""
    for line in cpuinfo.splitlines():
        if line.lower().startswith("model name"):
            cpu_model = line.split(":", 1)[1].strip()
            break
    # Prefer lscpu for the marketing model name (platform.processor() is often a codename).
    lscpu = _run(["lscpu"], timeout=3)
    if lscpu:
        for line in lscpu.splitlines():
            if line.lower().startswith("model name:"):
                cpu_model = line.split(":", 1)[1].strip()
                break

    memory = psutil.virtual_memory()
    gpu_monitor = GpuMonitor.detect()

    gpu_profile: list[dict[str, Any]] = []
    for gpu in _nvidia_gpus():
        gpu_profile.append(
            {
                "name": gpu["name"],
                "vendor": "NVIDIA",
                "vram_total_mb": gpu.get("vram_total_mb"),
                "driver_version": gpu.get("driver_version"),
                "api": "CUDA",
            }
        )
    for gpu in _amd_gpu_candidates():
        gpu_profile.append(
            {
                "name": gpu["name"],
                "vendor": "AMD",
                "vram_total_mb": gpu.get("vram_total_mb"),
                "pci": gpu.get("pci"),
                "api": "ROCm/HIP",
            }
        )

    rapl = RaplReader()
    packages: dict[str, str] = {}
    for name in ("numpy", "matplotlib", "requests", "psutil", "yaml"):
        try:
            module = __import__(name)
            packages[name] = getattr(module, "__version__", "unknown")
        except Exception:  # pragma: no cover - defensive
            packages[name] = "not installed"

    profile: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "distro": _distro_pretty(),
            "machine": platform.machine(),
        },
        "python": platform.python_version(),
        "tool_version": __version__,
        "cpu": {
            "model": cpu_model,
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "freq_max_mhz": _cpu_freq_max_mhz(),
            "governor": _cpu_governor(),
        },
        "memory_total_mb": round(memory.total / _MIB, 1),
        "gpus": gpu_profile,
        "gpu_runtime": {
            "rocm_version": _rocm_version(),
            "selected_monitor": (
                f"{gpu_monitor.kind} ({gpu_monitor.name})" if gpu_monitor else None
            ),
        },
        "power": {
            "rapl_available": rapl.available,
            "rapl_reason": rapl.reason,
            "gpu_power_source": (
                "nvidia-smi power.draw" if gpu_monitor and gpu_monitor.kind == "nvidia"
                else "amdgpu hwmon power1_average" if gpu_monitor and gpu_monitor.kind == "amd_sysfs"
                else None
            ),
        },
        "packages": packages,
        "sampling": {
            "interval_s": None,  # filled by the runner with the effective interval
            "target_hz": None,
        },
    }
    return profile


# ---------------------------------------------------------------------------
# Preflight checks
# ---------------------------------------------------------------------------

def preflight_check(
    *,
    gpu: GpuMonitor | None,
    own_pids: set[int],
    target_context_tokens: int,
    decode_tokens: int,
    kv_bytes_per_token: float | None,
) -> dict[str, Any]:
    """Inspect system state before a measurement point and emit warnings."""
    warnings: list[str] = []
    snapshot: dict[str, Any] = {
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "target_prompt_tokens": target_context_tokens,
        "decode_tokens": decode_tokens,
    }
    try:
        vm = psutil.virtual_memory()
        snapshot["host_available_mb"] = round(vm.available / _MIB, 1)
        snapshot["host_used_mb"] = round(vm.used / _MIB, 1)
        if vm.available / _MIB < 2048:
            warnings.append(f"Low free host memory: {vm.available / _MIB:.0f} MB available")
    except OSError:
        pass

    snapshot["cpu_temp_c"], _ = _cpu_temperature_c()
    snapshot["cpu_freq_mhz"] = _cpu_frequency_mhz()
    snapshot["cpu_freq_max_mhz"] = _cpu_freq_max_mhz()
    snapshot["cpu_governor"] = _cpu_governor()
    if snapshot["cpu_temp_c"] is not None and snapshot["cpu_temp_c"] >= 90:
        warnings.append(f"CPU temperature high: {snapshot['cpu_temp_c']:.0f} C")
    if (
        snapshot["cpu_freq_mhz"]
        and snapshot["cpu_freq_max_mhz"]
        and snapshot["cpu_freq_mhz"] < 0.7 * snapshot["cpu_freq_max_mhz"]
        and (snapshot["cpu_temp_c"] or 0) >= 75
    ):
        warnings.append("CPU frequency well below maximum at high temperature (thermal throttling?)")

    if gpu is not None:
        gpu_now = gpu.read()
        snapshot["gpu"] = gpu_now
        temp = gpu_now.get("gpu_temp_c")
        if temp is not None:
            if temp >= 87:
                warnings.append(f"GPU temperature critical: {temp:.0f} C (thermal throttling likely)")
            elif temp >= 80:
                warnings.append(f"GPU temperature high: {temp:.0f} C")
        used = gpu_now.get("vram_used_mb")
        total = gpu_now.get("vram_total_mb")
        if used is not None and total is not None:
            free = total - used
            snapshot["vram_free_mb"] = round(free, 1)
            if kv_bytes_per_token:
                needed = target_context_tokens * kv_bytes_per_token / _MIB
                snapshot["estimated_kv_mb"] = round(needed, 1)
                if needed > free * 1.05:
                    warnings.append(
                        f"Free VRAM ({free:.0f} MB) is below the estimated KV cache for"
                        f" {target_context_tokens} tokens ({needed:.0f} MB at"
                        f" {kv_bytes_per_token:.0f} bytes/token): OOM is likely"
                    )
            if free < 256:
                warnings.append(f"Very little free VRAM: {free:.0f} MB")
        try:
            others = [
                proc
                for proc in gpu.list_processes()
                if proc["pid"] not in own_pids and (proc.get("vram_mb") or 0) >= 64
            ]
        except Exception as exc:  # noqa: BLE001 - advisory only
            others = []
            snapshot["gpu_process_list_error"] = str(exc)[:200]
        snapshot["other_gpu_processes"] = others
        if others:
            details = ", ".join(
                f"pid {p['pid']} {p['name']} ({p.get('vram_mb')} MB)" for p in others[:4]
            )
            warnings.append(f"Other GPU processes are active: {details}")

    snapshot["warnings"] = warnings
    return snapshot
