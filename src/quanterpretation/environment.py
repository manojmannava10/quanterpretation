"""Describe the machine a run happened on. Leaves out anything personal, like the hostname."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any


def _command(*args: str) -> str | None:
    if shutil.which(args[0]) is None:
        return None
    try:
        done = subprocess.run(args, capture_output=True, text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None


def _cpu() -> str | None:
    system = platform.system()
    if system == "Darwin":
        return _command("sysctl", "-n", "machdep.cpu.brand_string")
    if system == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    if system == "Windows":
        return _windows_cpu() or platform.processor() or None
    return platform.processor() or None


def _windows_cpu() -> str | None:
    """The chip's name, e.g. "AMD Ryzen 7 7840U". platform.processor() only gives its family."""
    try:
        import winreg

        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip() or None
    except (ImportError, OSError):
        return None


def _gpu(cpu: str | None) -> str | None:
    if cpu and cpu.startswith("Apple"):
        return cpu  # Apple chips have the GPU built in
    return _command("nvidia-smi", "--query-gpu=name", "--format=csv,noheader")


def _ram_bytes() -> int | None:
    if os.name == "nt":
        return _windows_ram_bytes()
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _windows_ram_bytes() -> int | None:
    """Windows has no sysconf; GlobalMemoryStatusEx gives the installed memory."""
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    try:
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
            return int(status.ullTotalPhys)
    except (AttributeError, OSError):
        pass
    return None


def capture() -> dict[str, Any]:
    is_mac = platform.system() == "Darwin"
    cpu = _cpu()
    return {
        "os": "macOS" if is_mac else platform.system(),
        "os_version": platform.mac_ver()[0] if is_mac else platform.release(),
        "arch": platform.machine(),
        "cpu": cpu,
        "gpu": _gpu(cpu),
        "ram_bytes": _ram_bytes(),
        "python": platform.python_version(),
    }
