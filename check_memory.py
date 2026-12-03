"""Save a current Windows RAM snapshot without starting or unloading a model."""
import ctypes
from datetime import datetime, timezone
import json
from pathlib import Path
import platform


class MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_ulong), ("memory_load_percent", ctypes.c_ulong),
        ("total_physical", ctypes.c_ulonglong), ("available_physical", ctypes.c_ulonglong),
        ("total_pagefile", ctypes.c_ulonglong), ("available_pagefile", ctypes.c_ulonglong),
        ("total_virtual", ctypes.c_ulonglong), ("available_virtual", ctypes.c_ulonglong),
        ("available_extended_virtual", ctypes.c_ulonglong),
    ]


def main():
    if platform.system() != "Windows":
        raise SystemExit("This optional memory snapshot command requires Windows.")
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    result = {
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "total_physical_gib": status.total_physical / 2**30,
        "available_physical_gib": status.available_physical / 2**30,
        "memory_load_percent": status.memory_load_percent,
        "note": "A point-in-time system snapshot, not a model peak-memory measurement.",
    }
    Path(__file__).with_name("memory-current.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
