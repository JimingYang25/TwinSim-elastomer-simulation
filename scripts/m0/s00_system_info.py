"""Stage s00: Collect host, GPU, Python, Git, and WSL system information."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def run_cmd(cmd: list[str], cwd: Path | None = None) -> dict:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        return {
            "cmd": cmd,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except Exception as exc:
        return {"cmd": cmd, "returncode": -1, "stdout": "", "stderr": repr(exc)}


def get_ram_bytes() -> int | None:
    if sys.platform == "win32":
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return int(stat.ullTotalPhys)
    elif hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
        return int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--wsl-info", type=Path, default=None)
    parser.add_argument("--pip-freeze", type=Path, default=None)
    parser.add_argument("--blender", type=str, default="")
    parser.add_argument("--repro-cmd", type=str, default="")
    args = parser.parse_args()

    nvidia = run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,compute_cap",
            "--format=csv,noheader",
        ]
    )
    nvcc = run_cmd(["nvcc", "--version"])
    git_head = run_cmd(["git", "-C", str(args.workspace), "rev-parse", "HEAD"])
    git_status = run_cmd(["git", "-C", str(args.workspace), "status", "--porcelain"])

    pip_freeze_hash = None
    if args.pip_freeze and args.pip_freeze.exists():
        pip_freeze_hash = hashlib.sha256(args.pip_freeze.read_bytes()).hexdigest()

    wsl_data = None
    if args.wsl_info and args.wsl_info.exists():
        wsl_data = json.loads(args.wsl_info.read_text(encoding="utf-8"))

    blender_ver = None
    if args.blender and Path(args.blender).exists():
        blender_ver = run_cmd([args.blender, "--version"])

    ram_bytes = get_ram_bytes()
    info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "reproduction_command": args.repro_cmd or " ".join(sys.argv),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "ram_bytes": ram_bytes,
            "ram_gib": round(ram_bytes / (1024**3), 2) if ram_bytes else None,
        },
        "python": {
            "executable": sys.executable,
            "version": sys.version,
            "prefix": sys.prefix,
        },
        "gpu_nvidia_smi": nvidia,
        "nvcc": nvcc,
        "git": {
            "is_repo": git_head["returncode"] == 0,
            "head": git_head["stdout"] if git_head["returncode"] == 0 else None,
            "head_err": git_head["stderr"] if git_head["returncode"] != 0 else "",
            "dirty_file_count": (
                len([ln for ln in git_status["stdout"].splitlines() if ln.strip()])
                if git_status["returncode"] == 0
                else None
            ),
        },
        "pip_freeze_sha256": pip_freeze_hash,
        "blender_path": args.blender,
        "blender_version": blender_ver,
        "wsl_inventory": wsl_data,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Wrote system info to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
