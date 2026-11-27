"""M0 orchestrator: runs all M0 verification stages, captures logs, writes qc.json and M0_REPORT.md."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def run_stage(name: str, cmd: list[str], log_dir: Path, cwd: Path, env: dict[str, str] | None = None) -> dict:
    log_path = log_dir / f"{name}.log"
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    log_text = f"CMD: {' '.join(cmd)}\nEXIT: {proc.returncode}\n\n--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n"
    log_path.write_text(log_text, encoding="utf-8")
    print(f"[{name}] exit={proc.returncode} (log: {log_path})")
    return {"returncode": proc.returncode, "log": str(log_path), "cmd": cmd}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--blender", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    args = parser.parse_args()

    twin_root = Path(__file__).resolve().parents[2]
    workspace = twin_root.parent
    scripts_dir = twin_root / "scripts" / "m0"
    cfg_path = twin_root / "configs" / "m0_minimal.yaml"
    out = args.out.resolve()
    runs = args.runs.resolve() / "m0_minimal"
    log_dir = out / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    optix_cache = twin_root / ".tools" / "optix_cache"
    optix_cache.mkdir(parents=True, exist_ok=True)
    os.environ["OPTIX_CACHE_PATH"] = str(optix_cache)

    py = Path(sys.executable).resolve()

    # Record pip freeze cleanly via importlib.metadata
    pkgs = sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions())
    freeze_path = out / "pip_freeze.txt"
    freeze_path.write_text("\n".join(pkgs) + "\n", encoding="utf-8")

    stage_status: dict[str, dict] = {}

    # s00: system info
    repro_cmd = f"{py} {Path(__file__).resolve()} --blender {args.blender} --out {args.out} --runs {args.runs}"
    stage_status["s00_system_info"] = run_stage(
        "s00_system_info",
        [
            str(py), str(scripts_dir / "s00_system_info.py"),
            "--out", str(out / "system_info.json"),
            "--workspace", str(workspace),
            "--wsl-info", str(out / "wsl_info.json"),
            "--pip-freeze", str(freeze_path),
            "--blender", str(args.blender.resolve()),
            "--repro-cmd", repro_cmd,
        ],
        log_dir, workspace,
    )

    # s01: pyuipc doctor
    doc_res = run_stage("s01_uipc_doctor", [str(py), "-m", "uipc", "doctor", "--probe-cuda"], log_dir, workspace)
    stage_status["s01_uipc_doctor"] = doc_res
    doc_log = Path(doc_res["log"]).read_text(encoding="utf-8", errors="replace")
    doc_passed = doc_res["returncode"] == 0 and "CUDA engine probe" in doc_log and "[OK  ]" in doc_log
    (out / "doctor_status.json").write_text(
        json.dumps({"returncode": doc_res["returncode"], "passed": doc_passed, "log": doc_res["log"]}, indent=2),
        encoding="utf-8",
    )

    # s02: pyuipc API inventory
    stage_status["s02_uipc_api_inventory"] = run_stage(
        "s02_uipc_api_inventory",
        [
            str(py), str(scripts_dir / "s02_uipc_api_inventory.py"),
            "--json-out", str(out / "api_inventory.json"),
            "--md-out", str(out / "api_inventory.md"),
        ],
        log_dir, workspace,
    )

    # s03: minimal FEM contact simulation
    main_run = runs / "main"
    stage_status["s03_minimal_fem"] = run_stage(
        "s03_minimal_fem",
        [
            str(py), str(scripts_dir / "s03_minimal_fem.py"),
            "--config", str(cfg_path),
            "--out-dir", str(main_run),
            "--run-id", "m0_minimal_main",
        ],
        log_dir, workspace,
    )

    # s04: physics reproducibility (2 fresh runs)
    stage_status["s04_physics_repro"] = run_stage(
        "s04_physics_repro",
        [
            str(py), str(scripts_dir / "s04_physics_repro.py"),
            "--python", str(py),
            "--s03-script", str(scripts_dir / "s03_minimal_fem.py"),
            "--config", str(cfg_path),
            "--run-a-dir", str(runs / "repro_a"),
            "--run-b-dir", str(runs / "repro_b"),
            "--out", str(out / "physics_repro.json"),
            "--max-diff-threshold", "1.0e-7",
        ],
        log_dir, workspace,
    )

    # Determine max indentation frame from s03 summary
    max_frame = 70
    s03_summary_path = main_run / "summary.json"
    if s03_summary_path.exists():
        max_frame = int(json.loads(s03_summary_path.read_text(encoding="utf-8"))["max_indentation_frame"])

    # s05: Blender Cycles GPU render + round-trip
    npz_path = main_run / "surface_frames.npz"
    stage_status["s05_blender_render"] = run_stage(
        "s05_blender_render",
        [
            str(args.blender.resolve()), "-b", "--factory-startup", "--python-exit-code", "1",
            "-P", str(scripts_dir / "s05_blender_render.py"),
            "--",
            "--npz", str(npz_path),
            "--out-dir", str(out),
            "--frames", "0", str(max_frame),
            "--seed", "42",
            "--samples", "64",
            "--device-pref", "OPTIX",
            "--roundtrip-json", str(out / "blender_render.json"),
            "--tag", "m0_render",
        ],
        log_dir, optix_cache,
    )

    # s06: Render reproducibility (second fresh Blender render of max_frame)
    repro_render_dir = runs / "blender_repro"
    stage_status["s06a_blender_repro_render"] = run_stage(
        "s06a_blender_repro_render",
        [
            str(args.blender.resolve()), "-b", "--factory-startup", "--python-exit-code", "1",
            "-P", str(scripts_dir / "s05_blender_render.py"),
            "--",
            "--npz", str(npz_path),
            "--out-dir", str(repro_render_dir),
            "--frames", str(max_frame),
            "--seed", "42",
            "--samples", "64",
            "--device-pref", "OPTIX",
            "--roundtrip-json", str(repro_render_dir / "blender_render_b.json"),
            "--tag", "m0_repro_b",
        ],
        log_dir, optix_cache,
    )
    img_a = out / f"m0_render_frame_{max_frame:04d}.png"
    img_b = repro_render_dir / f"m0_repro_b_frame_{max_frame:04d}.png"
    stage_status["s06b_render_repro_cmp"] = run_stage(
        "s06b_render_repro_cmp",
        [
            str(py), str(scripts_dir / "s06_render_repro.py"),
            "--img-a", str(img_a),
            "--img-b", str(img_b),
            "--out", str(out / "render_repro.json"),
        ],
        log_dir, workspace,
    )

    # s07: Asset inventory
    stage_status["s07_asset_inventory"] = run_stage(
        "s07_asset_inventory",
        [
            str(py), str(scripts_dir / "s07_asset_inventory.py"),
            "--workspace", str(workspace),
            "--out", str(out / "asset_inventory.json"),
        ],
        log_dir, workspace,
    )

    (out / "stage_status.json").write_text(json.dumps(stage_status, indent=2), encoding="utf-8")

    # s08: Generate M0_REPORT.md and qc.json
    stage_status["s08_report"] = run_stage(
        "s08_report",
        [
            str(py), str(scripts_dir / "s08_report.py"),
            "--out-dir", str(out),
            "--runs-dir", str(runs),
        ],
        log_dir, workspace,
    )
    return 0 if all(v["returncode"] == 0 for v in stage_status.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
