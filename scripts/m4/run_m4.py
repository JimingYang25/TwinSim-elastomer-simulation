"""M4 orchestrator: runs s401 -> s403 -> s404 -> s405 with logs and stage_status.json."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run_stage(name: str, cmd: list[str], log_dir: Path, cwd: Path) -> dict:
    log_path = log_dir / f"{name}.log"
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", errors="replace")
    log_text = f"CMD: {' '.join(cmd)}\nEXIT: {proc.returncode}\n\n--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n"
    log_path.write_text(log_text, encoding="utf-8")
    print(f"[{name}] exit={proc.returncode} (log: {log_path})", flush=True)
    return {"returncode": proc.returncode, "log": str(log_path), "cmd": cmd}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()

    twin_root = Path(__file__).resolve().parents[2]
    workspace = twin_root.parent
    sdir = twin_root / "scripts" / "m4"
    cfg_path = args.config.resolve() if args.config is not None else (twin_root / "configs" / "m4_optics.yaml")
    out = args.out.resolve()
    work = args.work.resolve()
    log_dir = out / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    py = str(Path(sys.executable).resolve())

    status: dict[str, dict] = {}
    scene_npz = work / "m4_optical_scene.npz"
    status["s401_scene_export"] = run_stage(
        "s401_scene_export",
        [py, str(sdir / "s401_export_deformed_optical_scene.py"), "--m4-config", str(cfg_path), "--out-npz", str(scene_npz), "--out-json", str(out / "s401_scene_export.json"), "--work-dir", str(work / "uipc_run")],
        log_dir, workspace,
    )
    status["s403_pinhole_slab"] = run_stage(
        "s403_pinhole_slab",
        [py, str(sdir / "s403_pinhole_slab_test.py"), "--config", str(cfg_path), "--work-dir", str(work / "cal_tests"), "--out-json", str(out / "s403_pinhole_and_slab.json")],
        log_dir, workspace,
    )
    status["s404_render_passes"] = run_stage(
        "s404_render_passes",
        [py, str(sdir / "s404_render_optical_passes.py"), "--config", str(cfg_path), "--scene-npz", str(scene_npz), "--work-dir", str(work), "--out-json", str(out / "s404_render_summary.json")],
        log_dir, workspace,
    )
    status["s405_verify_report"] = run_stage(
        "s405_verify_report",
        [py, str(sdir / "s405_m4_verify_and_report.py"), "--config", str(cfg_path), "--work-dir", str(work), "--out-dir", str(out)],
        log_dir, workspace,
    )
    (out / "stage_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    return 0 if all(v["returncode"] == 0 for v in status.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
