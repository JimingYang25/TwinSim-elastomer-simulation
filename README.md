# DualTac Digital Twin

Physically consistent single-camera visual–tactile simulation and dataset pipeline built on `pyuipc` / `libuipc` and headless Blender Cycles.

## Scope

- **Purpose:** Generate physically consistent synthetic datasets for training models deployed on the real DualTac sensor, and support sensor design exploration.
- **Specification:** See [docs/SPEC_v1.md](docs/SPEC_v1.md).
- **Current milestone:** M4 (Camera & Refractive Optics) complete — awaiting user approval for **M5 (Coupled Image-Generation Pipeline)**.
- **Baseline sensor geometry:** 40×40×7 mm silicone gel, `15 MPa` perforated elastomer film 0.50 mm below the contact surface (`z = -0.54 mm`, the `z05` configs), 2 mm PMMA backing, camera 30 mm below.
- **Calibration status:** `uncalibrated` (until M6 passes).

## Milestone Status

| Milestone | Report | Status |
|---|---|---|
| M0 — Environment & API inventory | [reports/m0/M0_REPORT.md](reports/m0/M0_REPORT.md) | PASS after Option A solver-tolerance correction (baseline reproducibility FAIL preserved) |
| M1 — Mechanical solver validation | [reports/m1/M1_REPORT.md](reports/m1/M1_REPORT.md) | PASS (failed M1-A attempt preserved in `attempt_1_baseline/`) |
| M1.5 — Early virtual-marker observability | [reports/m1_5/M1_5_REPORT.md](reports/m1_5/M1_5_REPORT.md), [zero-dilation addendum](reports/m1_5/M1_5_ZERO_DILATION_ADDENDUM.md) | PASS |
| M2 — Gel–film structure (`2.0 GPa` film) | [reports/m2/M2_REPORT.md](reports/m2/M2_REPORT.md) | FAIL (23/25); conditionally approved for M3 (SPEC §8 item 5) |
| M3 — Oracle observability, stiff `2.0 GPa` film, `z = -2.0 mm` | [reports/m3/M3_REPORT.md](reports/m3/M3_REPORT.md) | PASS (upper-bound reference) |
| M3 — Soft `15 MPa` film, `z = -2.0 mm` | [reports/m3_soft_film/M3_REPORT.md](reports/m3_soft_film/M3_REPORT.md) | PASS (reference; superseded film depth) |
| M3 — Soft `15 MPa` film, `z = -0.54 mm` (`z05`) | [reports/m3_soft_film_z05/M3_REPORT.md](reports/m3_soft_film_z05/M3_REPORT.md) | PASS (**baseline** — film depth confirmed, SPEC §8 item 8) |
| M4 — Camera & refractive optics, `z = -2.0 mm` | [reports/m4/M4_REPORT.md](reports/m4/M4_REPORT.md) | PASS (reference; superseded film depth) |
| M4 — Camera & refractive optics, `z = -0.54 mm` (`z05`) | [reports/m4_z05/M4_REPORT.md](reports/m4_z05/M4_REPORT.md) | PASS (**baseline**) |
| M5–M7 | — | Not started |

## Layout

```text
dualtac_twin/
  assets/cad/       # SolidWorks housing parts (.SLDPRT; STEP/STL export still pending)
  configs/          # Per-milestone YAML configs with parameter status tags
  docs/             # Specification (SPEC_v1.md)
  reports/          # Milestone reports, QC JSON, logs, figures (one folder per milestone/variant)
  runs/             # Simulation outputs, NPZ geometry caches, renders (gitignored)
  scripts/          # Milestone pipelines: scripts/mN/run_mN.py orchestrates numbered sNNN stages
  .tools/           # Portable Blender 5.2.5 (Cycles/OptiX) installation (gitignored)
  .venv/            # Python 3.12 virtual environment (gitignored)
```

## Reproduction

Commands are run from the parent `segment_gaussian/` directory. Each report lists its exact PowerShell and bash commands; bash / WSL2 forms:

```bash
./dualtac_twin/.venv/bin/python dualtac_twin/scripts/m0/run_m0.py --blender <path-to-blender> --out dualtac_twin/reports/m0 --runs dualtac_twin/runs
./dualtac_twin/.venv/bin/python dualtac_twin/scripts/m1/run_m1.py --out dualtac_twin/reports/m1 --runs dualtac_twin/runs/m1
./dualtac_twin/.venv/bin/python dualtac_twin/scripts/m1_5/run_m15.py --out dualtac_twin/reports/m1_5 --runs dualtac_twin/runs/m1_5
./dualtac_twin/.venv/bin/python dualtac_twin/scripts/m2/run_m2.py --out dualtac_twin/reports/m2 --runs dualtac_twin/runs/m2
./dualtac_twin/.venv/bin/python dualtac_twin/scripts/m3/run_m3.py --config dualtac_twin/configs/m3_soft_film.yaml --out dualtac_twin/reports/m3_soft_film --runs dualtac_twin/runs/m3_soft_film
./dualtac_twin/.venv/bin/python dualtac_twin/scripts/m3/run_m3.py --config dualtac_twin/configs/m3_soft_film_z05.yaml --out dualtac_twin/reports/m3_soft_film_z05 --runs dualtac_twin/runs/m3_soft_film_z05
./dualtac_twin/.venv/bin/python dualtac_twin/scripts/m4/run_m4.py --out dualtac_twin/reports/m4 --work dualtac_twin/runs/m4
./dualtac_twin/.venv/bin/python dualtac_twin/scripts/m4/run_m4.py --config dualtac_twin/configs/m4_optics_z05.yaml --out dualtac_twin/reports/m4_z05 --work dualtac_twin/runs/m4_z05
```

PowerShell uses the same arguments with `dualtac_twin\.venv\Scripts\python.exe` and backslash paths.
