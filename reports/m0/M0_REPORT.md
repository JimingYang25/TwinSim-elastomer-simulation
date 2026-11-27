# DualTac Digital Twin — M0 Environment & API Verification Report

**Baseline M0 Status (preserved):** FAIL  
**Option A Corrective Experiment Status (5 trials):** PASS  
**Calibration Status:** `uncalibrated`  
**Note on project isolation:** Placed under `dualtac_twin/` inside the workspace; ready to be extracted into a standalone repository when needed.

## 1. Exact Reproduction Commands

**Baseline M0 (PowerShell, preserved):**
```powershell
dualtac_twin\.venv\Scripts\python.exe dualtac_twin\scripts\m0\run_m0.py --blender "D:\Desktop\projects\segment_gaussian\dualtac_twin\.tools\blender-5.2.5-windows-x64\blender.exe" --out dualtac_twin\reports\m0 --runs dualtac_twin\runs
```

**Option A 5-Trial Experiment + Contact Gradient Probe + Report (PowerShell):**
```powershell
dualtac_twin\.venv\Scripts\python.exe dualtac_twin\scripts\m0\s04_option_a_repro.py --python dualtac_twin\.venv\Scripts\python.exe --s03-script dualtac_twin\scripts\m0\s03_minimal_fem.py --config dualtac_twin\configs\m0_option_a.yaml --runs-dir dualtac_twin\runs\m0_option_a --out-dir dualtac_twin\reports\m0\option_a --trials 5 --max-diff-threshold 1.0e-7
dualtac_twin\.venv\Scripts\python.exe dualtac_twin\scripts\m0\s09_contact_gradient_doc.py --out-dir dualtac_twin\reports\m0\option_a
dualtac_twin\.venv\Scripts\python.exe dualtac_twin\scripts\m0\s08_report.py --out-dir dualtac_twin\reports\m0 --runs-dir dualtac_twin\runs\m0_minimal --option-a-dir dualtac_twin\reports\m0\option_a
```

**Bash / WSL2 (portable script interface; requires Linux venv & Blender):**
```bash
./dualtac_twin/.venv/bin/python dualtac_twin/scripts/m0/run_m0.py --blender <path-to-blender> --out dualtac_twin/reports/m0 --runs dualtac_twin/runs
```

## 2. Versions & Configuration

- **OS:** Windows 11 (10.0.26300), CPU cores: 24, RAM: 63.43 GiB
- **WSL2 inventory:** Ubuntu-24.04 (WSL2, kernel `Linux Jiming 6.18.33.2-microsoft-standard-WSL2 #1 SMP PREEMPT_DYNAMIC Thu Jun 18 21:54:43 UTC 2026 x86_64 x86_64 x86_64 GNU/Linux`)
- **GPU:** `NVIDIA GeForce RTX 5090 Laptop GPU, 616.92, 24463 MiB, 12.0`
- **NVCC:** `Build cuda_13.3.r13.3/compiler.38244171_0`
- **Python:** `3.12.10 (tags/v3.12.10:0cc8128, Apr  8 2025, 12:21:36) [MSC v.1943 64 bit (AMD64)]` (`D:\Desktop\projects\segment_gaussian\dualtac_twin\.venv\Scripts\python.exe`)
- **pyuipc:** `0.0.29` (`D:\Desktop\projects\segment_gaussian\dualtac_twin\.venv\Lib\site-packages\uipc`), CUDA backend self-contained (CUDA 12.8, sm_120 native SASS)
- **pip freeze SHA-256:** `c3dcacc4540070890973d89a57e3f8629526e148b2f7352d32184c550115bdb6` (see [pip_freeze.txt](pip_freeze.txt))
- **Blender:** `5.2.5 LTS` (`D:\Desktop\projects\segment_gaussian\dualtac_twin\.tools\blender-5.2.5-windows-x64\blender.exe`), Cycles backend `OPTIX`
- **Workspace Git:** is_repo=`False`, HEAD=`None`
- **libuipc Blender extension:** Not installed or depended upon (NPZ exchange used per approved baseline); 0 Blender files bundled in `pyuipc` wheel.

## 3. Pass / Fail Tests (Pre-declared Thresholds)

| Check | Threshold | Actual Value | Result |
|---|---|---|---|
| pyuipc CUDA diagnostics | exit_code == 0 and CUDA engine probe OK | `exit_code=0` | **PASS** |
| Minimal FEM contact run (140 steps) | 0 failed steps, 0 NaNs, min_gap > 0 m | `failed=0, nan=0, min_gap=1.319e-08 m` | **PASS** |
| Physics reproducibility (2 fresh runs) | max |dx| <= 1.0e-07 m | `surface_max=4.419e-06 m, bitwise=False` | **FAIL** |
| Headless Blender Cycles GPU render | GPU backend active (OPTIX/CUDA), exit 0 | `backend=OPTIX, device=NVIDIA GeForce RTX 5090 Laptop GPU` | **PASS** |
| NPZ -> Blender vertex round-trip | max |dx| <= 1.0e-8 m, identical vertex/tri counts | `max_err=2.327e-10 m, topo_ok=True` | **PASS** |
| Render reproducibility (2 fresh Blender runs) | PSNR >= 50.0 dB, within-1 >= 0.999 | `PSNR=inf dB, within_1=1.000000` | **PASS** |

### Root-Cause Diagnosis of Baseline `s04_physics_repro` FAIL

- Baseline `s04_physics_repro` recorded `surface_max_abs_diff_m = 4.419e-06 m` (`surface_mean_abs_diff_m = 1.869e-08 m`, `indenter_max_abs_diff_m = 7.650e-08 m`) against the pre-declared `1.0e-07 m` threshold.
- **Cause:** `s03_minimal_fem.py` ran with `newton.velocity_tol = 0.001 m/s` (corresponding to `velocity_tol * dt = 1.0e-5 m` = 10 µm step tolerance, 100× looser than `1.0e-7 m`) and default `linear_system.tol_rate = 1e-3`. At frame 122 (retraction lift-off), GPU floating-point reduction jitter caused Run A to stop at 1 Newton iteration (5 PCG iterations) while Run B took 2 Newton iterations (45 PCG iterations), producing the 4.42 µm peak difference.
- Per Contract Rule 6, all baseline files (`configs/m0_minimal.yaml`, `runs/m0_minimal/`, `reports/m0/physics_repro.json`, `reports/m0/qc.json`) are preserved untouched.

## 3b. Option A Corrective Experiment (5 Fresh Trials, Unchanged 1.0e-7 m Threshold)

**Result:** **PASS** (all_trials_ok=`True`, overall_surface_max=`2.117e-11 m`, overall_surface_mean=`2.491e-14 m`, overall_indenter_max=`2.845e-14 m`, bitwise_identical=`False`)

### Verified Solver Settings (`configs/m0_option_a.yaml`)
| Key | Default | Option A Resolved | Schema Role |
|---|---|---|---|
| `newton.velocity_tol` | `0.05` m/s | `1e-05` m/s | `1.0e-7 m` displacement tol at `dt = 0.01 s` |
| `newton.velocity_tol_relative` | `0.0` | `0.0` | Disabled (cannot override absolute tol) |
| `newton.semi_implicit.enable` | `1` | `0` | Disabled (no early cumulative-step exit) |
| `newton.transrate_tol` | `0.1` 1/s | `0.1` 1/s | ABD transform-rate convergence tol |
| `linear_system.tol_rate` | `0.001` | `1e-06` | Tightened relative PCG residual tolerance |
| `extras.strict_mode.enable` | `0` | `1` | Nonconvergence / line-search limits raise errors |

### Per-Trial Convergence, Iterations, Pose Tracking & Runtime
| Trial | Exit | Failed / Strict Err | Newton Iters (mean / max / total) | PCG Iters (mean / max / total) | Max |actual - cmd dz| (m) | Actual dz Frame 70 / 140 (m) | Total Wall Time (s) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 0/0 | 3.05 / 9 / 427 | 147.2 / 420 / 20615 | 9.748e-07 | -0.0006990 / -9.810e-10 | 3.633 |
| 2 | 0 | 0/0 | 3.05 / 9 / 427 | 147.3 / 420 / 20620 | 9.748e-07 | -0.0006990 / -9.810e-10 | 3.631 |
| 3 | 0 | 0/0 | 3.05 / 9 / 427 | 147.2 / 420 / 20605 | 9.748e-07 | -0.0006990 / -9.810e-10 | 3.773 |
| 4 | 0 | 0/0 | 3.05 / 9 / 427 | 147.2 / 420 / 20615 | 9.748e-07 | -0.0006990 / -9.810e-10 | 3.647 |
| 5 | 0 | 0/0 | 3.05 / 9 / 427 | 147.2 / 420 / 20610 | 9.748e-07 | -0.0006990 / -9.810e-10 | 3.614 |

### Lift-Off Window (Frames 115–128) & Discrepancy Diagnosis
- **Lift-off window max pairwise surface diff:** `4.337e-18 m`, mean: `1.313e-19 m`
- **Frame 70 (max press) pairwise surface max diff:** `6.505e-18 m`
- **Frame 140 (end) pairwise surface max diff:** `8.674e-19 m`
- **Frames exceeding `1.0e-7 m`:** `[]`
- **Automated diagnosis across inspected frames (`10`):** active_set_differed=`0`, newton_iters_differed=`0`, linear_iters_differed_only=`0`, fp_nondeterminism_same_iters_and_active_set=`10`

![Option A Diagnostics](figures/m0_option_a_repro_diagnostics.png)

## 4. Installed `pyuipc` API Inventory Highlights

Full inventory in [api_inventory.md](api_inventory.md) and [api_inventory.json](api_inventory.json).

| Capability | Status | Findings |
|---|---|---|
| FEM & ABD constitutions | **verified** | `StableNeoHookean`, `ARAP`, `AffineBodyConstitution`, `SoftTransformConstraint`, `SoftPositionConstraint`, `SoftVertexStitch`, `SoftVertexTriangleStitch` |
| Per-element material attrs | **verified** | `tet.tetrahedra().find('mu'|'lambda')`; material-region probe accepted heterogeneous `mu`: `[45977.011, 172413.793]` |
| Motion control | **verified** | `scene.animator().insert(obj, cb)` setting `is_constrained=1` and `aim_transform` |
| Fixed vertices | **verified** | `tet.vertices().find('is_fixed')` |
| Contact / reaction force | **unvalidated (API present)** | See [CONTACT_GRADIENT_NOTE.md](option_a/CONTACT_GRADIENT_NOTE.md) and §4b below. |

### 4b. `ContactSystemFeature.contact_gradient` Analysis (`status: unvalidated`)
- Full note: [CONTACT_GRADIENT_NOTE.md](option_a/CONTACT_GRADIENT_NOTE.md) and [contact_gradient_analysis.json](option_a/contact_gradient_analysis.json).
- Supported primitive types (`10`): `['EE+F', 'PE+F', 'PP+F', 'PT+F', 'EE+N', 'PE+N', 'PP+N', 'PT+N', 'PH+F', 'PH+N']`. Both `PT+N` and `EE+N` carry significant normal force in box-on-gel contact.
- **Sign & Units (`dt^2` probe):** Halving `dt` (`0.01 -> 0.005 s`) reduced raw `indenter_grad_normal[z]` from `-1.527247e-04` to `-3.832120e-05` (ratio `3.9854`, vs `4.0` for `dt^2 * E`), while candidate force `-grad_z / dt^2` remained `+1.527251 N` vs `+1.532860 N` (rel diff `0.3659%`).
- **Status:** **Unvalidated.** Global action–reaction balance (`(gel + indenter)_z ~ 1e-16`) only confirms Newton's 3rd law internally; physical force accuracy against Hertz contact and constrained-body equilibrium must be validated in M1.

### Default vs Resolved Solver Settings (mm-scale awareness)
- `contact.d_hat`: default `0.01` m → resolved `1.0e-5` m (`numerical`)
- `newton.velocity_tol`: default `0.05` m/s (0.5 mm/step) → baseline `0.001` m/s, Option A `1.0e-5` m/s (`numerical`)
- `gravity`: default `[0, -9.8, 0]` (Y-up) → resolved `[0, 0, -9.81]` m/s² (+Z sensor outward)

## 5. Diagnostic Visualizations

![Indenter Motion and Gap](figures/m0_indenter_motion_and_gap.png)

![Rest Frame 0](m0_render_frame_0000.png)  
*(Frame 0 rest state; PNG render 1.098 s)*

![Max Indentation Frame](m0_render_frame_0070.png)  
*(Frame 70 near max indentation 0.499 mm; PNG render 0.311 s)*

## 6. Existing Asset Inventory (`segment_gaussian`, read-only) & User Hardware Inputs

- **USB Calibration (`metadata/calibration_usb_20261122_181008.json`):** User-confirmed sensor camera calibration (`measured_candidate`) — [640, 480], model `OpenCV pinhole radial2`, held-out 5-fold RMS `0.2807657210465611` px, `square_size_mm=None`. Pending focus-lock confirmation at sensor working distance.
- **User-supplied gel & embedded mesh:** **40 × 40 mm** square, **~7 mm** thick blended **Shore 0A + 5A (5:5)** silicone gel; embedded perforated paper (**< 0.1 mm** thick) **~2 mm** below upper contact surface with **16 × 16** equidistant **1.5 mm** diameter circular apertures, completely encapsulated in clear silicone gel (zero air voids). Reference mask `D:\Desktop\apeature_gaussian\outputs\m1\finite_mesh_pilot_001\calibration_target\frames\0000\aperture_mask.png` shows a 14×14 subset.
- **Synthetic lattice (`data/mesh_extraction/synthetic_v1`):** `synthetic_approximation` (1000 train / 160 val 2D-warp images; usable for segmentation pretraining, NOT real hardware geometry).
- **Lattice segmenter (`src/segment_gaussian/mesh_extraction/`):** U-Net++/ResNet34 reusable for M5 image feature extraction.

## 7. Assumptions, Unverified Parameters & What Was Not Tested

- **Assumed / placeholder M0 parameters:** 10×10×5 mm gel block, E=0.1 MPa, ν=0.45, ρ=1070 kg/m³, μ=0.5, 4×4×2 mm rigid indenter.
- **Not tested in M0:** Mechanical accuracy (Hertz / mesh refinement / reaction force validation), real DualTac 40×40×7 mm + embedded paper geometry, refractive optics, OpenCV camera/distortion matching, optical labeling.

## 8. Blockers & Remaining Questions

1. **Before M2 (gel–paper CAD):** Confirm center-to-center pitch / border margin of the `16×16` (`1.5 mm` diameter) apertures on the `40×40 mm` patch (and why `aperture_mask.png` shows `14×14` — camera FOV crop or pilot mask?), plus paper grade/stiffness.
2. **Before M4 / M6 (optics & calibration):** Optical window material/thickness, distance between camera lens and gel bottom ($T_{CS}$), focus-lock confirmation relative to `calibration_usb_20261122_181008.json`, lens f-number, internal LED count/positions, and available M6 test rig (force sensor, z-stage, indenters).

## 9. Recommendation for M1

Await explicit user approval after reviewing the Option A 5-trial M0 results. Once approved, proceed to **M1 (Mechanical Solver Validation)**: thick-block small-indentation Hertz benchmark $F = \frac{4}{3} E^* \sqrt{R}\delta^{3/2}$, independent validation of `ContactSystemFeature.contact_gradient` force extraction, and thin-layer mesh-refinement study.
