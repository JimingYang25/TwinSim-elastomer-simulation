# DualTac Digital Twin — M3 Oracle Geometric Observability Report

**Overall Status:** PASS  
**Conditional Scope:** `coupled_gel_elastomeric_polymer_film_z05_oracle_observability` (reconstructs dense surface indentation `delta` and 3D displacement `u` from coupled M2 `medium` gel–film aperture features under ideal pinhole projection; optical refraction & distortion deferred to M4)  
**Calibration Status:** `uncalibrated`  

## 1. Exact Reproduction Commands

**PowerShell (Windows native, tested):**
```powershell
dualtac_twin\.venv\Scripts\python.exe dualtac_twin\scripts\m3\run_m3.py --config dualtac_twin\configs\m3_soft_film_z05.yaml --out dualtac_twin\reports\m3_soft_film_z05 --runs dualtac_twin\runs\m3_soft_film_z05
```

**Bash / WSL2:**
```bash
./dualtac_twin/.venv/bin/python dualtac_twin/scripts/m3/run_m3.py --config dualtac_twin/configs/m3_soft_film_z05.yaml --out dualtac_twin/reports/m3_soft_film_z05 --runs dualtac_twin/runs/m3_soft_film_z05
```

## 2. Environment & Dataset Summary

- **Python / Solver:** `3.12.10`, `pyuipc == 0.0.29`, `numpy == 2.5.5`, GPU `NVIDIA GeForce RTX 5090 Laptop GPU, 616.92, 24463 MiB`, git `unavailable`.
- **Trajectories:** `9` training trajectories (`100` active frames) and `6` strictly disjoint held-out test geometries (`70` active frames; `2` press, `2` slide `1.5 mm`, `2` twist `±10 deg`).
- **Physical substrate:** M2 `medium` mesh (`92,411` verts, `497,520` tets, `15 MPa / nu=0.45 / 0.08 mm` polymer film at `z = -0.54 mm`, `upper gel = 0.50 mm`, `16×16×1.5 mm` holes at `2.1 mm` pitch, potted lower sides, rigid acrylic bottom).

## 3. Pre-Declared Acceptance Criteria (Pass / Fail Table)

| Check | Threshold | Actual | Result |
|---|---|---|---|
| Lagrangian 33x33 grid rest barycentric accuracy | <= 1.0e-12 m | 3.469e-18 m | **PASS** |
| M3 trajectory solver health (all 15 runs) | 0 failed/NaN/strict, J>0, poly_gap>0 | all_healthy=True | **PASS** |
| Max indenter tracking lag (all 15 runs) | <= 1.0e-05 m | 2.805e-08 m | **PASS** |
| Top-surface foldovers across all M3 saved frames | <= 0 | 0 | **PASS** |
| Gel-film hole dilation max |dA_3D/A0| (all 15 runs) | <= 20.0% | 12.652% | **PASS** |
| Zero out-of-FOV projected aperture samples (primary 30 mm) | <= 0 | 0 | **PASS** |
| Delta 3D C+S Median Full-Grid NRMSE | <= 0.08 | 0.0166 | **PASS** |
| Delta 3D C+S Median Deformed-Region NRMSE | <= 0.15 | 0.0639 | **PASS** |
| Delta 3D C+S P90 Full-Grid NRMSE | <= 0.15 | 0.0235 | **PASS** |
| Delta 2D C+S Median Full-Grid NRMSE | <= 0.12 | 0.0302 | **PASS** |
| Delta 2D C+S Median Deformed-Region NRMSE | <= 0.22 | 0.1069 | **PASS** |
| Delta 2D C+S P90 Full-Grid NRMSE | <= 0.2 | 0.0457 | **PASS** |
| 3D Disp u (3D C+S) Median Full-Grid Vec NRMSE | <= 0.1 | 0.0197 | **PASS** |
| 3D Disp u (3D C+S) Median Deformed-Region Vec NRMSE | <= 0.2 | 0.0821 | **PASS** |
| 3D Disp u (2D C+S) Median Full-Grid Vec NRMSE | <= 0.15 | 0.0363 | **PASS** |
| 3D Disp u (2D C+S) Median Deformed-Region Vec NRMSE | <= 0.28 | 0.1389 | **PASS** |
| Regime Delta 2D C+S Def Med NRMSE (press) | <= 0.25 | 0.1356 | **PASS** |
| Regime Delta 2D C+S Def Med NRMSE (slide) | <= 0.25 | 0.1078 | **PASS** |
| Regime Delta 2D C+S Def Med NRMSE (twist) | <= 0.25 | 0.1054 | **PASS** |

## 4. Dense Indentation `delta` & 3D Displacement `u` Observability (Held-Out Geometries)

| Model & Feature Set | delta Full Med | delta Full P90 | delta Def Med | u_3D Full Med | u_3D Def Med | u_xy Def RMSE (mm) | u_z Def NRMSE |
|---|---|---|---|---|---|---|---|
| `TPS::3D_center_dz` | 0.0199 | 0.0304 | 0.0785 | - | - | - | - |
| `TPS::2D_area_perspective` | 0.1520 | 0.2002 | 0.5615 | - | - | - | - |
| `GlobalRidge::3D_center` | 0.0729 | 0.1082 | 0.2814 | - | - | - | - |
| `GlobalRidge::3D_center_plus_shape` | 0.0614 | 0.0793 | 0.2316 | - | - | - | - |
| `GlobalRidge::2D_center` | 0.0693 | 0.1296 | 0.2744 | - | - | - | - |
| `GlobalRidge::2D_center_plus_shape` | 0.0677 | 0.1192 | 0.2715 | - | - | - | - |
| `LocalPatchRidge::3D_center` | 0.0173 | 0.0291 | 0.0703 | 0.0236 | 0.0978 | 0.0278 | 0.0664 |
| `LocalPatchRidge::3D_center_plus_shape` | 0.0166 | 0.0235 | 0.0639 | 0.0197 | 0.0821 | 0.0254 | 0.0681 |
| `LocalPatchRidge::2D_center` | 0.0601 | 0.0710 | 0.2343 | 0.0638 | 0.2609 | 0.0452 | 0.2358 |
| `LocalPatchRidge::2D_center_plus_shape` | 0.0302 | 0.0457 | 0.1069 | 0.0363 | 0.1389 | 0.0438 | 0.1047 |
| `LocalPatchRidge::3D_dual_face` | 0.0158 | 0.0234 | 0.0609 | 0.0194 | 0.0806 | 0.0244 | 0.0686 |

## 5. Regime Breakdown (`LocalPatchRidge` on Held-Out Test Shapes)

| Regime / Phase | delta 3D C+S Def Med | delta 2D C+S Def Med | u_3D 3D C+S Def Med | u_3D 2D C+S Def Med | u_xy Def RMSE 2D (mm) | u_xy/max_uxy 2D |
|---|---|---|---|---|---|---|
| `press` | 0.0751 | 0.1356 | 0.0818 | 0.1601 | 0.0369 | 0.7254 |
| `slide` | 0.0581 | 0.1078 | 0.0777 | 0.1464 | 0.0674 | 0.1764 |
| `slide_motion` | 0.0522 | 0.1022 | 0.0784 | 0.1464 | 0.0749 | 0.1457 |
| `twist` | 0.0693 | 0.1054 | 0.0895 | 0.1250 | 0.0416 | 0.2957 |
| `twist_motion` | 0.0679 | 0.1050 | 0.0918 | 0.1250 | 0.0577 | 0.2222 |

## 6. M1.5 Virtual Markers vs M3 Actual Coupled Gel–Film (`LocalPatchRidge 2D C+S`)

| Stage & Physical Substrate | Full-Grid Med NRMSE | Deformed-Region Med NRMSE | Full-Grid P90 NRMSE | 0.05px Noise Full / Def Med |
|---|---|---|---|---|
| M1.5 Gel-Only (24% dilation) | 0.0171 | 0.0708 | 0.0373 | 0.0217 / 0.0720 |
| M1.5 Option A Rigid A1 | 0.0175 | 0.0666 | 0.0312 | 0.0786 / 0.1105 |
| M1.5 Option A Pure-Persp A2 | 0.0341 | 0.1376 | 0.1119 | 0.0799 / 0.1518 |
| M3 Stiff PET (`2.0 GPa`, `1.16%` max dilation) | 0.0290 | 0.1164 | 0.0394 | 2.1129 / 2.5507 |
| M3 Soft Film (`15 MPa`, `z=-2.00 mm`, `12.57%` max dilation) | 0.0182 | 0.0750 | 0.0292 | 0.0876 / 0.1200 |
| **M3 Actual Gel–Film (`15 MPa`, `z=-0.54 mm`, `12.65%` max dilation)** | **0.0302** | **0.1069** | **0.0457** | **0.0694 / 0.1174** |

## 7. Failure Cases, Noise & Stand-off Sensitivity

| Rank | Trajectory (Regime / Step) | GT Peak (mm) | 2D C+S Def NRMSE | 3D C+S Def NRMSE | Peak Amp Err (mm) |
|---|---|---|---|---|---|
| 1 | `m3_test_03_twin_spheres_slide_diag` (slide, step 11) | 0.225 | 0.2692 | 0.1296 | 0.104 |
| 2 | `m3_test_04_ellipsoid_slide_x` (slide, step 11) | 0.257 | 0.2666 | 0.0943 | 0.151 |
| 3 | `m3_test_02_wedge_press` (press, step 11) | 0.152 | 0.2654 | 0.1102 | 0.045 |

- **Noise sweep (`2D C+S` `delta` Full / Def Med NRMSE):** `0.00px: 0.0302/0.1069`, `0.02px: 0.0409/0.1110`, `0.05px: 0.0694/0.1174`, `0.10px: 0.1234/0.1599`, `0.25px: 0.3351/0.3783`
- **Stand-off `T_CS` sweep (`2D C+S` `delta` Def Med, out-of-FOV):** `20mm: 0.1070 (oof=128)`, `30mm: 0.1069 (oof=0)`, `40mm: 0.1077 (oof=0)`

## 8. Diagnostic Figures

![Coupled Film Aperture Motion](figures/m3_fig1_film_aperture_motion.png)
![GT vs Reconstructed Delta Maps](figures/m3_fig2_delta_gt_vs_recon.png)
![3D Surface Displacement](figures/m3_fig3_3d_disp_ux_uy_uz.png)
![Baselines, Regimes, and M1.5 Comparison](figures/m3_fig4_regime_and_baseline_comparison.png)
![Failure Cases](figures/m3_fig5_failure_cases.png)
![Noise and Stand-off Diagnostics](figures/m3_fig6_noise_and_standoff.png)

## 9. Assumptions, Not Tested & Next Milestone (M4)

- **Assumptions & Limitations:** Uncalibrated moduli (`0.1 MPa, nu=0.45` gel, `15 MPa, nu=0.45` film, `mu=0.5`), ideal pinhole projection (`T_CS = 30 mm`), and oracle noise-free/Gaussian aperture boundary localization.
- **Not Tested:** Optical refraction through gel/PMMA (`n ≈ 1.49`), radial distortion, LED lighting/shadows, and aperture edge segmentation from RGB images (**M4–M5**).
- **Recommendation:** All gating checks passed — ready for user review to authorize **M4 — Camera & Refractive Optics** (please supply `.STEP`/`.STL` exports of `Bottom_v3` and `Sensor_Shell_v3_modified` before M4).
