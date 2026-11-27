# DualTac Digital Twin — M1.5 Early Virtual-Marker Observability Report

**Overall Status:** PASS  
**Conditional Scope:** `homogeneous_gel_only_virtual_markers` (virtual points embedded at `z = -2.0 mm` inside homogeneous `40×40×7 mm` silicone gel without embedded paper stiffness; does **not** replace M2/M3 physical gel–paper validation)  
**Calibration Status:** `uncalibrated`  

## 1. Exact Reproduction Commands

**PowerShell (Windows native, tested):**
```powershell
dualtac_twin\.venv\Scripts\python.exe dualtac_twin\scripts\m1_5\run_m15.py --out dualtac_twin\reports\m1_5 --runs dualtac_twin\runs\m1_5
```

**Bash / WSL2 (portable script interface):**
```bash
./dualtac_twin/.venv/bin/python dualtac_twin/scripts/m1_5/run_m15.py --out dualtac_twin/reports/m1_5 --runs dualtac_twin/runs/m1_5
```

## 2. Version Lock & `pyuipc 0.0.29` Constitutive Compatibility Note

- **Installed binary & lock:** `pyuipc 0.0.29` (released Oct 18, 2026). Official libuipc documentation recorded a Stable Neo-Hookean parameter-conversion fix on Oct 19, 2026; therefore `snh_moduli_for_target_versioned` explicitly asserts `pyuipc == '0.0.29'` and aborts on newer wheels so the inverse mapping $(\mu_{\mathrm{in}} = 0.75\mu_t, \lambda_{\mathrm{in}} = \lambda_t + 0.375\mu_t)$ is never applied blindly.
- **1-tet regression (`s150`):** `E_eff = 100000.00 Pa` (`rel_err = 2.401e-14`), `nu_eff = 0.450000` (`abs_err = 3.447e-14`), `pk1_rel_err = 2.720e-13`.
- **Virtual pattern assumption (`status: assumed_provisional`):** `16×16` circular holes (`1.5 mm` diameter) placed at `z = -2.0 mm` with provisional `2.10 mm` pitch (`3.50 mm` border margin inside `40 mm` gel); hole centers are never sampled directly—all center and shape descriptors are derived from 16 boundary points per aperture (`4,096` total material points).

## 3. Pre-Declared Acceptance Criteria & Physics Health

| Check | Threshold | Actual | Result |
|---|---|---|---|
| pyuipc version lock (0.0.29 pre-Oct-19-2026 SNH mapping) | == 0.0.29 | `0.0.29` | **PASS** |
| SNH regression E_eff (nu=0.45) | rel_err <= 0.005 | `100000.00 Pa (rel_err=2.401e-14)` | **PASS** |
| SNH regression nu_eff | abs_err <= 0.002 | `0.450000 (abs_err=3.447e-14)` | **PASS** |
| NumPy PK1 equilibrium check | <= 1.0e-05 | `2.720e-13` | **PASS** |
| Barycentric aperture embedding rest accuracy | <= 1.0e-12 m | `3.903e-18 m` | **PASS** |
| Trajectory solver health (all 16 train+test runs) | 0 failed/NaN/strict, J>0, poly_gap>0 | `all_healthy=True` | **PASS** |
| Max indenter center tracking lag (all 16 runs) | <= 1.0e-05 m | `4.161e-08 m` | **PASS** |
| Top-surface foldovers across all saved frames | <= 0 | `0` | **PASS** |
| Zero out-of-FOV projected aperture samples (primary 30 mm) | <= 0 | `0` | **PASS** |
| 3D Oracle (Center+Shape) Median Full-Grid NRMSE | <= 0.08 | `0.0139` | **PASS** |
| 3D Oracle (Center+Shape) Median Deformed-Region NRMSE | <= 0.15 | `0.0588` | **PASS** |
| 3D Oracle (Center+Shape) P90 Full-Grid NRMSE | <= 0.15 | `0.0219` | **PASS** |
| Ideal 2D (Center+Shape) Median Full-Grid NRMSE | <= 0.12 | `0.0171` | **PASS** |
| Ideal 2D (Center+Shape) Median Deformed-Region NRMSE | <= 0.22 | `0.0708` | **PASS** |
| Ideal 2D (Center+Shape) P90 Full-Grid NRMSE | <= 0.2 | `0.0373` | **PASS** |

Evaluated on `141` training active frames (`10` trajectories: sphere press/slide, cylinder press/roll, rounded box press) and `86` strictly held-out unseen-geometry test frames (`6` trajectories: oblique ellipsoid, sharp rounded wedge, asymmetric bimodal twin spheres, diagonal rolling sphere, tilted sliding corner cube, and edge sphere).

## 4. Core Observability Comparisons (Held-Out Geometries)

| Model & Observation Set | Full Med NRMSE | Full P90 NRMSE | Full Max NRMSE | Def Med NRMSE | Def P90 NRMSE | Def Max NRMSE | Peak Amp Med (mm) | Peak Loc Med (mm) |
|---|---|---|---|---|---|---|---|---|
| `TPS::3D_center_dz` | 0.0445 | 0.0759 | 0.0772 | 0.2005 | 0.2468 | 0.3883 | 0.420 | 1.00 |
| `TPS::2D_area_perspective` | 0.2461 | 0.3731 | 0.3848 | 0.9843 | 1.1640 | 1.6827 | 2.100 | 1.00 |
| `GlobalRidge::3D_center` | 0.0625 | 0.3140 | 0.3701 | 0.2314 | 0.4157 | 0.6624 | 0.264 | 1.41 |
| `GlobalRidge::3D_center_plus_shape` | 0.0357 | 0.9540 | 1.3052 | 0.1354 | 0.4492 | 0.6975 | 0.088 | 1.41 |
| `GlobalRidge::2D_center` | 0.0487 | 0.1458 | 0.1753 | 0.1821 | 0.4472 | 0.6978 | 0.110 | 1.41 |
| `GlobalRidge::2D_center_plus_shape` | 0.0389 | 0.3504 | 0.4762 | 0.1445 | 0.3977 | 0.6467 | 0.098 | 1.00 |
| `LocalPatchRidge::3D_center` | 0.0180 | 0.0267 | 0.0310 | 0.0735 | 0.1174 | 0.1868 | 0.061 | 1.00 |
| `LocalPatchRidge::3D_center_plus_shape` | 0.0139 | 0.0219 | 0.0238 | 0.0588 | 0.0891 | 0.1384 | 0.051 | 1.00 |
| `LocalPatchRidge::2D_center` | 0.0196 | 0.0424 | 0.0477 | 0.0740 | 0.1962 | 0.2355 | 0.069 | 1.00 |
| `LocalPatchRidge::2D_center_plus_shape` | 0.0171 | 0.0373 | 0.0412 | 0.0708 | 0.1782 | 0.2562 | 0.050 | 1.00 |

**Scientific Takeaways (Gel-Only Screening):**
- **3D Oracle vs 2D Monocular Projection (`LocalPatchRidge` Center+Shape):** Full-grid median NRMSE `0.0139` (3D) vs `0.0171` (2D pinhole at `T_CS = 30 mm`); deformed-region median `0.0588` (3D) vs `0.0708` (2D).
- **Center-Only vs Center+Shape:** Adding hole area, perimeter/normal & covariance shape cues changes Full-Grid median NRMSE from `0.0180` -> `0.0139` (3D) and from `0.0196` -> `0.0171` (2D), and Deformed-Region median NRMSE from `0.0740` -> `0.0708` (2D).
- **Per-Trajectory Held-Out Breakdown (`LocalPatchRidge` Deformed Median NRMSE):**

| Test Trajectory | Shape / Mode | 3D Center | 3D C+S | 2D Center | 2D C+S | Peak GT Max (mm) |
|---|---|---|---|---|---|---|
| `test_01_ellipsoid_asym_press` | ellipsoid (press) | 0.0567 | 0.0512 | 0.0581 | 0.0526 | 1.325 |
| `test_02_wedge_ridge_press` | rounded_wedge (press) | 0.0726 | 0.0593 | 0.0732 | 0.0724 | 1.275 |
| `test_03_double_bump_asym_press` | twin_spheres (press) | 0.0696 | 0.0567 | 0.0687 | 0.0589 | 1.219 |
| `test_04_sphere_r7p5_roll_diag` | sphere (roll) | 0.0394 | 0.0385 | 0.0411 | 0.0367 | 1.018 |
| `test_05_tilted_cube_corner_slide` | superellipsoid_box (slide) | 0.0891 | 0.0787 | 0.0855 | 0.0745 | 1.194 |
| `test_06_sphere_r3_edge_press` | sphere (press) | 0.0898 | 0.0473 | 0.1989 | 0.1836 | 1.145 |

## 5. Held-Out Failure Cases (At Least 3 Distinct Regimes)

| Rank | Trajectory (Step) | GT Peak (mm) | 2D C+S Def NRMSE | 3D C+S Def NRMSE | Peak Amp Err 2D (mm) | Physical Diagnosis |
|---|---|---|---|---|---|---|
| 1 | `test_06_sphere_r3_edge_press` (step 11) | 0.162 | 0.2562 | 0.1255 | 0.005 | Boundary truncation of 5x5 aperture stencil near +12.5,+10.5 mm array margin |
| 2 | `test_03_double_bump_asym_press` (step 11) | 0.207 | 0.1520 | 0.1384 | 0.068 | Bimodal indentation saddle attenuated across 2 mm gel depth & 2.1 mm aperture pitch |
| 3 | `test_04_sphere_r7p5_roll_diag` (step 9) | 0.186 | 0.1292 | 0.1040 | 0.042 | 2D perspective/shape ambiguity (2D def NRMSE=0.129 vs 3D=0.104, peak=0.19 mm) |

## 6. Sensitivity Diagnostics (Non-Gating)

- **Camera stand-off (`T_CS = 20 / 30 / 40 mm`):** Full-grid median NRMSE for `2D_center_plus_shape` is `20 mm: 0.0172` (out_of_fov=266 boundary samples clipped at sensor edge), `30 mm: 0.0171` (out_of_fov=0), `40 mm: 0.0171` (out_of_fov=0).
- **Boundary localization noise (`2D_center_plus_shape` full median NRMSE):** `0.00px: 0.0171`, `0.05px: 0.0216`, `0.10px: 0.0403`, `0.25px: 0.1784`.

## 7. Diagnostic Figures

![Virtual Marker Motion](figures/m15_fig1_virtual_markers_motion.png)

![GT vs Reconstructed Maps](figures/m15_fig2_gt_vs_recon_maps.png)

![Observability Comparison](figures/m15_fig3_observability_comparison.png)

![Failure Cases](figures/m15_fig4_failure_cases.png)

![Sensitivity Diagnostics](figures/m15_fig5_camera_standoff_and_noise.png)

## 8. Limitations & Next Milestone (M2)

- **Strict scope caveat:** M1.5 evaluates virtual apertures inside a homogeneous `0.1 MPa` gel-only layer under ideal pinhole projection. It omits in-plane inextensibility of embedded `< 0.1 mm` perforated paper (which converts vertical indentation into lateral aperture contraction/expansion differently than unconstrained gel — critical to model physically in M2/M3!), acrylic window refraction, radial lens distortion, lighting shadows, and partial external-object visibility.
- **Next milestone (requires explicit approval):** **M2 — Actual Gel–Mesh Structure** (coupled perforated paper + silicone FEM, 5:1 serial tensile sanity check, CAD-verified pitch/margin/housing placement).
