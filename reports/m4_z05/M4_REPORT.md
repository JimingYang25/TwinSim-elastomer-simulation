# DualTac Digital Twin — M4 Camera & Refractive Optics Report

**Overall Status:** PASS  
**Scope:** `camera_and_refractive_optics_soft_film_z05` (`640×480` calibrated USB intrinsics + Brown–Conrady distortion, `2.0 mm` PMMA `n=1.49`, `upper gel 0.50 mm`, `film z=-0.54 mm`, `lower gel 6.42 mm` silicone `n=1.41`, `T_CS=30 mm` air gap, matte-black `15 MPa` perforated elastomer film, 16 Rev-B Gerber white LEDs at `z=-39 mm`, independent Snell ray-tracer cross-check)  
**Calibration Status:** `uncalibrated`  
**CAD Status:** `fallback_parametric` (SolidWorks 2026 COM headless export timed out after 90 s on UI/license wait, so optical cavity uses exact `40×40 mm` housing + `LED_Frame_38mm_RevB_Gerber.zip` geometry)  

## 1. Exact Reproduction Commands

**PowerShell (Windows native, tested):**
```powershell
dualtac_twin\.venv\Scripts\python.exe dualtac_twin\scripts\m4\run_m4.py --config dualtac_twin\configs\m4_optics_z05.yaml --out dualtac_twin\reports\m4_z05 --work dualtac_twin\runs\m4_z05
```

**Bash / WSL2:**
```bash
./dualtac_twin/.venv/bin/python dualtac_twin/scripts/m4/run_m4.py --config dualtac_twin/configs/m4_optics_z05.yaml --out dualtac_twin/reports/m4_z05 --work dualtac_twin/runs/m4_z05
```

## 2. Environment, Dependency Versions & Optical Parameters

- **Python / Solver / Renderer:** `3.12.10`, `pyuipc == 0.0.29`, `opencv == 5.1.0`, `Blender 5.2.5 LTS` (`OPTIX`), GPU `NVIDIA GeForce RTX 5090 Laptop GPU, 616.92, 24463 MiB`, git `unavailable`.
- **Deformed Physics Scene (`s401`):** `m3_test_01_ellipsoid_press` (`15 MPa` soft elastomer film, `min_tet_J = 0.771`, `foldover = 0`, `Fz = 0.657 N`).
- **Camera & Distortion:** `metadata/calibration_usb_20261122_181008.json` (`640×480`, `fx=364.62`, `fy=364.82`, `cx=335.92`, `cy=211.43`, `k1=0.06507`, `k2=-0.07505`, explicit `+0.5 px` Cycles center shift, `32 px` padding + `cv2.remap`).

## 3. Pre-Declared Acceptance Criteria (Pass / Fail Table)

| Check | Threshold | Actual | Result |
|---|---|---|---|
| Test 1 OpenCV pinhole+distortion max err (px) | <= 0.5 | 0.0854 | **PASS** |
| Test 1 OpenCV pinhole+distortion median err (px) | <= 0.15 | 0.0247 | **PASS** |
| Test 2 Flat-slab Snell refraction max err (px) | <= 0.5 | 0.0617 | **PASS** |
| Test 2 Flat-slab Snell refraction median err (px) | <= 0.2 | 0.0274 | **PASS** |
| Test 2 Non-zero refraction shift vs pinhole (max px) | >= 1.0 | 17.17 | **PASS** |
| NPZ -> Blender vertex round-trip max err (m) | <= 1.0e-08 | 9.313e-10 | **PASS** |
| OpenEXR write/read round-trip max err | <= 1.0e-05 | 0.000e+00 | **PASS** |
| Zero out-of-FOV refracted apertures | <= 0 | 0 | **PASS** |
| Snell cross-check label agreement (interior) | >= 99.5% | 99.983% | **PASS** |
| Snell cross-check aperture ID agreement (interior) | >= 99.5% | 100.000% | **PASS** |
| Snell cross-check object_xyz median err (mm) | <= 0.05 | 0.0102 | **PASS** |
| Snell cross-check object_xyz P95 err (mm) | <= 0.2 | 0.0514 | **PASS** |
| Snell cross-check cam_depth median err (mm) | <= 0.05 | 0.0028 | **PASS** |
| Snell cross-check cam_depth P95 err (mm) | <= 0.2 | 0.0391 | **PASS** |
| Snell cross-check normal median err (deg) | <= 1.0 | 0.3523 | **PASS** |
| Snell cross-check normal P95 err (deg) | <= 3.0 | 0.9617 | **PASS** |

## 4. Optical Refraction & Cross-Check Summary

- **Test 1 OpenCV Pinhole + Distortion:** max error = `0.0854 px`, median = `0.0247 px` (`<= 0.50 px`).
- **Test 2 Flat-Slab Snell (`2 mm` PMMA + `7 mm` Silicone):** max error = `0.0617 px`, median = `0.0274 px`; refractive shift up to `17.17 px` vs naive pinhole.
- **Deformed Aperture Projections (`cam_holes.json`):** `256/256` inside FOV (`out_of_fov = 0`), mean refractive shift `9.68 px`, max `18.57 px`.
- **Deformed Contact Cross-Check (`1374` interior object pixels, mixed boundary fraction `4.22%`, TIR pixels `0`):**
  - Label agreement: `99.983%` | Aperture ID agreement: `100.000%`
  - `object_xyz` median / P95 error: `0.0102 / 0.0514 mm`
  - `cam_depth` median / P95 error: `0.0028 / 0.0391 mm`
  - `normal` median / P95 error: `0.3523 / 0.9617 deg`

## 5. Diagnostic Figures

![Pinhole and Flat-Slab Validation](figures/m4_fig1_pinhole_and_slab_validation.png)
![RGB Rest vs Contact](figures/m4_fig2_rgb_rest_vs_contact.png)
![Optical GT Passes](figures/m4_fig3_optical_gt_passes.png)
![Snell Ray-Tracer Cross-Check](figures/m4_fig4_snell_crosscheck.png)
![Refracted vs Pinhole Apertures](figures/m4_fig5_refracted_aperture_shifts.png)
![Optical Stack and LED Layout](figures/m4_fig6_cad_and_stack_geometry.png)

## 6. Assumptions, Not Tested & Next Milestone (M5)

- **Assumptions:** Nominal `n_pmma = 1.49`, `n_gel = 1.41`, white LED spectrum/radiance (`0.08 W` total), matte-black elastomer albedo `(0.03, 0.03, 0.03)`, and parametric `40×40 mm` housing shell.
- **Not Tested:** Full ~100-frame coupled trajectory sequence & RGB image-to-geometry U-Net/detector observability (**M5**), real camera exposure/focus/vignetting calibration (**M6**), and CAD housing mesh export once converted manually in SolidWorks UI.
- **Recommendation:** All M4 optical and Snell cross-check gates passed — ready for user approval to proceed to **M5 — Coupled Image-Generation Pipeline**.
