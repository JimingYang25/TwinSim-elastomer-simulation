# DualTac Digital Twin — Simulation and Dataset Development Specification

**Version:** v1 (M1+ readiness revision, 2026-11-26)  
**Simulation stack:** `pyuipc` / `libuipc` + headless Blender Cycles  
**Target hardware:** RTX 5090 Laptop (24 GB VRAM), 64 GB RAM  
**Primary objective:** Generate a physically consistent, single-camera synthetic dataset that supports joint tactile deformation estimation and external-object perception.

---

## 1. Research Objective & Scope

### 1.1 Purpose (B + C)
1. **Training data generation:** Produce physically consistent synthetic visual–tactile datasets to train models deployed on the real DualTac sensor.
2. **Design exploration:** Evaluate sensor geometry and material configurations via simulation.
3. Publishing the simulator itself is **not** currently the primary paper contribution.

### 1.2 Sensor Observation Model
Single internal RGB camera simultaneously observing:
1. Deformation of an elastomer containing a patterned mesh.
2. Small regions of an external object visible through apertures.
3. Appearance changes caused by contact, lighting, focus, refraction, and occlusion.

### 1.3 Three Independent Information Modalities
To support downstream color-aware tactile SLAM, force estimation, and registration without locking into a single regression task, the dataset preserves:

| Modality | Example outputs | Downstream use |
|---|---|---|
| Deformation geometry | 3D Lagrangian displacement, indentation $\delta$, surface normals, curvature | Tactile registration & reconstruction |
| Optical observation | RGB, mesh/aperture mask & IDs, visible object XYZ | Appearance & color-textured surface mapping |
| Mechanical interaction | Contact state, contact force/torque (where solver supports it) | Force estimation & contact gating |

### 1.4 Out of Scope & Calibration Rule
- **Out of scope:** Dual-camera DualTac variant, SLAM implementation, Gaussian Splatting training, reinforcement learning, Isaac Sim integration.
- The simulator **must not** be described as physically calibrated until **M6** passes. Until then, all outputs retain `calibration_status: uncalibrated`.

---

## 2. System Architecture

```text
Object CAD + prescribed motion
               |
               v
        pyuipc / libuipc
    FEM + contact + friction
               |
               v
  Deformed volumetric/surface mesh
     Fixed topology and IDs (NPZ)
               |
          +----+----+
          |         |
          v         v
    Geometry GT   Blender Cycles (headless)
    displacement  physical optics
    normals       one RGB camera
    contact       gel/mesh/refraction
    force/pose    blur/lighting
          |         |
          +----+----+
               |
               v
       Optical GT validation
   Snell ray-trace cross-check
               |
               v
       Synchronized dataset
   RGB + geometry + observability
```

- **Physics-to-renderer invariant:** Every rendered image and its physical ground truth must originate from the exact same deformation state and simulation timestamp.
- **Decoupled exchange:** Physics runs headless and exports fixed-topology NPZ geometry caches; Blender reads NPZ caches via `foreach_set` without depending on a Blender solver add-on in the critical path.

---

## 3. Agent Execution Contract

1. Execute **one milestone only**, then stop for explicit user approval.
2. Inspect actual installed `pyuipc` APIs, configurations, and Blender capabilities. Do not trust online docs or example code without local verification.
3. Use consistent **SI units** (`m`, `kg`, `s`, `Pa`) throughout simulation (`libuipc` does not enforce a global unit system); retain `mm` in human-readable specifications.
4. Every configuration parameter must carry `status: measured | assumed | derived` (plus `numerical` annotation for solver-only knobs such as `dt`, `d_hat`, tolerances). Derived values must document their formula and inputs.
5. Fix random seeds and record dependency versions, GPU driver, source commit, scene configuration, and exact reproduction commands (PowerShell and Linux/WSL2-compatible bash).
6. Never silently discard failed simulations, relax test thresholds, alter contact parameters, or change material properties to obtain a pass.
7. Log commanded and actual object transformations at every timestep.
8. Retain physics failures, optics failures, and label-validation failures in a separate quality-control report (`qc.json`).
9. Report uncertainties rather than inventing measurements.
10. Prefer Linux/WSL2-compatible Python scripts and paths alongside Windows commands.
11. Do not begin a later milestone until the previous milestone is explicitly approved.
12. Do not simulate new physical designs merely to avoid an unresolved real-sensor specification.
13. **Tolerance-based reproducibility:** Do not assume bitwise-identical GPU runs; declare quantitative reproducibility tolerances before execution and report actual deviations.

---

## 4. Physical Design Specification & Coordinate Conventions

### 4.1 Candidate Physical Properties (Starting Hypotheses)
All items below remain **starting hypotheses, not measurements**, until confirmed by CAD or physical measurement. Do **not** infer physical mesh dimensions from synthetic preview images (`synthetic_v1`).

| Property | Initial value / status | Status |
|---|---|---|
| Camera count & type | Single internal USB RGB camera | Confirmed architecture |
| Layer order | Camera → air → acrylic backing (~2 mm) → lower clear silicone (~6.42 mm) → embedded perforated elastomer film (0.08 mm, 0.50 mm below upper surface) → upper clear silicone (0.50 mm) → external object | `user_reported` (film depth confirmed 2026-11-28, §8 item 8; was ~2 mm upper / ~5 mm lower) |
| Mesh placement | Embedded perforated elastomer film (< 0.1 mm thick) 0.50 mm beneath upper contact surface (mid-plane `z = -0.54 mm`); 16×16 equidistant circular apertures (1.5 mm diameter), completely encapsulated in silicone. Note: earlier `aperture_mask.png` (14×14) is a legacy illustration only | `user_reported` (pitch/margin or design randomization TBD before M2). Film depth `0.50 mm` confirmed as baseline (§8 item 8) |
| Aperture fill | Completely encapsulated in clear silicone gel (zero air voids) | `user_reported` (resolves prior M2 aperture-fill blocker) |
| Gel dimensions | **40 × 40 mm** square real sensor gel (`10×10×5 mm` used for M0/M1 solver tests only) | `user_reported` |
| Gel thickness | **~7 mm** total thickness (6.42 mm lower + 0.08 mm film + 0.50 mm upper) | `user_reported` (exact tolerance unmeasured) |
| Aperture diameter & layout | **1.5 mm** diameter, **16 × 16** equidistant square grid (may randomize in design space) | `user_reported` diameter & count; pitch/margin TBD before M2 |
| Mesh thickness | **< 0.1 mm** embedded perforated paper | `user_reported` upper bound (exact thickness & paper grade `unmeasured`) |
| Gel elastic modulus | Unmeasured — blended Shore **0A : 5A ≈ 5:5 (1:1)** silicone gel (blend ratio may vary/randomize across design modifications; M0/M1 test 0.1 MPa) | `user_reported` blend; modulus `unmeasured` (calibrate in M6) |
| Gel Poisson ratio | 0.45 (sensitivity check 0.48–0.499; check tet locking) | `assumed` |
| Mesh material & elastic modulus | Perforated paper (placeholder 10 MPa, ν = 0.40; real paper ~1–5 GPa in-plane) | `user_reported` material; modulus `unmeasured` |
| Optical window / gel backing | Acrylic (PMMA, 亚克力), ~2 mm thickness | `user_reported` (refractive index ~1.49 `assumed` for M4) |
| Friction coefficient | 0.5 | `assumed` |
| Camera resolution & lens | USB calibration `640 × 480`; lens datasheet `2.3MM无畸变-8MP` (`1/2.5"`, `f=2.3 mm`, `F2.5` fixed, `M12×P0.5`, `M.O.D. 0.3 m`, `D:140°/H:118°/V:87°`, TV distortion `-3.25%`, `BFL 3.33 mm`, `TTL 20.35±0.2 mm`) | `user_reported` lens datasheet; check FOV/crop vs `calibration_usb_20261122_181008.json` in M4 |
| Camera intrinsics & distortion | `metadata/calibration_usb_20261122_181008.json` ($f_x=364.62$, $f_y=364.82$, $c_x=335.92$, $c_y=211.43$, radial2) | `measured_candidate` (user confirmed sensor camera file; focus lock at sensor working distance pending) |
| Camera-to-gel distance ($T_{CS}$) | Undefined; candidate range **20–40 mm** from lens to gel bottom | `user_reported` range (`unmeasured`) |
| Lighting | LED frame PCB Rev B (`LED_Frame_38mm_RevB_Gerber.zip`): FR-4 `1.6 mm`, `38.00 × 38.00 mm` outer, `30.00 × 30.00 mm` cutout (`R0.50 mm`, `4.00 mm` border), **16 LEDs (`D1`–`D16`)** | `user_reported` Rev B CAD (unverified optically/electrically per README; placement along optical stack TBD before M4) |
| Housing CAD | `Bottom_v3.SLDPRT`, `Sensor_Shell_v3_modified.SLDPRT` (SolidWorks binaries; STEP/STL exports needed before M2/M4) | `user_reported` |
| Gel support | Bottom bonded/constrained to ~2 mm acrylic backing, sides free | `user_reported` / `assumed` |

### 4.2 Physical Modeling Rules
- The embedded perforated paper and its 16×16 apertures are completely encapsulated in clear silicone gel with zero air voids (`user_reported`).
- Because thin perforated paper (< 0.1 mm, high in-plane modulus ~1–5 GPa) is embedded beneath the contact surface inside thick soft silicone (~7 mm; ~2 mm assumed when this rule was written, 0.50 mm confirmed in §8 item 8), evaluate modeling the paper as a conforming codimensional shell (`NeoHookeanShell` + `DiscreteShellBending`) coupled to the 3D `StableNeoHookean` tet mesh versus ultra-thin 3D tetrahedra before building M2 geometry. If shell elements are used, M2 must demonstrate verified bonded mechanical coupling between the shell and surrounding silicone tetrahedra.
- Bonded gel and mesh may be modeled via a conforming mesh with region-specific material parameters (or stitched interfaces).
- Maintain a fixed physics topology across frames and a bijective mapping from FEM surface vertices to exported optical mesh vertices.
- Never substitute 2D texture warping for 3D mechanical deformation.

### 4.3 Coordinate Systems & Pixel Conventions
- **W (World):** `pyuipc` simulation coordinate frame (SI metres).
- **S (Sensor):** Origin at undeformed outer-surface center, `+Z` pointing outward toward the object.
- **C (Camera):** OpenCV convention (`+X` right, `+Y` down, `+Z` forward).
- **B (Blender Camera):** OpenGL convention (`+X` right, `+Y` up, `-Z` forward), related to **C** by $R_{CB} = \mathrm{diag}(1, -1, -1)$.
- **O (Object):** Object-local CAD frame.
- Store explicit rigid transformations ($T_{WS}, T_{CS}, T_{SO}$) and their inverse conventions in `camera.json` / `pose.json`.
- **Pixel centers:** `calibration_usb_20261122_181008.json` uses OpenCV integer pixel centers $(i, j)$, whereas Cycles samples pixel centers at $(i+0.5, j+0.5)$. Account for this $+0.5$ px offset explicitly, model $f_x \neq f_y$ via pixel aspect ratio, model principal point offset via `shift_x`/`shift_y`, and apply Brown–Conrady distortion post-render via `cv2.remap` (with nearest-neighbor + validity mask for labels).

### 4.4 Deformation Definitions
1. **Eulerian indentation field** evaluated on a fixed sensor-coordinate grid $(x, y)$:
$$
\delta(x,y,t) = z_{\mathrm{rest}}(x,y) - z_{\mathrm{deformed}}(x,y,t)
$$
- $\delta$: indentation in metres (positive inward toward the camera).
- $z_{\mathrm{rest}}$: undeformed surface height in **S** (m).
- $z_{\mathrm{deformed}}$: current surface height in **S** at $(x, y)$ (m).
Flag locations where the deformed surface is multi-valued / folds over.

2. **Lagrangian 3D displacement field** at rest-surface material points $\mathbf{X}$:
$$
\mathbf{u}(\mathbf{X}, t) = \mathbf{x}(\mathbf{X}, t) - \mathbf{X}
$$
- $\mathbf{X}$: rest position of surface vertex/node in **S** (m).
- $\mathbf{x}(\mathbf{X}, t)$: deformed position of the same material point at time $t$ (m).
- $\mathbf{u}$: 3D displacement vector in **S** (m), capturing lateral shear and tangential motion during sliding and twisting.

---

## 5. Revised Milestone Roadmap

### M0 — Environment & API Inventory
- Inspect OS/WSL2, Python, GPU/CUDA driver, `pyuipc` version and installed APIs (constitutions, per-element material attributes, rigid-body motion control, contact tabular, contact/reaction force output, `Scene.default_config()`), Blender version and headless Cycles GPU backend.
- Run official `pyuipc` diagnostics, one minimal deformable-body contact simulation, physics reproducibility check, NPZ→Blender exchange check, headless Cycles render + render reproducibility check, and read-only inventory of existing `segment_gaussian` assets.
- **STOP for approval.**

### M1 — Mechanical Solver Validation
- **Thick-block small-indentation Hertz benchmark** (block thickness $h \gg a$, small $\delta / R$):
$$
F = \frac{4}{3}\frac{E}{1-\nu^2}\sqrt{R}\,\delta^{3/2}, \qquad a = \sqrt{R\,\delta}
$$
  - $F$: normal reaction force (N).
  - $E$: Young's modulus (Pa).
  - $\nu$: Poisson's ratio.
  - $R$: rigid spherical indenter radius (m).
  - $\delta$: indentation depth (m).
  - $a$: contact radius (m).
  - *Intuition:* Force grows nonlinearly ($\delta^{3/2}$) because contact radius grows as $\sqrt{R\delta}$ while mean pressure grows with $\sqrt{\delta/R}$.
- **Thin-layer DualTac-scale validation** (gel-only, press & retract): validate via reaction force $F(\delta)$, contact radius, off-contact surface profile, quasi-static energy ratio ($E_{\mathrm{kin}} / E_{\mathrm{elastic}} \ll 1\%$), mesh refinement convergence, and cross-check against an independent static FEM solver (e.g., FEniCSx / CalculiX) or physical data. *Max indentation under displacement control is NOT an acceptance criterion.*
- **Contact force extraction status:** `ContactSystemFeature.contact_gradient` force extraction is **unvalidated** until M1 explicitly verifies sign, $\Delta t^2$ scaling, summation across all active primitive types (`+N` and `+F`), and constrained-body static equilibrium against analytical Hertz contact.

### M1.5 — Early Virtual-Marker Observability
- Place virtual markers at candidate aperture locations on the gel-only model to screen geometric observability before expensive patterned-mesh FEM meshing.
- **Constraint:** Treated strictly as an early diagnostic; gel-only markers do not capture mechanical stiffening from an embedded mesh, so M1.5 success does not replace M3.

### M2 — Actual Gel–Mesh Structure
- Build measured CAD-grounded gel + embedded perforated paper geometry (`40×40×7 mm` encapsulated silicone + `< 0.1 mm` paper with `16×16 × 1.5 mm` apertures ~2 mm below top).
- Serial two-material tensile bar sanity check (equal cross-section, 5:1 modulus ratio; note equal-$\nu$ small-strain axial ratio is analytically exact; measure away from interface if $\nu$ differs).
- Normal press, lateral sliding, small rotation; track aperture centers & boundaries; verify mechanical coupling/bonding between the embedded paper (shell or thin region) and surrounding silicone tetrahedra, plus mesh refinement convergence.

### M3 — Oracle Geometric Observability
- Reconstruct dense indentation $\delta$ and 3D surface displacement from ground-truth aperture features only (held-out object shapes; evaluated separately for pressing, sliding, twisting; normalized by ground-truth $\max \delta$ over whole grid and contact region).
- **Interpretation rule:** Failure triggers investigation of features, geometry, or priors—not a conclusion that the DualTac sensing principle is unobservable.

### M4 — Camera & Refractive Optics
- Implement OpenCV-matched camera (`calibration_usb_20261122_181008.json` once confirmed), pixel-center offset, pixel aspect, principal point shift, post-render distortion, and dielectric gel/window materials.
- Required tests: (1) pinhole projection vs OpenCV (< 0.5 px), (2) flat-slab refraction vs Snell's law (< 0.5 px), (3) known object behind gel, (4) mixed pixels at mesh boundaries, (5) cross-validation of optical labels against an **independent geometric Snell ray tracer** (standard Blender Z/Position/Normal passes are invalid through refraction; emission-coded passes are accepted only after ray-trace verification). Ambiguous paths → `label = 3`.

### M5 — Coupled Image-Generation Pipeline
- Synchronized pyuipc → NPZ → Blender pipeline (~100 frames: press, slide, roll, twist, non-contact).
- Produce RGB, optical visibility, verified `object_xyz`, aperture IDs, reference frame, and run image-based observability (image → U-Net++/detector → indentation/displacement) vs M3 oracle.

### M6 — Real-Sensor Calibration
- Calibrate mechanical (force–depth, aperture displacement, friction) and optical (intrinsics, focus, DoF, lighting, external object appearance) parameters against physical DualTac trials; evaluate on withheld trials.
- *Note:* Real-data acquisition runs in parallel as soon as hardware is ready.

### M7 — Large-Scale Dataset Generation & Randomization
- Cache validated physics trajectories; render across randomized lighting, blur, exposure, textures, and reflectivity; split strictly by object shape and trajectory.

---

## 6. Dataset Schema & Quality Control

```text
runs/<run_id>/
  config.yaml
  versions.txt
  calibration.json
  camera.json
  mesh_reference.npz
  reference_frame/         # No-contact reference RGB & surface state
  manifest.json
  frames/000000/
    cam_rgb.png
    cam_label.png          # 0: external bg, 1: target object, 2: opaque mesh/obstruction, 3: ambiguous/invalid
    cam_visibility_valid.png
    cam_object_xyz_valid.png
    cam_object_xyz.exr     # Primary 3D visible object point in frame S (NaN if invalid)
    cam_depth.exr          # Camera-frame Z of visible object point (not pinhole-invertible through refraction)
    cam_normal.exr
    cam_aperture_id.png
    cam_holes.json         # Refracted projected aperture centers & contours
    grid_delta.npy
    grid_displacement_u.npy
    grid_contact_proximity.png
    grid_contact_active.png
    force_torque.json      # Measured/solver reaction force & torque (when solver API supports it)
    pose.json              # Commanded vs actual T_WS, T_SO, T_CS
    surface.ply
    metadata.json
  reports/
    physics_validation.json
    optics_validation.json
    dataset_qc.json
```

**QC requirements:** Log total frames, physics failures, optical-label failures, invalid-pixel fraction, mesh inversion/quality metrics, refracted-label cross-check error, pose verification, per-frame physics & render runtimes, trajectory IDs, and `calibration_status`. Never silently drop failed frames.

---

## 7. Milestone Reporting Format

Every milestone report must provide:
1. Exact commands to reproduce (PowerShell & bash).
2. Dependency versions, GPU/driver, commit hash, and resolved configuration.
3. Pass/fail table with pre-declared thresholds and actual measured values.
4. Diagnostic images, curves, or visualizations.
5. Assumptions and unverified parameters.
6. Explicit list of what was not tested.
7. Specific blockers or questions for the user.
8. Recommendation for the next milestone.

---

## 8. Revision Changelog (M2 onward)

Recorded from user responses from **M2 — Actual Gel–Film Structure** onward:

1. **Acrylic base (`~2 mm` PMMA):** Confirmed hard rigid (`user_reported`); cannot deform mechanically in DualTac loading. Modeled as a rigidly fixed bottom plane (`z = -7.0 mm`, `is_fixed = 1` on all bottom nodes) with no deformable PMMA solid body. Optical refraction through PMMA remains scheduled for M4.
2. **Embedded perforated polymer film (replacing "paper"):** Confirmed laser-cut flexible polymer film of unknown grade (`user_reported`; renamed "perforated polymer film" in M2 reports while preserving `paper` YAML/code key prefixes for continuity).
   - Geometry: mid-plane at `z = -2.0 mm` (`[-2 - t/2, -2 + t/2]`), `2.0 mm` silicone above (`z ∈ [-2 + t/2, 0]`), `5.0 mm` silicone below (`z ∈ [-7, -2 - t/2]`).
   - Apertures: `16 × 16` clean laser-cut circles (`1.5 mm` diameter), main pitch `2.1 mm`, design-randomization sweep `{1.9, 2.1, 2.3} mm`.
   - Assumed nominal film properties (`uncalibrated`): thickness `t = 0.08 mm` (`< 0.1 mm` user bound, sweep `{0.05, 0.08, 0.10} mm`), Young's modulus `E = 2.0 GPa` (PET-like, sweep `{0.5, 2.0, 4.0} GPa`), Poisson's ratio `ν = 0.38`, density `1380 kg/m³` (with geometry-level `pyuipc` density set to `1070 kg/m³` gel density because `mass_density` is a per-geometry metadata attribute in `pyuipc 0.0.29`; quasi-static impact negligible).
3. **Side-wall potting & boundary conditions:** Only the upper `2 mm` of the four gel side walls (`z > -2 + t/2`) is free; everything from the film plane downward (`z <= -2 + t/2 + 1e-12` on side walls `x = ±20 mm` or `y = ±20 mm`, and `z <= -7 + 1e-12` bottom face) is cast/potted into the housing shell and fixed. The polymer film is assumed to span the full `40 × 40 mm` footprint so its outer perimeter is clamped.
4. **CAD conversion status:** Verified locally that neither SolidWorks nor `FreeCAD`/`FreeCADCmd` is installed on this host, so `.SLDPRT` files (`Bottom_v3.SLDPRT`, `Sensor_Shell_v3_modified.SLDPRT`) cannot be converted reliably here and are **not** needed for M2. STEP/STL exports from the user remain an **M4 dependency** for housing optical/camera-FOV modeling.
5. **M2 → M3 Decision (2026-11-27):** User approved Option A (conditional M2 approval, authorizing M3 on the coupled gel–film mechanics with M2 Attempt-1 `qc_m2.json` [23/25 PASS, 2 FAIL] preserved untouched and `foldover == 0` strictly enforced across M3).
6. **Elastomeric Film Clarification (2026-11-28):** User clarified the laser-cut perforated polymer film is a highly deformable elastomeric material (`E ≈ 5–30 MPa`, TPU/latex/rubber-like, anchored at the potted `40 × 40 mm` shell wall) rather than stiff `2.0 GPa` PET. Preserved M3 (`2.0 GPa`, `reports/m3/`) untouched as an upper-bound reference and added soft-elastomer M2.5/M3 verification (`E_film = 15.0 MPa`, `ν = 0.45`, `ρ = 1200 kg/m³`, `t = 0.08 mm`, sweep `{5, 15, 30} MPa`) archived in `reports/m3_soft_film/`.
7. **M3 Soft-Film Approval & M4 Optical Stack Confirmation (2026-11-28):** User approved `15.0 MPa` elastomeric film baseline and confirmed M4 optical stack defaults: `2.0 mm` PMMA acrylic backing (`n = 1.49`, `z ∈ [-9.0, -7.0] mm`), `7.0 mm` silicone (`n = 1.41`, `z ∈ [-7.0, 0.0] mm`), `T_CS = 30.0 mm` air gap to PMMA bottom (`z_cam = -39.0 mm`), matte-black opaque perforated elastomeric film (`z ∈ [-2.04, -1.96] mm`), `16` white LEDs from `LED_Frame_38mm_RevB_Gerber.zip` mounted at camera bottom level pointing `+Z`, plus SolidWorks 2026 COM export check for `Bottom_v3.SLDPRT` and `Sensor_Shell_v3_modified.SLDPRT`.
8. **Film Depth `0.50 mm` (`z05`) Baseline & M4 Completion (2026-11-27/28):**
   - **Geometry:** `0.50 mm` upper silicone over the film (`user_reported` in `configs/m3_soft_film_z05.yaml` and `configs/m4_optics_z05.yaml`): film `z ∈ [-0.58, -0.50] mm` (mid-plane `z = -0.54 mm`), `6.42 mm` lower silicone (`z ∈ [-7.00, -0.58] mm`), total gel `7.00 mm`; upper `0.50 mm` of side walls free, lower sides potted. All other parameters identical to the `15 MPa` soft-film baseline (item 7); mesh `92,411` verts / `497,520` tets with `n_up = 3`, `n_low = 6` through-thickness layers.
   - **Results:** M3 (`reports/m3_soft_film_z05/`) PASS — `2D C+S` delta deformed-region median NRMSE `0.1069` (vs `0.0750` at `z = -2.0 mm`), max hole dilation `12.65%`, `foldover = 0`. M4 (`reports/m4_z05/`) PASS — Snell cross-check label agreement `99.983%`, aperture ID agreement `100%`, `object_xyz` median error `0.0102 mm`. The `z = -2.0 mm` runs (`reports/m3_soft_film/`, `reports/m4/`) are preserved unchanged and also PASS.
   - **CAD status:** SolidWorks 2026 COM headless export timed out (90 s, UI/license wait); both M4 runs use `fallback_parametric` `40 × 40 mm` housing + Rev B LED frame geometry. STEP/STL exports of `Bottom_v3` and `Sensor_Shell_v3_modified` remain pending.
   - **Decision (2026-11-28):** User confirmed `0.50 mm` upper gel (`z = -0.54 mm`) matches the physical sensor and is the M5 baseline (`configs/m3_soft_film_z05.yaml`, `configs/m4_optics_z05.yaml`). This supersedes the `z = -2.0 mm` film plane in items 2, 3 and 7; those runs remain as references. §4.1 updated accordingly.
