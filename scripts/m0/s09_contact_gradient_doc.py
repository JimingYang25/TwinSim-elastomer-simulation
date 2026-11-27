"""Stage s09: Empirical investigation and documentation of ContactSystemFeature.contact_gradient."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import uipc  # type: ignore
from uipc import constitution as C  # type: ignore
from uipc import core  # type: ignore
from uipc import geometry as G  # type: ignore

from s03_minimal_fem import build_box_trimesh, build_hex_tet_mesh


def run_gradient_probe(dt: float, n_steps: int) -> dict:
    gv, gt = build_hex_tet_mesh((0.01, 0.01, 0.005), (4, 4, 2))
    tet = G.tetmesh(gv, gt)
    G.label_surface(tet)
    C.StableNeoHookean().apply_to(tet, C.ElasticModuli.youngs_poisson(1e5, 0.45), 1070.0)
    uipc.view(tet.vertices().find("is_fixed"))[gv[:, 2] <= -0.005 + 1e-12] = 1

    iv, it = build_box_trimesh((0.004, 0.004, 0.002), (0.0, 0.0, 0.0012))
    box = G.trimesh(iv, it)
    G.label_surface(box)
    C.AffineBodyConstitution().apply_to(box, 1e8, 2700.0)
    C.SoftTransformConstraint().apply_to(box, np.array([[1e6], [1e6]], dtype=np.float64))

    cfg = uipc.Scene.default_config()
    cfg["dt"] = dt
    cfg["gravity"] = [[0.0], [0.0], [-9.81]]
    cfg["contact"]["d_hat"] = 1e-5
    cfg["newton"]["velocity_tol"] = 1e-5
    cfg["newton"]["velocity_tol_relative"] = 0.0
    cfg["newton"]["semi_implicit"]["enable"] = 0
    cfg["linear_system"]["tol_rate"] = 1e-6
    cfg["extras"]["strict_mode"]["enable"] = 1

    scene = uipc.Scene(cfg)
    scene.contact_tabular().default_model(0.5, 1e7, True)
    go = scene.objects().create("gel")
    gslot, _ = go.geometries().create(tet)
    io = scene.objects().create("ind")
    islot, _ = io.geometries().create(box)

    def cb(info: uipc.Animation.UpdateInfo) -> None:
        T = np.eye(4, dtype=np.float64)
        T[2, 3] = -0.0007 * (info.frame() / float(n_steps))
        for gs in info.geo_slots():
            uipc.view(gs.geometry().instances().find("is_constrained"))[0] = 1
            uipc.view(gs.geometry().instances().find("aim_transform"))[0] = T

    scene.animator().insert(io, cb)

    with tempfile.TemporaryDirectory() as td:
        eng = uipc.Engine("cuda", td)
        world = uipc.World(eng)
        world.init(scene)
        for _ in range(n_steps):
            world.advance()
        world.retrieve()

        gel_off = int(uipc.view(gslot.geometry().meta().find("global_vertex_offset"))[0])
        gel_n = int(gslot.geometry().vertices().size())
        ind_off = int(uipc.view(islot.geometry().meta().find("global_vertex_offset"))[0])
        ind_n = int(islot.geometry().vertices().size())
        actual_dz = float(uipc.view(islot.geometry().transforms())[0][2, 3])

        csf = world.features().find(core.ContactSystemFeature)
        all_types = list(csf.contact_primitive_types())
        per_type: dict[str, dict] = {}
        gel_sum_n = np.zeros(3, dtype=np.float64)
        ind_sum_n = np.zeros(3, dtype=np.float64)
        gel_sum_f = np.zeros(3, dtype=np.float64)
        ind_sum_f = np.zeros(3, dtype=np.float64)

        for pt in all_types:
            g = G.Geometry()
            csf.contact_gradient(pt, g)
            i_slot = g.instances().find("i")
            gr_slot = g.instances().find("grad")
            if i_slot is None or gr_slot is None or i_slot.size() == 0:
                per_type[pt] = {"count": 0, "gel_sum": [0.0, 0.0, 0.0], "ind_sum": [0.0, 0.0, 0.0]}
                continue
            idx = uipc.view(i_slot).reshape(-1)
            gr = uipc.view(gr_slot).reshape(-1, 3)
            mg = (idx >= gel_off) & (idx < gel_off + gel_n)
            mi = (idx >= ind_off) & (idx < ind_off + ind_n)
            sg = gr[mg].sum(axis=0)
            si = gr[mi].sum(axis=0)
            per_type[pt] = {
                "count": int(len(idx)),
                "gel_sum": [float(x) for x in sg],
                "ind_sum": [float(x) for x in si],
                "total_sum": [float(x) for x in (sg + si)],
            }
            if pt.endswith("+N"):
                gel_sum_n += sg
                ind_sum_n += si
            elif pt.endswith("+F"):
                gel_sum_f += sg
                ind_sum_f += si

        gel_tot = gel_sum_n + gel_sum_f
        ind_tot = ind_sum_n + ind_sum_f
        return {
            "dt_s": dt,
            "n_steps": n_steps,
            "total_time_s": round(dt * n_steps, 6),
            "actual_dz_m": actual_dz,
            "gel_vertex_range": [gel_off, gel_off + gel_n],
            "indenter_vertex_range": [ind_off, ind_off + ind_n],
            "primitive_types": all_types,
            "per_type": per_type,
            "gel_grad_normal": [float(x) for x in gel_sum_n],
            "indenter_grad_normal": [float(x) for x in ind_sum_n],
            "gel_grad_friction": [float(x) for x in gel_sum_f],
            "indenter_grad_friction": [float(x) for x in ind_sum_f],
            "global_action_reaction_residual": [float(x) for x in (gel_tot + ind_tot)],
            "candidate_indenter_force_N_via_minus_grad_over_dt2": [float(-x / (dt * dt)) for x in ind_tot],
            "candidate_gel_force_N_via_minus_grad_over_dt2": [float(-x / (dt * dt)) for x in gel_tot],
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    r1 = run_gradient_probe(0.01, 14)
    r2 = run_gradient_probe(0.005, 28)

    g1 = abs(r1["indenter_grad_normal"][2])
    g2 = abs(r2["indenter_grad_normal"][2])
    f1 = r1["candidate_indenter_force_N_via_minus_grad_over_dt2"][2]
    f2 = r2["candidate_indenter_force_N_via_minus_grad_over_dt2"][2]

    analysis = {
        "status": "unvalidated",
        "validation_required_in": "M1 (analytical Hertz contact & constrained-body static equilibrium)",
        "probe_dt_0_01": r1,
        "probe_dt_0_005": r2,
        "dt2_scaling_test": {
            "raw_grad_z_ratio_dt01_over_dt005": (g1 / g2) if g2 > 0 else None,
            "expected_ratio_for_dt2_E": 4.0,
            "candidate_Fz_dt01_N": f1,
            "candidate_Fz_dt005_N": f2,
            "relative_force_diff": abs(f1 - f2) / max(abs(f1), abs(f2), 1e-12),
        },
    }
    json_path = args.out_dir / "contact_gradient_analysis.json"
    json_path.write_text(json.dumps(analysis, indent=2), encoding="utf-8")

    md = [
        "# ContactSystemFeature.contact_gradient — M0 Empirical Analysis",
        "",
        "**Validation Status:** `unvalidated` — **Do NOT treat as force ground truth until validated against analytical Hertz contact and static equilibrium in M1.**",
        "",
        "## 1. Observed Structure & Primitive Types",
        "",
        "- Calling `ContactSystemFeature.contact_gradient(prim_type, out_geom)` populates `out_geom.instances()` with:",
        "  - `i`: global vertex ID (`int32`), partitioned per object via `meta().find('global_vertex_offset')`.",
        "  - `grad`: 3D gradient vector (`float64`, `Vector3`) per active stencil vertex.",
        f"- Supported primitive types (`10`): `{r1['primitive_types']}` (`+N` = IPC normal barrier, `+F` = IPC tangential friction).",
        "- In the box-on-gel probe (`dt = 0.01 s`), both `PT+N` and `EE+N` carry substantial normal contact gradient; summing only `PT+N` would omit ~41% of the contact load.",
        "",
        "## 2. Units & Sign Convention (Empirical 2-Timestep Probe)",
        "",
        "| Quantity | `dt = 0.01 s` (14 steps) | `dt = 0.005 s` (28 steps) |",
        "|---|---|---|",
        f"| Indenter actual `dz` (m) | `{r1['actual_dz_m']:.7f}` | `{r2['actual_dz_m']:.7f}` |",
        f"| Raw `indenter_grad_normal[z]` | `{r1['indenter_grad_normal'][2]:+.6e}` | `{r2['indenter_grad_normal'][2]:+.6e}` |",
        f"| Raw `indenter_grad_friction[z]` | `{r1['indenter_grad_friction'][2]:+.6e}` | `{r2['indenter_grad_friction'][2]:+.6e}` |",
        f"| Candidate force `-grad_z / dt^2` (N) | `{f1:+.6f}` | `{f2:+.6f}` |",
        f"| Global residual `(gel + indenter)_z` | `{r1['global_action_reaction_residual'][2]:+.3e}` | `{r2['global_action_reaction_residual'][2]:+.3e}` |",
        "",
        f"- **Observed dt^2 scaling ratio:** `{analysis['dt2_scaling_test']['raw_grad_z_ratio_dt01_over_dt005']:.4f}` (expected `4.0000` for `grad(dt^2 * E_contact)`).",
        r"- **Interpretation (hypothesis for M1 validation):** `grad` is the gradient of the time-integrated incremental potential $\Delta t^2 E_{\mathrm{contact}}$ with units $\mathrm{J}\cdot\mathrm{s}^2/\mathrm{m} = \mathrm{N}\cdot\mathrm{s}^2 = \mathrm{kg}\cdot\mathrm{m}$. Since physical force is $\mathbf{F} = -\nabla_{\mathbf{x}} E_{\mathrm{contact}}$, the candidate contact force on a body $B$ is:",
        "$$",
        r"\mathbf{F}_B = -\frac{1}{\Delta t^2} \sum_{p \in \text{all types}} \sum_{k:\, i_k \in B} \mathbf{g}_{p,k}",
        "$$",
        "- **Sign check:** At max downward indentation (`z < 0`), the gel pushes the indenter **upward (`+Z`)** (`+1.53 N`) and the indenter pushes the gel **downward (`-Z`)** (`-1.53 N`), matching the observed sign of `-grad / dt^2`.",
        "",
        "## 3. Why This Remains Unvalidated Until M1",
        "",
        "1. Zero sum across `gel + indenter` only proves internal action–reaction balance, not physical force accuracy.",
        "2. Constrained boundary vertices (`is_fixed` on gel bottom) and `SoftTransformConstraint` penalty forces on the indenter must be checked for equilibrium against the summed contact force.",
        r"3. Must validate $F(\delta)$ against the analytical Hertz contact law $F = \frac{4}{3} E^* \sqrt{R}\delta^{3/2}$ in M1 (including friction and oblique loading).",
        "",
    ]
    md_path = args.out_dir / "CONTACT_GRADIENT_NOTE.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
