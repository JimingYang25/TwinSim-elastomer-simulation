"""Stage s202: Thin film membrane coupon test (1-layer vs 2-layer) verifying zero tet locking."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import uipc  # type: ignore
import yaml
from uipc import constitution as C  # type: ignore
from uipc import geometry as G  # type: ignore

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m2_common import precompute_tet_rest, snh_moduli_for_target_versioned


def build_coupon_prism_tet(
    length_x: float,
    width_y: float,
    thick_z: float,
    nx: int,
    ny: int,
    nz: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Structured 2D quad->2 tri extruded by sorted-index 3-tet prism rule (matching M2 film meshing)."""
    xs = np.linspace(0.0, length_x, nx + 1, dtype=np.float64)
    ys = np.linspace(-0.5 * width_y, 0.5 * width_y, ny + 1, dtype=np.float64)
    zs = np.linspace(-0.5 * thick_z, 0.5 * thick_z, nz + 1, dtype=np.float64)

    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    verts_2d = np.stack([gx, gy], axis=-1).reshape(-1, 2)
    nv2d = len(verts_2d)

    def vid2(i: int, j: int) -> int:
        return i * (ny + 1) + j

    tris_2d = []
    for i in range(nx):
        for j in range(ny):
            a, b, c, d = vid2(i, j), vid2(i + 1, j), vid2(i + 1, j + 1), vid2(i, j + 1)
            tris_2d.append([a, b, c])
            tris_2d.append([a, c, d])
    tris_2d_arr = np.sort(np.asarray(tris_2d, dtype=np.int32), axis=1)

    verts = np.empty((len(zs) * nv2d, 3), dtype=np.float64)
    for k, zv in enumerate(zs):
        verts[k * nv2d : (k + 1) * nv2d, :2] = verts_2d
        verts[k * nv2d : (k + 1) * nv2d, 2] = zv

    v0, v1, v2 = tris_2d_arr[:, 0], tris_2d_arr[:, 1], tris_2d_arr[:, 2]
    tets_list = []
    for k in range(nz):
        boff = k * nv2d
        toff = (k + 1) * nv2d
        v0b, v1b, v2b = boff + v0, boff + v1, boff + v2
        v0t, v1t, v2t = toff + v0, toff + v1, toff + v2
        tets_list.append(np.column_stack([v0b, v1b, v2b, v2t]))
        tets_list.append(np.column_stack([v0b, v1b, v1t, v2t]))
        tets_list.append(np.column_stack([v0b, v0t, v1t, v2t]))
    tets = np.vstack(tets_list).astype(np.int32)

    p0 = verts[tets[:, 0]]
    vols = (
        np.linalg.det(np.stack([verts[tets[:, 1]] - p0, verts[tets[:, 2]] - p0, verts[tets[:, 3]] - p0], axis=2))
        / 6.0
    )
    neg = vols < 0.0
    if np.any(neg):
        tets[neg, 2], tets[neg, 3] = tets[neg, 3], tets[neg, 2]
    return verts, tets


def run_coupon(
    nz: int,
    E_film: float,
    nu_film: float,
    rho_film: float,
    thick_m: float,
    mod: dict,
    sol_cfg: dict,
) -> dict:
    Lx, Wy = 0.010, 0.002
    verts, tets = build_coupon_prism_tet(Lx, Wy, thick_m, nx=20, ny=4, nz=nz)
    tet = G.tetmesh(verts, tets)
    G.label_surface(tet)
    C.StableNeoHookean().apply_to(tet, C.ElasticModuli.lame(mod["lam_in"], mod["mu_in"]), rho_film)
    C.SoftPositionConstraint().apply_to(tet, 1.0e8)

    left_mask = verts[:, 0] <= 1e-12
    right_mask = verts[:, 0] >= Lx - 1e-12
    uipc.view(tet.vertices().find("is_fixed"))[left_mask] = 1
    uipc.view(tet.vertices().find("is_constrained"))[right_mask] = 1
    uipc.view(tet.vertices().find("strength_ratio"))[right_mask] = 1.0e8
    right_rest = verts[right_mask].copy()

    dL = 0.002 * Lx  # 0.2% axial strain
    n_pull, n_hold = 20, 10
    sc_cfg = uipc.Scene.default_config()
    sc_cfg["dt"] = float(sol_cfg["dt_s"]["value"])
    sc_cfg["gravity"] = [[0.0], [0.0], [0.0]]
    sc_cfg["contact"]["d_hat"] = float(sol_cfg["d_hat_m"]["value"])
    sc_cfg["newton"]["velocity_tol"] = float(sol_cfg["newton_velocity_tol_m_s"]["value"])
    sc_cfg["newton"]["velocity_tol_relative"] = float(sol_cfg["newton_velocity_tol_relative"]["value"])
    sc_cfg["newton"]["semi_implicit"]["enable"] = int(sol_cfg["newton_semi_implicit_enable"]["value"])
    sc_cfg["linear_system"]["tol_rate"] = float(sol_cfg["linear_tol_rate"]["value"])
    sc_cfg["extras"]["strict_mode"]["enable"] = int(sol_cfg["strict_mode_enable"]["value"])
    scene = uipc.Scene(sc_cfg)
    obj = scene.objects().create("coupon")
    slot, _ = obj.geometries().create(tet)

    def cb(info: uipc.Animation.UpdateInfo) -> None:
        frac = min(int(info.frame()) / float(n_pull), 1.0)
        aim_r = right_rest.copy()
        aim_r[:, 0] += dL * frac
        for gs in info.geo_slots():
            aim_v = uipc.view(gs.geometry().vertices().find("aim_position")).reshape(-1, 3)
            aim_v[right_mask] = aim_r

    scene.animator().insert(obj, cb)
    with tempfile.TemporaryDirectory() as td:
        eng = uipc.Engine("cuda", td)
        w = uipc.World(eng)
        w.init(scene)
        for _ in range(n_pull + n_hold):
            w.advance()
        w.retrieve()
        st = eng.status()
        if hasattr(st, "has_error") and st.has_error():
            raise RuntimeError(f"Engine strict error in s202 nz={nz}")
        pos = uipc.view(slot.geometry().positions()).reshape(-1, 3).copy()

    rd = precompute_tet_rest(verts, tets, rho_film)
    p0 = pos[tets[:, 0]]
    ds = np.stack([pos[tets[:, 1]] - p0, pos[tets[:, 2]] - p0, pos[tets[:, 3]] - p0], axis=2)
    F = ds @ rd["dm_inv"]
    J = np.linalg.det(F)
    f_inv_t = np.swapaxes(np.linalg.inv(F), 1, 2)
    P = mod["mu_s"] * F + ((mod["lam_s"] * (J - 1.0) - mod["mu_s"]) * J)[:, None, None] * f_inv_t
    sigma = (P @ np.swapaxes(F, 1, 2)) / J[:, None, None]

    # Central elements x in [3.5, 6.5] mm away from both clamped ends
    tet_cx = np.mean(verts[tets, 0], axis=1)
    mid = (tet_cx >= 0.0035) & (tet_cx <= 0.0065)
    w_v = rd["v0"][mid]
    w_sum = float(np.sum(w_v))
    eps_xx = float(np.sum(w_v * (F[mid, 0, 0] - 1.0)) / w_sum)
    sig_xx = float(np.sum(w_v * sigma[mid, 0, 0]) / w_sum)
    sig_yy = float(np.sum(w_v * sigma[mid, 1, 1]) / w_sum)
    sig_zz = float(np.sum(w_v * sigma[mid, 2, 2]) / w_sum)
    E_eff = sig_xx / eps_xx
    return {
        "nz_layers": nz,
        "n_verts": int(len(verts)),
        "n_tets": int(len(tets)),
        "eps_xx": eps_xx,
        "sigma_xx_pa": sig_xx,
        "sigma_yy_pa": sig_yy,
        "sigma_zz_pa": sig_zz,
        "sigma_yy_over_sigma_xx": float(sig_yy / sig_xx),
        "E_eff_pa": float(E_eff),
        "E_eff_rel_err": float(abs(E_eff - E_film) / E_film),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    film_cfg = cfg["paper_film"]
    E_film = float(film_cfg["youngs_modulus_pa"]["value"])
    nu_film = float(film_cfg["poisson_ratio"]["value"])
    rho_film = float(film_cfg["density_kg_m3"]["value"])
    thick_m = float(film_cfg["thickness_m"]["value"])
    expected_ver = str(cfg["gel_block"]["snh_compat_pyuipc_version"]["value"])
    mod = snh_moduli_for_target_versioned(E_film, nu_film, expected_version=expected_ver)
    sol_cfg = cfg["physics_solver"]
    th = cfg["thresholds"]

    res_1 = run_coupon(1, E_film, nu_film, rho_film, thick_m, mod, sol_cfg)
    res_2 = run_coupon(2, E_film, nu_film, rho_film, thick_m, mod, sol_cfg)

    tol = float(th["coupon_E_eff_rel_tol"])
    checks = [
        {
            "name": "Film membrane coupon (1-layer) |E_eff / E - 1|",
            "threshold": f"<= {tol*100:.1f}%",
            "actual": f"E_eff={res_1['E_eff_pa']/1e9:.4f} GPa (rel_err={res_1['E_eff_rel_err']*100:.3f}%, sig_yy/sig_xx={res_1['sigma_yy_over_sigma_xx']:.4f})",
            "passed": res_1["E_eff_rel_err"] <= tol,
        },
        {
            "name": "Film membrane coupon (2-layer reference) |E_eff / E - 1|",
            "threshold": f"<= {tol*100:.1f}% (reference)",
            "actual": f"E_eff={res_2['E_eff_pa']/1e9:.4f} GPa (rel_err={res_2['E_eff_rel_err']*100:.3f}%, sig_yy/sig_xx={res_2['sigma_yy_over_sigma_xx']:.4f})",
            "passed": res_2["E_eff_rel_err"] <= tol,
        },
    ]
    passed = checks[0]["passed"]
    payload = {
        "E_target_pa": E_film,
        "nu_target": nu_film,
        "thickness_m": thick_m,
        "one_layer": res_1,
        "two_layer_ref": res_2,
        "checks": checks,
        "passed": passed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"passed": passed, "1layer_rel_err": res_1["E_eff_rel_err"], "2layer_rel_err": res_2["E_eff_rel_err"]}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
