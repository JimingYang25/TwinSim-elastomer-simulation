"""Stage s203: Build coarse/medium/fine conforming O-grid meshes, verify topology & quality, save NPZ + figure."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib  # type: ignore
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # type: ignore
from matplotlib.collections import PolyCollection  # type: ignore
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m2_common import REGION_FILM, build_gel_film_mesh, compute_mesh_quality


def save_2d_mesh_figure(mesh: dict, fig_path: Path, pitch_mm: float) -> None:
    verts = mesh["verts_2d"] * 1e3
    tris = mesh["tris_2d"]
    reg = mesh["reg_2d"]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.2))
    colors = np.where(reg == REGION_FILM, "#2b6cb0", "#f6ad55")

    for ax, lims, lw, title in [
        (axes[0], (-20.2, 20.2), 0.15, "Full 40 x 40 mm Conforming 2D O-Grid (Medium)"),
        (axes[1], (-2.2 * pitch_mm, 2.2 * pitch_mm), 0.45, "Zoom on Central 4 x 4 Cells (FILM=blue, HOLE/GEL=orange)"),
    ]:
        poly_verts = verts[tris]
        pc = PolyCollection(poly_verts, facecolors=colors, edgecolors="#1a202c", linewidths=lw, alpha=0.88)
        ax.add_collection(pc)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal")
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.set_title(title)

    fig.suptitle("M2 Conforming Layered O-Grid 2D Base Mesh", fontsize=13)
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--runs-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fig-dir", required=True, type=Path)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    size_m = tuple(float(x) for x in cfg["gel_block"]["size_m"]["value"])
    film_cfg = cfg["paper_film"]
    plane_z = float(film_cfg["plane_z_m"]["value"])
    thickness = float(film_cfg["thickness_m"]["value"])
    grid_count = tuple(int(x) for x in film_cfg["grid_count"]["value"])
    pitch = float(film_cfg["pitch_m"]["value"])
    diam = float(film_cfg["aperture_diameter_m"]["value"])

    mesh_dir = args.runs_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, dict] = {}
    all_passed = True
    checks = []

    for level in ("coarse", "medium", "fine"):
        mp = cfg["meshes"][level]
        mesh = build_gel_film_mesh(
            size_m=size_m,
            plane_z_m=plane_z,
            thickness_m=thickness,
            grid_count=grid_count,
            pitch_m=pitch,
            aperture_diameter_m=diam,
            mesh_params=mp,
        )
        qual = compute_mesh_quality(mesh["verts"], mesh["tets"], mesh["tet_region"])
        qual.update(mesh["mesh_2d_checks"])
        npz_path = mesh_dir / f"mesh_{level}.npz"
        np.savez(
            npz_path,
            verts=mesh["verts"],
            tets=mesh["tets"],
            tet_region=mesh["tet_region"],
            top_tris=mesh["top_tris"],
            fixed_mask=mesh["fixed_mask"],
            hole_nodes_bot=mesh["hole_nodes_bot"],
            hole_nodes_top=mesh["hole_nodes_top"],
            top_vert_mask=mesh["top_vert_mask"],
            zs=mesh["zs"],
            verts_2d=mesh["verts_2d"],
            tris_2d=mesh["tris_2d"],
            reg_2d=mesh["reg_2d"],
        )
        qual["npz_path"] = str(npz_path)
        summary[level] = qual

        if level == "medium":
            save_2d_mesh_figure(mesh, args.fig_dir / "m2_fig1_mesh_ogrid_2d.png", pitch * 1e3)

        ok_level = (
            qual["duplicate_verts"] == 0
            and qual["interior_hanging_edges"] == 0
            and abs(qual["total_area_m2"] - size_m[0] * size_m[1]) <= 1e-9
            and qual["min_tet_vol_m3"] > 0.0
        )
        all_passed = all_passed and ok_level
        checks.append(
            {
                "name": f"Conforming mesh QC ({level})",
                "threshold": "dup=0, hang=0, area=1.6e-3, min_vol>0",
                "actual": f"verts={qual['n_verts']}, tets={qual['n_tets']}, film_tets={qual['n_film_tets']}, min_vol={qual['min_tet_vol_m3']:.3e}, max_ar={qual['max_aspect_ratio']:.2f}, min_dih={qual['min_dihedral_deg']:.2f}deg",
                "passed": ok_level,
            }
        )
        print(
            f"[s203:{level}] verts={qual['n_verts']:,} tets={qual['n_tets']:,} (film={qual['n_film_tets']:,}) "
            f"min_vol={qual['min_tet_vol_m3']:.3e} max_AR={qual['max_aspect_ratio']:.2f} min_dih={qual['min_dihedral_deg']:.2f}deg",
            flush=True,
        )

    payload = {"meshes": summary, "checks": checks, "passed": all_passed}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
