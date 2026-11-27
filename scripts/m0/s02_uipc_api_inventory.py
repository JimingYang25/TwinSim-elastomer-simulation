"""Stage s02: Introspect installed pyuipc package APIs without trusting external docs."""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import pkgutil
import re
from pathlib import Path
from typing import Any


def safe_repr(val: Any) -> Any:
    if isinstance(val, (str, int, float, bool)) or val is None:
        return val
    if isinstance(val, (list, tuple)):
        return [safe_repr(v) for v in val]
    if isinstance(val, dict):
        return {str(k): safe_repr(v) for k, v in val.items()}
    return repr(val)


def public_attrs(obj: Any) -> list[str]:
    return sorted(a for a in dir(obj) if not a.startswith("_"))


def probe_call_signatures(obj: Any, names: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in names:
        attr = getattr(obj, name, None)
        if attr is None:
            continue
        try:
            doc = inspect.getdoc(attr) or ""
            first_lines = " | ".join(doc.splitlines()[:4])
            try:
                sig = str(inspect.signature(attr))
            except Exception:
                sig = ""
            out[name] = f"{sig} :: {first_lines}".strip(" :")
        except Exception as exc:
            out[name] = f"<error: {exc}>"
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", required=True, type=Path)
    parser.add_argument("--md-out", required=True, type=Path)
    args = parser.parse_args()

    import uipc  # type: ignore

    pkg_dir = Path(uipc.__file__).resolve().parent
    all_files = sorted(str(p.relative_to(pkg_dir)) for p in pkg_dir.rglob("*") if p.is_file())
    submodules = sorted(m.name for m in pkgutil.walk_packages(uipc.__path__, prefix="uipc."))

    top_attrs = public_attrs(uipc)
    imported_mods: dict[str, list[str]] = {}
    for mod_name in ["uipc"] + submodules:
        try:
            mod = importlib.import_module(mod_name)
            imported_mods[mod_name] = public_attrs(mod)
        except Exception as exc:
            imported_mods[mod_name] = [f"<import_error: {exc}>"]

    # Scene.default_config()
    default_config = None
    scene_attrs: list[str] = []
    if hasattr(uipc, "Scene"):
        scene_attrs = public_attrs(uipc.Scene)
        if hasattr(uipc.Scene, "default_config"):
            try:
                default_config = safe_repr(uipc.Scene.default_config())
            except Exception as exc:
                default_config = f"<error: {exc}>"

    # Constitutions
    const_mod = getattr(uipc, "constitution", None)
    const_attrs = public_attrs(const_mod) if const_mod else []
    const_sigs = probe_call_signatures(const_mod, const_attrs) if const_mod else {}

    # Geometry & tet mesh attribute inspection
    geom_mod = getattr(uipc, "geometry", None)
    geom_attrs = public_attrs(geom_mod) if geom_mod else []
    geom_sigs = probe_call_signatures(geom_mod, geom_attrs) if geom_mod else {}

    # Search for force/contact/gradient/energy/feature/constraint symbols across all submodules
    keywords = re.compile(
        r"(contact|force|gradient|energy|feature|constraint|animator|fixed|is_fixed|is_constrained|stitch|apply_to|backend|engine|world|tet|surface|tetrahedral)",
        re.IGNORECASE,
    )
    keyword_hits: dict[str, list[str]] = {}
    for mod_name, attrs in imported_mods.items():
        hits = [a for a in attrs if keywords.search(a)]
        if hits:
            keyword_hits[mod_name] = hits

    # Test tet mesh creation & apply_to attributes if geometry.tetmesh / StableNeoHookean exist
    tet_probe: dict[str, Any] = {}
    try:
        import numpy as np

        verts = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        tets = np.array([[0, 1, 2, 3]], dtype=np.int32)
        if hasattr(geom_mod, "tetmesh"):
            mesh = geom_mod.tetmesh(verts, tets)
            tet_probe["tetmesh_attrs"] = public_attrs(mesh)
            if const_mod and hasattr(const_mod, "StableNeoHookean"):
                snh = const_mod.StableNeoHookean(kappa=1e5, mu=3e4) if False else None
                try:
                    snh = const_mod.StableNeoHookean()
                except Exception:
                    try:
                        snh = const_mod.StableNeoHookean(1e5, 3e4)
                    except Exception as exc:
                        tet_probe["snh_init_error"] = repr(exc)
                if snh is not None:
                    tet_probe["snh_attrs"] = public_attrs(snh)
                    snh.apply_to(mesh)
                    # Inspect attributes collections on mesh
                    attr_info: dict[str, Any] = {}
                    for slot in ["vertices", "edges", "triangles", "tetrahedra", "instances", "meta"]:
                        if hasattr(mesh, slot):
                            sub = getattr(mesh, slot)()
                            sub_attrs = public_attrs(sub)
                            names_list = []
                            if hasattr(sub, "names"):
                                try:
                                    names_list = list(sub.names())
                                except Exception:
                                    pass
                            elif hasattr(sub, "attribute_names"):
                                try:
                                    names_list = list(sub.attribute_names())
                                except Exception:
                                    pass
                            attr_info[slot] = {"methods": sub_attrs, "names": names_list}
                            if "find" in sub_attrs:
                                probed_found = {}
                                for candidate in [
                                    "mu", "lambda", "lam", "kappa", "youngs_modulus", "poisson_ratio",
                                    "density", "mass_density", "is_fixed", "is_constrained",
                                    "aim_transform", "constitution_uid", "thickness",
                                ]:
                                    try:
                                        res = sub.find(candidate)
                                        if res is not None:
                                            probed_found[candidate] = {
                                                "type": type(res).__name__,
                                                "view_writable": hasattr(res, "view") or hasattr(res, "numpy"),
                                            }
                                    except Exception:
                                        pass
                                attr_info[slot]["found_candidates"] = probed_found
                    tet_probe["mesh_attribute_slots"] = attr_info
    except Exception as exc:
        tet_probe["error"] = repr(exc)

    # Check contact tabular & scene / world / engine details
    scene_probe: dict[str, Any] = {}
    try:
        scene = uipc.Scene()
        scene_probe["scene_instance_attrs"] = public_attrs(scene)
        if hasattr(scene, "contact_tabular"):
            ct = scene.contact_tabular()
            scene_probe["contact_tabular_attrs"] = public_attrs(ct)
            scene_probe["contact_tabular_sigs"] = probe_call_signatures(ct, public_attrs(ct))
        if hasattr(scene, "animator"):
            anim = scene.animator()
            scene_probe["animator_attrs"] = public_attrs(anim)
            scene_probe["animator_sigs"] = probe_call_signatures(anim, public_attrs(anim))
        if hasattr(scene, "constitution_tabular"):
            cst = scene.constitution_tabular()
            scene_probe["constitution_tabular_attrs"] = public_attrs(cst)
        if hasattr(scene, "objects"):
            objs = scene.objects()
            scene_probe["objects_attrs"] = public_attrs(objs)
    except Exception as exc:
        scene_probe["error"] = repr(exc)

    # Engine & World probe
    engine_probe: dict[str, Any] = {}
    if hasattr(uipc, "Engine"):
        engine_probe["Engine_doc"] = inspect.getdoc(uipc.Engine) or ""
        engine_probe["Engine_attrs"] = public_attrs(uipc.Engine)
    if hasattr(uipc, "World"):
        engine_probe["World_attrs"] = public_attrs(uipc.World)
        engine_probe["World_sigs"] = probe_call_signatures(uipc.World, public_attrs(uipc.World))

    # Check if blender integration or examples are bundled in wheel
    bundled_blender = [f for f in all_files if "blender" in f.lower() or "example" in f.lower()]

    # Build verification checklist
    def has_any(mod: dict, names: list[str]) -> bool:
        return any(n in mod for n in names)

    checks = {
        "uipc_version": {
            "status": "verified" if hasattr(uipc, "__version__") else "partial",
            "value": getattr(uipc, "__version__", "no __version__ attr"),
        },
        "cuda_engine": {
            "status": "verified" if hasattr(uipc, "Engine") else "not found",
            "evidence": "uipc.Engine",
        },
        "constitutions_fem": {
            "status": "verified" if "StableNeoHookean" in const_attrs else "not found",
            "evidence": const_attrs,
        },
        "affine_body": {
            "status": "verified" if "AffineBodyConstitution" in const_attrs else "not found",
            "evidence": [c for c in const_attrs if "Affine" in c or "Rigid" in c],
        },
        "constraints_soft_or_stitch": {
            "status": "verified"
            if any("Constraint" in c or "Stitch" in c for c in const_attrs)
            else "not found",
            "evidence": [c for c in const_attrs if "Constraint" in c or "Stitch" in c],
        },
        "per_element_material_attrs": {
            "status": "verified"
            if tet_probe.get("mesh_attribute_slots", {})
            .get("tetrahedra", {})
            .get("found_candidates")
            else "partial",
            "evidence": tet_probe.get("mesh_attribute_slots", {}).get("tetrahedra", {}),
        },
        "animator_motion_control": {
            "status": "verified" if "animator_attrs" in scene_probe else "not found",
            "evidence": scene_probe.get("animator_sigs", {}),
        },
        "fixed_vertex_attr": {
            "status": "verified"
            if any(
                "is_fixed" in tet_probe.get("mesh_attribute_slots", {}).get(s, {}).get("found_candidates", {})
                or "is_constrained" in tet_probe.get("mesh_attribute_slots", {}).get(s, {}).get("found_candidates", {})
                for s in ["vertices", "instances"]
            )
            else "partial",
            "evidence": {
                s: tet_probe.get("mesh_attribute_slots", {}).get(s, {}).get("found_candidates", {})
                for s in ["vertices", "instances"]
            },
        },
        "contact_force_output_api": {
            "status": "partial" if any("contact" in str(v).lower() or "force" in str(v).lower() for v in keyword_hits.values()) else "not found",
            "evidence": keyword_hits,
        },
    }

    report = {
        "package_dir": str(pkg_dir),
        "uipc_version": getattr(uipc, "__version__", None),
        "file_count": len(all_files),
        "bundled_blender_or_examples": bundled_blender,
        "top_level_attrs": top_attrs,
        "submodules": imported_mods,
        "scene_default_config": default_config,
        "scene_attrs": scene_attrs,
        "constitutions": const_sigs,
        "geometry_sigs": geom_sigs,
        "tet_probe": tet_probe,
        "scene_probe": scene_probe,
        "engine_probe": engine_probe,
        "keyword_hits": keyword_hits,
        "checks": checks,
    }

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# pyuipc Installed API Inventory",
        "",
        f"- **Package dir:** `{pkg_dir}`",
        f"- **Version:** `{report['uipc_version']}`",
        f"- **Bundled Blender/example files in wheel:** `{len(bundled_blender)}`",
        "",
        "## Verification Summary",
        "",
        "| Item | Status | Evidence |",
        "|---|---|---|",
    ]
    for k, v in checks.items():
        ev = json.dumps(v.get("evidence", v.get("value", "")))
        if len(ev) > 140:
            ev = ev[:137] + "..."
        md_lines.append(f"| `{k}` | **{v['status']}** | `{ev}` |")

    md_lines.extend([
        "",
        "## `Scene.default_config()` (Verbatim)",
        "",
        "```json",
        json.dumps(default_config, indent=2),
        "```",
        "",
        "## Constitutions",
        "",
    ])
    for cname, csig in const_sigs.items():
        md_lines.append(f"- `{cname}`: {csig}")

    args.md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote API inventory to {args.json_out} and {args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
