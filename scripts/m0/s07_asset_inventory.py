"""Stage s07: Read-only inventory of existing segment_gaussian calibration, mesh, and model assets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_entry(root: Path, rel: str, classification: str, note: str) -> dict:
    p = root / rel
    if not p.exists():
        return {"path": rel, "exists": False, "classification": classification, "note": note}
    if p.is_file():
        return {
            "path": rel,
            "exists": True,
            "kind": "file",
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
            "classification": classification,
            "note": note,
        }
    files = [x for x in p.rglob("*") if x.is_file()]
    total_size = sum(x.stat().st_size for x in files)
    return {
        "path": rel,
        "exists": True,
        "kind": "directory",
        "file_count": len(files),
        "total_size_bytes": total_size,
        "classification": classification,
        "note": note,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    ws = args.workspace
    entries = [
        file_entry(
            ws,
            "metadata/calibration_usb_20261122_181008.json",
            "measured_candidate",
            "640x480 OpenCV radial2 USB calibration (held-out RMS 0.281 px); pending confirmation of sensor camera identity and focus setting",
        ),
        file_entry(
            ws,
            "metadata/calibration.json",
            "provisional_superseded",
            "Historical provisional calibration superseded by calibration_usb_20261122_181008.json per docs/CALIBRATION.md",
        ),
        file_entry(
            ws,
            "metadata/calibration_review",
            "calibration_evidence",
            "Corner detections, 5-fold CV, undistortion comparison, validation.json",
        ),
        file_entry(
            ws,
            "docs/CALIBRATION.md",
            "documentation",
            "Documents OpenCV integer pixel-center convention (+0.5 px offset) and square_size_mm=null",
        ),
        file_entry(
            ws,
            "data/mesh_extraction/manifest.csv",
            "real_capture_annotations",
            "Real mesh extraction manifest",
        ),
        file_entry(
            ws,
            "data/mesh_extraction/masks",
            "real_capture_annotations",
            "Real capture mesh mask annotations",
        ),
        file_entry(
            ws,
            "data/mesh_extraction/synthetic_v1/synthetic_meta.json",
            "synthetic_approximation",
            "2D-warp synthetic lattice dataset metadata (1000 train / 160 val, seed 42); not FEM physics",
        ),
        file_entry(
            ws,
            "data/mesh_extraction/synthetic_v1",
            "synthetic_approximation",
            "2D-warp synthetic lattice images & masks; usable only for segmentation pretraining, not real geometry measurement",
        ),
        file_entry(
            ws,
            "outputs/mesh_assets",
            "mesh_assets",
            "Mesh extraction assets referenced by synthetic_v1 (inspect provenance before trusting physical dimensions)",
        ),
        file_entry(
            ws,
            "src/segment_gaussian/mesh_extraction",
            "reusable_code",
            "U-Net++/ResNet34 lattice segmenter pipeline (candidate M5 feature extractor)",
        ),
        file_entry(
            ws,
            "models",
            "model_weights",
            "Pre-existing YOLO & resnet34_imagenet weights",
        ),
    ]

    # Parse key USB calibration summary fields if present
    usb_summary = None
    usb_path = ws / "metadata/calibration_usb_20261122_181008.json"
    if usb_path.exists():
        cal = json.loads(usb_path.read_text(encoding="utf-8"))
        usb_summary = {
            "image_size_px": cal.get("image_size_px"),
            "model": cal.get("model"),
            "camera_matrix": cal.get("camera_matrix"),
            "distortion_coefficients": cal.get("distortion_coefficients"),
            "square_size_mm": cal.get("square_size_mm"),
            "fit_reprojection_rms_px": cal.get("fit_reprojection_rms_px"),
            "blocked_5fold_heldout_rms_px": cal.get("blocked_5fold_heldout_rms_px"),
            "used_frame_count": cal.get("used_frame_count"),
            "source_frame_count": cal.get("source_frame_count"),
        }

    payload = {
        "workspace": str(ws),
        "entries": entries,
        "usb_calibration_summary": usb_summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote asset inventory to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
