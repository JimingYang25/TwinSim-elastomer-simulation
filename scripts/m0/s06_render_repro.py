"""Stage s06: Compare two independent Blender renders of the same frame for reproducibility."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2  # type: ignore
import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--img-a", required=True, type=Path)
    parser.add_argument("--img-b", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--min-psnr", type=float, default=50.0)
    parser.add_argument("--min-within-1", type=float, default=0.999)
    args = parser.parse_args()

    a = cv2.imread(str(args.img_a), cv2.IMREAD_COLOR)
    b = cv2.imread(str(args.img_b), cv2.IMREAD_COLOR)
    if a is None or b is None:
        raise FileNotFoundError(f"Missing render image(s): {args.img_a}, {args.img_b}")
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")

    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    psnr = float("inf") if mse == 0.0 else 10.0 * math.log10((255.0**2) / mse)
    frac_exact = float(np.mean(diff == 0))
    frac_within_1 = float(np.mean(diff <= 1))
    max_abs_diff = int(np.max(diff))

    passed = (psnr >= args.min_psnr) and (frac_within_1 >= args.min_within_1)
    payload = {
        "img_a": str(args.img_a),
        "img_b": str(args.img_b),
        "shape": list(a.shape),
        "bitwise_identical": bool(max_abs_diff == 0),
        "mse": mse,
        "psnr_db": psnr if math.isfinite(psnr) else 999.0,
        "psnr_is_inf": not math.isfinite(psnr),
        "frac_exact": frac_exact,
        "frac_within_1_level": frac_within_1,
        "max_abs_diff_u8": max_abs_diff,
        "thresholds": {
            "min_psnr_db": args.min_psnr,
            "min_within_1_level_frac": args.min_within_1,
        },
        "passed": passed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
