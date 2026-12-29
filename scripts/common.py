"""Shared strict guards, exact Arb helpers, and JSON utilities for PC-1358."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

# Refuse optimized Python (-O / -OO / PYTHONOPTIMIZE) unconditionally
if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("ERROR: Optimized Python (-O / -OO / PYTHONOPTIMIZE) is refused.\n")
    sys.exit(2)

import flint  # type: ignore
import mpmath  # type: ignore

flint.ctx.dps = 80
mpmath.mp.dps = 80

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
MC_RAW_DIR = DATA_DIR / "mc_raw"

# Exact model constants (dimensionless units k_B = 1, J = 1)
MODEL_D = 10
MODEL_E = 7
MODEL_TB = 1.5
MODEL_TH = 10.0
# Exact 2D square-lattice Ising universal Binder cumulant (Kamieniarz & Blote 1993)
U4_2D_ISING = 0.6106901
# Exact 2D square-lattice site percolation threshold (Newman & Ziff 2000 / Jacobsen 2015)
P_PERC_2D_SQ = 0.59274605079210


def arb(x: Any) -> flint.arb:
    return flint.arb(str(x)) if isinstance(x, float) else flint.arb(x)


def arb_str(x: flint.arb, digits: int = 20) -> str:
    return mpmath.nstr(mpmath.mpf(x.mid().str(digits + 15, radius=False)), digits)


def arb_mid_float(x: flint.arb) -> float:
    return float(x.mid().str(30, radius=False))


def arb_rad_float(x: flint.arb) -> float:
    s = x.rad().str(10, radius=False)
    try:
        return float(s)
    except ValueError:
        return 0.0


def arb_cert_dict(x: flint.arb, digits: int = 20) -> dict[str, Any]:
    return {
        "value": arb_mid_float(x),
        "str_80dps_prefix": x.mid().str(digits, radius=False),
        "arb_radius": arb_rad_float(x),
    }


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
