#!/usr/bin/env python3
"""IC-SPD-001 data preparation, kept under its first name: forwards to the ordinary preparation path.

  python3 tools/prepare_ic_spd.py --raw-dir <download dir> --key-file ~/.abench/hidden.key
  ABENCH_ALLOW_SYNTHETIC=1 python3 tools/prepare_ic_spd.py --synthetic 3000 --key-file <key>
are python3 tools/prepare/run.py --case IC-SPD-001 with the same options. The case module is
tools/prepare/ic_spd_001.py (sources, CIFAR readers and the CIFAR-10.1 sha256 checksums); its names are re-exported
here for code that imported this script as a library. synthetic(n) here keeps its original meaning, the arrays
(ic_spd_001.synthetic_arrays), not a Frozen.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from prepare.ic_spd_001 import (CIFAR10_MD5, CIFAR101_SHA256, DEV_PER_CLASS, DEV_SEED, _batch,  # noqa: E402,F401
                                dev_split, load_raw, synthetic_arrays as synthetic)


def main() -> int:
    from prepare import run
    sys.argv = [str(ROOT / "tools/prepare/run.py"), "--case", "IC-SPD-001", *sys.argv[1:]]
    return run.main()


if __name__ == "__main__":
    sys.exit(main())
