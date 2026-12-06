#!/usr/bin/env python3
"""Use the runtime bundle tool before installing Python dependencies."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from irmv_teleop.bundle import main

if __name__ == "__main__":
    main()
