#!/usr/bin/env python3
"""CLI wrapper for external-model OmniHalluc-L inference."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from longomnihalluc_mprc.external_models.cli import main  # noqa: E402


if __name__ == "__main__":
    main()
