#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Start Kit, then run the coupled-poke builder/recorder integration checks.

From the repository root:
    arena/.venv/bin/python arena/scripts/check_coupled_poke_configuration.py

Production tissue data must be available through I4H_DATA. The ordinary Arena
pytest suite skips these checks without importing Kit-dependent modules.
"""

import os
import sys
from pathlib import Path


def main():
    from isaaclab.app.sim_launcher import launch_simulation

    with launch_simulation({}, {"visualizer": ["kit"], "device": "cuda:0"}):
        import pytest

        os.environ["I4H_COUPLED_POKE_KIT_TESTS"] = "1"
        test = Path(__file__).resolve().parents[1] / "tests/test_coupled_poke_configuration.py"
        result = pytest.main([str(test), "-q", *sys.argv[1:]])
    return result


if __name__ == "__main__":
    raise SystemExit(main())
