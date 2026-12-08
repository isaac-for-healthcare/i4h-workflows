# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The navigation scenes' fluoroscopy detector size is the caller's choice."""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import pytest

from i4h_arena.scenes.base import load_scene


def _detector(assets) -> object:
    return next(asset for asset in assets if asset.name == "fluoroscopy").get_object_cfg()[1]


@pytest.mark.parametrize("name", ["endoluminal_navigation", "endoluminal_navigation_arm"])
def test_the_scene_parses_a_fluoroscopy_resolution(name: str) -> None:
    parser = argparse.ArgumentParser()
    load_scene(name, SimpleNamespace(), register_assets=False).add_cli_args(parser)
    assert parser.parse_args(["--fluoro_resolution", "512", "384"]).fluoro_resolution == [512, 384]
    assert parser.parse_args([]).fluoro_resolution is None


def test_the_detector_keeps_1024_unless_a_resolution_is_given() -> None:
    assets = pytest.importorskip(
        "i4h_arena.assets.fluoroscopy_catheter_navigation", reason="needs the simulation stack"
    )

    default = _detector(assets.make_assets())
    assert (default.width, default.height) == (1024, 1024)
    chosen = _detector(assets.make_assets(fluoro_resolution=(512, 384)))
    assert (chosen.width, chosen.height) == (512, 384)


@pytest.mark.parametrize("resolution", [(0, 512), (512, -1), (512,), (512.5, 512)])
def test_an_invalid_fluoroscopy_resolution_is_refused(resolution) -> None:
    assets = pytest.importorskip(
        "i4h_arena.assets.fluoroscopy_catheter_navigation", reason="needs the simulation stack"
    )

    with pytest.raises(ValueError, match="positive integer width and height"):
        assets.make_assets(fluoro_resolution=resolution)
