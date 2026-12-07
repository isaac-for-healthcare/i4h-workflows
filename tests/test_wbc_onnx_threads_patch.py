# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The G1 whole-body controller's ONNX thread cap (NVBug 7198525), without onnxruntime or Arena."""

import importlib.util
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

PATCH = Path(__file__).resolve().parents[1] / "third_party/isaaclab_arena_wbc_onnx_threads.patch"
TARGET = "isaaclab_arena_embodiments/isaaclab_arena_g1/g1_whole_body_controller/wbc_policy/utils/onnx_utils.py"


def _preimage(root: Path) -> None:
    """Rebuild the patched file's pinned text from the patch's context and removed lines."""
    lines: list[str] = []
    for hunk in re.split(r"(?m)^@@ ", PATCH.read_text())[1:]:
        header, body = hunk.split("\n", 1)
        start = int(re.match(r"-(\d+)", header)[1])
        lines.extend(["# padding\n"] * (start - 1 - len(lines)))
        lines.extend(line[1:] for line in body.splitlines(keepends=True) if line.startswith((" ", "-")))
    target = root / TARGET
    target.parent.mkdir(parents=True)
    target.write_text("".join(lines))


class _Session:
    def __init__(self, path, sess_options=None):
        self.path, self.options = path, sess_options

    def get_inputs(self):
        return [types.SimpleNamespace(name="obs")]

    def get_outputs(self):
        return [types.SimpleNamespace(name="action")]


@pytest.fixture
def onnx_utils(tmp_path, monkeypatch):
    _preimage(tmp_path)
    subprocess.run(["git", "apply", str(PATCH)], cwd=tmp_path, check=True)
    fake = types.ModuleType("onnxruntime")
    fake.InferenceSession = _Session
    fake.SessionOptions = type("SessionOptions", (), {"intra_op_num_threads": 0, "inter_op_num_threads": 0})
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    monkeypatch.setitem(sys.modules, "numpy", types.ModuleType("numpy"))
    spec = importlib.util.spec_from_file_location("patched_onnx_utils", tmp_path / TARGET)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_without_the_setting_onnx_runtime_keeps_its_defaults(onnx_utils, monkeypatch) -> None:
    monkeypatch.delenv("I4H_ORT_INTRA_OP_THREADS", raising=False)
    assert onnx_utils.OnnxInferenceSession("policy.onnx").session.options is None


def test_the_setting_caps_each_session(onnx_utils, monkeypatch) -> None:
    monkeypatch.setenv("I4H_ORT_INTRA_OP_THREADS", "4")
    options = onnx_utils.OnnxInferenceSession("policy.onnx").session.options
    assert (options.intra_op_num_threads, options.inter_op_num_threads) == (4, 1)


@pytest.mark.parametrize("value", ["0", "-2"])
def test_a_setting_below_one_thread_is_refused(onnx_utils, monkeypatch, value) -> None:
    monkeypatch.setenv("I4H_ORT_INTRA_OP_THREADS", value)
    with pytest.raises(ValueError, match="I4H_ORT_INTRA_OP_THREADS must be a positive number"):
        onnx_utils.OnnxInferenceSession("policy.onnx")
