# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The liver-scan PI0 server: XLA setup, warm-up, and checkpoint normalization."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from i4h_tasks.openpi_pi0 import runtime, serve

MODEL = {"repo": "nvidia/Liver_Scan_Pi0_Cosmos_Rel", "repo_id": "i4h/sim_liver_scan", "config": "robotic_ultrasound"}


@pytest.mark.parametrize("capability", [(10, 3), (12, 1)])
def test_triton_gemm_is_disabled_on_a_gpu_the_pinned_xla_does_not_know(monkeypatch, capability) -> None:
    """GB300 (10.3) and GB10 (12.1) abort in Triton GEMM compilation under jaxlib 0.5.3."""
    monkeypatch.setenv("XLA_FLAGS", "--xla_dump_to=/tmp/dump")

    serve.configure_xla(capability)

    assert serve.os.environ["XLA_FLAGS"] == "--xla_dump_to=/tmp/dump --xla_gpu_enable_triton_gemm=false"


@pytest.mark.parametrize("capability", [(8, 6), (8, 9), (9, 0), (10, 0), (10, 1), (12, 0), None])
def test_known_gpus_keep_the_faster_triton_gemms(monkeypatch, capability) -> None:
    monkeypatch.delenv("XLA_FLAGS", raising=False)

    serve.configure_xla(capability)

    assert "XLA_FLAGS" not in serve.os.environ


def test_an_explicit_triton_gemm_setting_wins(monkeypatch) -> None:
    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_enable_triton_gemm=true")

    serve.configure_xla((10, 3))

    assert serve.os.environ["XLA_FLAGS"] == "--xla_gpu_enable_triton_gemm=true"


ALLOCATOR_VARIABLES = (
    "XLA_PYTHON_CLIENT_PREALLOCATE",
    "XLA_PYTHON_CLIENT_MEM_FRACTION",
    "XLA_CLIENT_MEM_FRACTION",
    "XLA_PYTHON_CLIENT_ALLOCATOR",
)


@pytest.fixture
def no_allocator_settings(monkeypatch):
    """Clear JAX's allocator variables so that whatever the code under test sets is undone afterwards.

    ``delenv`` alone records nothing to undo for an absent variable, so ``setenv`` comes first.
    """
    for name in ALLOCATOR_VARIABLES:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


class FakeLibcuda:
    """The driver calls ``cuda_device_integrated`` makes, answering for one device 0."""

    def __init__(self, integrated: int, *, init_error: int = 0, attribute_error: int = 0) -> None:
        self.integrated = integrated
        self.init_error = init_error
        self.attribute_error = attribute_error
        self.attributes: list[int] = []

    def cuInit(self, _flags) -> int:
        return self.init_error

    def cuDeviceGet(self, device, ordinal) -> int:
        device._obj.value = ordinal
        return 0

    def cuDeviceGetAttribute(self, value, attribute, device) -> int:
        self.attributes.append(attribute)
        if self.attribute_error:
            return self.attribute_error
        value._obj.value = self.integrated
        return 0


@pytest.mark.parametrize("integrated,expected", [(1, True), (0, False)])
def test_the_driver_says_whether_device_0_shares_the_hosts_memory(monkeypatch, integrated, expected) -> None:
    libcuda = FakeLibcuda(integrated)
    monkeypatch.setattr(runtime.ctypes, "CDLL", lambda _name: libcuda)

    assert serve.cuda_device_integrated() is expected
    assert libcuda.attributes == [18]  # CU_DEVICE_ATTRIBUTE_INTEGRATED


@pytest.mark.parametrize("libcuda", [None, FakeLibcuda(1, init_error=100), FakeLibcuda(1, attribute_error=1)])
def test_without_a_driver_answer_the_gpu_is_unknown(monkeypatch, libcuda) -> None:
    def load(_name):
        if libcuda is None:
            raise OSError("libcuda.so.1: cannot open shared object file")
        return libcuda

    monkeypatch.setattr(runtime.ctypes, "CDLL", load)

    assert serve.cuda_device_integrated() is None


def test_an_integrated_gpu_allocates_on_demand(no_allocator_settings, caplog) -> None:
    """GB10 shares the host's memory; JAX's 75% reservation left Isaac Sim 4-12 GB of it (NVBug 7074718)."""
    caplog.set_level(logging.INFO, logger=runtime.logger.name)

    serve.configure_memory(True)

    assert serve.os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert caplog.messages == [
        "the GPU shares the host's memory; JAX allocates on demand instead of reserving 75% of it"
    ]


@pytest.mark.parametrize("integrated", [False, None])
def test_a_discrete_or_unknown_gpu_keeps_the_jax_default(no_allocator_settings, caplog, integrated) -> None:
    caplog.set_level(logging.INFO, logger=runtime.logger.name)

    serve.configure_memory(integrated)

    assert not any(name in serve.os.environ for name in ALLOCATOR_VARIABLES)
    assert caplog.messages == []


@pytest.mark.parametrize(
    "name,value",
    [
        ("XLA_PYTHON_CLIENT_PREALLOCATE", "true"),
        ("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.3"),
        ("XLA_CLIENT_MEM_FRACTION", "0.3"),
        ("XLA_PYTHON_CLIENT_ALLOCATOR", "platform"),
    ],
)
def test_an_explicit_allocator_setting_wins(no_allocator_settings, monkeypatch, name, value) -> None:
    monkeypatch.setenv(name, value)

    serve.configure_memory(True)

    assert {other: serve.os.environ[other] for other in ALLOCATOR_VARIABLES if other in serve.os.environ} == {
        name: value
    }


def test_an_empty_allocator_variable_is_no_setting(no_allocator_settings, monkeypatch) -> None:
    """JAX reads an empty XLA_PYTHON_CLIENT_PREALLOCATE as unset, and so reserves 75% of the memory."""
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "")

    serve.configure_memory(True)

    assert serve.os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"


def test_the_warm_up_sends_what_the_arena_client_sends() -> None:
    """A different shape, dtype or key set would compile a second program on the first real request."""
    pytest.importorskip("openpi_client")
    seen: list[dict] = []
    policy = type("Policy", (), {"infer": lambda self, observation: seen.append(observation) or {}})()

    serve.warm_up(policy, "Perform a liver ultrasound.")

    (observation,) = seen
    assert set(observation) == {"observation/state", "observation/image", "observation/wrist_image", "prompt"}
    assert observation["observation/state"].shape == (serve.STATE_DIM,)
    assert observation["observation/state"].dtype == np.float64
    assert observation["observation/image"].shape == (*serve.IMAGE_SIZE, 3)
    assert observation["observation/wrist_image"].dtype == np.uint8
    assert observation["prompt"] == "Perform a liver ultrasound."


@pytest.mark.parametrize("ids", [[], ["local/one", "local/two"]])
def test_checkpoint_missing_or_ambiguous_stats_fail_before_openpi_import(tmp_path, ids):
    for identity in ids:
        stats = tmp_path / "assets" / identity / "norm_stats.json"
        stats.parent.mkdir(parents=True)
        stats.write_text("{}")
    with pytest.raises(ValueError, match="expected exactly one normalization asset"):
        serve.load_policy(MODEL, str(tmp_path))


def test_checkpoint_identity_uses_saved_asset_without_training_dataset(tmp_path):
    stats = tmp_path / "assets" / "custom" / "ultrasound_e2e" / "norm_stats.json"
    stats.parent.mkdir(parents=True)
    stats.write_text("{}")
    assert serve.checkpoint_asset_id(str(tmp_path)) == "custom/ultrasound_e2e"


@pytest.mark.parametrize("entry", ["train", "serve"])
def test_xla_is_configured_before_the_first_openpi_import(monkeypatch, tmp_path, entry, no_allocator_settings):
    import builtins

    from i4h_tasks.openpi_pi0 import train

    module = train if entry == "train" else serve
    monkeypatch.setattr(module, "cuda_compute_capability", lambda: (10, 3))
    if entry == "serve":
        monkeypatch.setattr(serve, "cuda_device_integrated", lambda: True)
    monkeypatch.setenv("XLA_FLAGS", "--xla_dump_to=/tmp/rc5")
    original = builtins.__import__

    class ReachedOpenPi(Exception):
        pass

    def guarded(name, *args, **kwargs):
        if name == "openpi" or name.startswith("openpi."):
            assert serve.os.environ["XLA_FLAGS"] == ("--xla_dump_to=/tmp/rc5 --xla_gpu_enable_triton_gemm=false")
            # The server allocates on demand on an integrated GPU; training is unchanged.
            assert serve.os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE") == ("false" if entry == "serve" else None)
            raise ReachedOpenPi
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    with pytest.raises(ReachedOpenPi):
        if entry == "train":
            train.main(["--task", "openpi_pi0/ultrasound_liver_scan", "--dataset", str(tmp_path)])
        else:
            serve.load_policy(MODEL)


@pytest.mark.parametrize("override", [False, True])
def test_loading_resolves_real_openpi_normalization_without_dataset(monkeypatch, tmp_path, override):
    pytest.importorskip("openpi")
    from openpi.policies import policy_config
    from openpi.shared import normalize

    identity = "custom/ultrasound_e2e" if override else "manifest/pretrained"
    mean = np.arange(7, dtype=np.float32)
    normalize.save(
        tmp_path / "assets" / identity,
        {
            "state": normalize.NormStats(mean=mean, std=np.ones(7)),
            "actions": normalize.NormStats(mean=np.zeros(6), std=np.ones(6)),
        },
    )
    monkeypatch.setenv("LEROBOT_HOME", str(tmp_path / "absent-dataset"))
    seen = []

    def create(config, path):
        # This is the pinned policy loader's real data factory and asset lookup.
        data = config.data.create(config.assets_dirs, config.model)
        assert data.asset_id == identity
        stats = normalize.load(tmp_path / "assets" / data.asset_id)
        np.testing.assert_array_equal(stats["state"].mean, mean)
        seen.append((config, path))
        return object()

    monkeypatch.setattr(policy_config, "create_trained_policy", create)
    monkeypatch.setattr(serve, "cuda_device_integrated", lambda: False)
    model = {"repo": str(tmp_path), "repo_id": "manifest/pretrained"}
    serve.load_policy(model, str(tmp_path) if override else None)
    assert len(seen) == 1


# A supplied checkpoint trained for a wider robot is refused before its weights load (NVBug 7048344).


def _padded_checkpoint(root, *, state_columns: int, action_columns: int, noise_column: int | None = None):
    """A checkpoint whose 32-column statistics vary over the given leading columns, as openpi saves them."""
    from openpi.shared import normalize

    def stats(columns: int):
        std = np.zeros(32)
        std[:columns] = 0.1
        if noise_column is not None:
            std[noise_column] = 1e-12
        return normalize.NormStats(mean=np.zeros(32), std=std, q01=-std, q99=std)

    normalize.save(root / "assets" / "i4h" / "x", {"state": stats(state_columns), "actions": stats(action_columns)})
    return root


@pytest.fixture
def created(monkeypatch) -> list:
    pytest.importorskip("openpi")
    from openpi.policies import policy_config

    seen: list = []
    monkeypatch.setattr(policy_config, "create_trained_policy", lambda config, path: seen.append(path) or object())
    monkeypatch.setattr(serve, "configure_xla", lambda _capability: None)
    monkeypatch.setattr(serve, "configure_memory", lambda _integrated: None)
    monkeypatch.setattr(serve, "cuda_compute_capability", lambda: None)
    monkeypatch.setattr(serve, "cuda_device_integrated", lambda: None)
    return seen


def test_a_wider_robots_checkpoint_is_refused_before_its_weights_load(tmp_path, created) -> None:
    from i4h_common.checkpoint_fit import CheckpointMismatch

    ckpt = _padded_checkpoint(tmp_path, state_columns=7, action_columns=7)

    with pytest.raises(CheckpointMismatch) as raised:
        serve.load_policy(MODEL, str(ckpt))

    message = str(raised.value)
    assert f"--checkpoint {ckpt} does not fit openpi_pi0/ultrasound_liver_scan" in message
    assert "vary over 7 action / 7 state columns; the Franka probe scene applies 6 / reads 7" in message
    assert "The checkpoint does not match this scene" in message
    assert created == []


def test_the_released_probe_layout_loads(tmp_path, created) -> None:
    """State 0-6 and actions 0-5 vary; the padding is zero, give or take float noise."""
    ckpt = _padded_checkpoint(tmp_path, state_columns=7, action_columns=6, noise_column=20)

    serve.load_policy(MODEL, str(ckpt))

    assert created == [str(ckpt)]


def test_main_exits_1_with_the_message(tmp_path, created, capsys) -> None:
    ckpt = _padded_checkpoint(tmp_path, state_columns=14, action_columns=6)

    assert serve.main(["ultrasound_liver_scan", "--checkpoint", str(ckpt)]) == 1

    err = capsys.readouterr().err
    assert "vary over 6 action / 14 state columns" in err
    assert "Traceback" not in err
    assert created == []
