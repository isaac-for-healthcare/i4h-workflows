# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every ``--dataset`` reaches GR00T N1.7, not only the first (NVBug 7035861).

``launch_finetune.py`` takes a single ``--dataset_path`` and builds one dataset spec
from it. GR00T trains on every path of a spec, weighting each by its number of 1024-step
shards and merging their statistics, so the launcher shim puts every dataset in that spec. With one
dataset the command is the same as before.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest

from i4h_tasks.gr00t_n17 import _finetune
from i4h_tasks.gr00t_n17._launcher import install_config_overrides, split_shim_args

LAUNCH_SCRIPT = Path("/groot/gr00t/experiment/launch_finetune.py")


def _cfg(*dataset_path: str) -> _finetune.TrainConfig:
    return _finetune.TrainConfig(
        dataset_path=list(dataset_path),
        output_dir="/out",
        base_model_path="base",
        batch_size=2,
        max_steps=3,
        save_steps=4,
        modality_config_path="/modality.py",
        video_backend="torchcodec",
    )


def test_one_dataset_launches_exactly_as_before() -> None:
    assert _finetune._build_cmd(_cfg("/data/a"), LAUNCH_SCRIPT, "/data/a") == [
        sys.executable,
        "-m",
        "i4h_tasks.gr00t_n17._launcher",
        "--video-backend=torchcodec",
        str(LAUNCH_SCRIPT),
        *("--base_model_path", "base", "--dataset_path", "/data/a", "--embodiment_tag", "new_embodiment"),
        *("--output_dir", "/out", "--save_steps", "4", "--max_steps", "3", "--warmup_ratio", "0.05"),
        *("--weight_decay", "1e-05", "--learning_rate", "0.0001", "--global_batch_size", "2"),
        *("--dataloader_num_workers", "8", "--num_gpus", "1", "--state_dropout_prob", "0.2"),
        *("--modality_config_path", "/modality.py"),
    ]


def test_every_dataset_reaches_the_shim_and_the_launcher_keeps_its_argv() -> None:
    cmd = _finetune._build_cmd(_cfg("/data/a", "/data/b"), LAUNCH_SCRIPT, "/data/a")
    one = _finetune._build_cmd(_cfg("/data/a"), LAUNCH_SCRIPT, "/data/a")

    script = cmd.index(str(LAUNCH_SCRIPT))
    assert cmd[3:script] == ["--video-backend=torchcodec", "--dataset-path=/data/a", "--dataset-path=/data/b"]
    assert cmd[script:] == one[one.index(str(LAUNCH_SCRIPT)) :]


def test_run_checks_and_launches_every_dataset(tmp_path: Path, monkeypatch) -> None:
    script = tmp_path / "gr00t" / "experiment" / "launch_finetune.py"
    script.parent.mkdir(parents=True)
    script.touch()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(_finetune, "_groot_root", lambda: tmp_path)
    checked, launched = [], []
    monkeypatch.setattr(_finetune, "check_video_codecs", lambda path, backend: checked.append((path, backend)))
    monkeypatch.setattr(
        _finetune.subprocess, "run", lambda cmd, **k: launched.append(cmd) or type("P", (), {"returncode": 0})()
    )
    cfg = dataclasses.replace(_cfg("/data/a", "/data/b"), video_backend="decord")

    assert _finetune.run(cfg) == 0

    assert checked == [("/data/a", "decord"), ("/data/b", "decord")]
    assert launched == [_finetune._build_cmd(cfg, script, "/data/a")]


def test_the_shim_files_every_dataset_under_the_data_config() -> None:
    argv = ["--video-backend=torchcodec", "--dataset-path=/data/a", "--dataset-path=/data/b", "launch.py", "-x"]
    overrides, rest = split_shim_args(argv)
    assert overrides == {"data": {"video_backend": "torchcodec", "dataset_paths": ["/data/a", "/data/b"]}}
    assert rest == ["launch.py", "-x"]


def _launch_finetune_config(base_config, dataset_path: str):
    """The config ``launch_finetune.py`` builds from its one ``--dataset_path``."""
    spec = {"dataset_paths": [dataset_path], "mix_ratio": 1.0, "embodiment_tag": "new_embodiment"}
    return base_config.get_default_config().load_dict({"data": {"download_cache": False, "datasets": [spec]}})


@pytest.fixture
def base_config(monkeypatch):
    """GR00T's real config module, with the shim's wrappers removed again after the test."""
    base_config = pytest.importorskip("gr00t.configs.base_config", reason="needs the gr00t_n17 venv")
    monkeypatch.setattr(base_config, "get_default_config", base_config.get_default_config)
    monkeypatch.setattr(base_config.Config, "load_dict", base_config.Config.load_dict)
    return base_config


def test_the_launchers_dataset_spec_gets_every_dataset(base_config) -> None:
    yaml = pytest.importorskip("yaml")
    install_config_overrides({"data": {"video_backend": "decord", "dataset_paths": ["/data/a", "/data/b"]}})

    config = _launch_finetune_config(base_config, "/data/a")

    (spec,) = config.data.datasets
    assert (spec.dataset_paths, spec.mix_ratio, spec.embodiment_tag) == (["/data/a", "/data/b"], 1.0, "new_embodiment")
    assert config.data.video_backend == "decord"
    # The checkpoint's config.yaml records both datasets.
    restored = yaml.load(yaml.dump(config), Loader=yaml.Loader)
    assert restored.data.datasets[0].dataset_paths == ["/data/a", "/data/b"]


def test_one_dataset_leaves_the_launchers_spec_alone(base_config) -> None:
    install_config_overrides({"data": {"video_backend": "decord"}})

    assert _launch_finetune_config(base_config, "/data/a").data.datasets[0].dataset_paths == ["/data/a"]


def test_a_dataset_spec_the_shim_does_not_expect_stops_the_launch(base_config) -> None:
    """If ``launch_finetune.py`` ever builds its specs differently, fail instead of training on a guess."""
    install_config_overrides({"data": {"dataset_paths": ["/data/a", "/data/b"]}})

    with pytest.raises(SystemExit, match=r"one dataset spec for '/data/a'.*\[\['/data/other'\]\]"):
        _launch_finetune_config(base_config, "/data/other")
