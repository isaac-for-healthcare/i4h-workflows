# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serve an i4h GR00T N1.5 checkpoint with GR00T 1.5's own ``RobotInferenceServer``.

The stock ``scripts/inference_service.py`` cannot load these checkpoints: the Trocar
checkpoint needs its own data config and inference preprocessing, and the scissors
checkpoint names cameras its stock data config does not. This module builds each policy
and serves it on GR00T's ZMQ protocol. Requests and replies carry torch
tensors rather than numpy arrays, because the simulator's numpy 2 pickles do not load
under this environment's numpy 1; the bridge converts at the boundary. Requests are
loaded with torch's weights-only unpickler, so they can hold tensors, strings, numbers,
None and plain containers but no code.

    tasks/gr00t_n15/.venv/bin/python -m i4h_tasks.gr00t_n15.serve assemble_trocar --port 5555
"""

from __future__ import annotations

import argparse
import io
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

logger = logging.getLogger("i4h_tasks.gr00t_n15.serve")

#: Tasks served here; each one's checkpoint is pinned in manifest/<task>.yaml.
TASKS = ("assemble_trocar", "scissor_pick_and_place")


class TensorBridge:
    """A GR00T policy whose requests and replies cross the wire as tensors."""

    def __init__(self, policy: Any) -> None:
        self._policy = policy

    def get_action(self, observations: dict[str, Any]) -> dict[str, Any]:
        inputs = {key: value.numpy() if torch.is_tensor(value) else value for key, value in observations.items()}
        actions = self._policy.get_action(inputs)
        return {key: torch.from_numpy(np.ascontiguousarray(value)) for key, value in actions.items()}

    def get_modality_config(self) -> dict[str, Any]:
        return self._policy.get_modality_config()


def restrict_requests() -> None:
    """Load every request with torch's weights-only unpickler.

    GR00T 1.5's ``TorchSerializer.from_bytes`` unpickles each request with
    ``weights_only=False`` before it reads the endpoint, so a crafted request could run
    code as the user who started the server. The server looks the serializer up for
    every request, so replacing it here covers them all; replies are written as before.
    """
    from gr00t.eval import service

    service.TorchSerializer.from_bytes = staticmethod(lambda data: torch.load(io.BytesIO(data), weights_only=True))


def _check(path: str | Path, task: str, data_config: Any, tag: str) -> None:
    """Refuse a supplied checkpoint trained for another robot or camera set, before its weights load.

    GR00T 1.5 records every dataset group in ``metadata.json``, so the data config's
    keys need only be among the checkpoint's.
    """
    from i4h_common.checkpoint_fit import Modalities, gr00t_n15_modalities, require_fit, strip_prefix, tags_in

    expected = Modalities(
        tuple(map(strip_prefix, data_config.video_keys)),
        dict.fromkeys(map(strip_prefix, data_config.state_keys)),
        dict.fromkeys(map(strip_prefix, data_config.action_keys)),
    )
    require_fit(
        str(path),
        f"gr00t_n15/{task}",
        gr00t_n15_modalities(Path(path), tag),
        expected,
        exact=False,
        tags_found=tags_in(path),
    )


def _local_checkpoint(model_path: str) -> str:
    """The folder ``Gr00tPolicy`` will load ``model_path`` from: as given, or its hub snapshot.

    The same ``snapshot_download`` call and cache ``Gr00tPolicy`` makes first, so the
    check downloads nothing the load would not.
    """
    if Path(model_path).expanduser().is_dir():
        return str(Path(model_path).expanduser())
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HFValidationError, RepositoryNotFoundError

    try:
        return snapshot_download(model_path, repo_type="model")
    except (HFValidationError, RepositoryNotFoundError):
        return model_path  # Gr00tPolicy falls back to the path as given, and so does the check.


def load(task: str, model_path: str | None, *, device: str) -> Any:
    """Build ``task``'s policy; a supplied ``model_path`` must fit the task (:class:`CheckpointMismatch`)."""
    from i4h_common.training import task_spec

    spec = task_spec(f"gr00t_n15/{task}")
    model = spec.model
    if task == "assemble_trocar":
        from i4h_tasks.gr00t_n15.assemble_trocar.infer.policy import (
            assemble_trocar_data_config,
            load_assemble_trocar_policy,
            resolve_model_path,
        )

        path = resolve_model_path(model_path, model.get("repo"), model.get("revision"))
        if model_path:
            _check(path, task, assemble_trocar_data_config(), tag="new_embodiment")
        return load_assemble_trocar_policy(
            path, device=device, action_head_future_tokens=int(model.get("action_head_future_tokens", 32))
        )
    if task == "scissor_pick_and_place":
        from gr00t.experiment.data_config import DATA_CONFIG_MAP
        from gr00t.model.policy import Gr00tPolicy

        data_config = DATA_CONFIG_MAP[str(model["data_config"])]
        # The stock data_config names the cameras it was written for (so100_dualcam says
        # video.front); the checkpoint was trained on the scene's, and loading checks them.
        cameras = list(spec.observation.get("cameras") or ())
        if cameras:
            data_config.video_keys = [f"video.{name}" for name in cameras]
        tag = str(model.get("embodiment_tag", "new_embodiment"))
        if model_path:
            _check(_local_checkpoint(model_path), task, data_config, tag)
        return Gr00tPolicy(
            model_path=model_path or str(model["repo"]),
            modality_config=data_config.modality_config(),
            modality_transform=data_config.transform(),
            embodiment_tag=str(model.get("embodiment_tag", "new_embodiment")),
            denoising_steps=int(model.get("denoising_steps", 4)),
            # Without this the head builds future_tokens from scratch and the checkpoint's
            # weights are silently replaced by random ones (NaN on the first inference).
            action_head_future_tokens=int(model.get("action_head_future_tokens", 0)),
            device=device,
        )
    raise ValueError(f"unknown task {task!r}; known: {list(TASKS)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="i4h_tasks.gr00t_n15.serve", description=__doc__.split("\n\n")[0])
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--model-path", help="local checkpoint; default: the pinned Hugging Face revision")
    parser.add_argument("--host", default="*")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    from gr00t.eval.robot import RobotInferenceServer

    from i4h_common.checkpoint_fit import CheckpointMismatch

    try:
        policy = load(args.task, args.model_path, device=args.device)
    except CheckpointMismatch as error:
        print(error, file=sys.stderr)
        return 1
    restrict_requests()
    RobotInferenceServer(TensorBridge(policy), host=args.host, port=args.port).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
