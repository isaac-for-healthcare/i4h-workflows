# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serve an i4h GR00T N1.7 checkpoint with GR00T 1.7's own inference server.

GR00T's ``gr00t/eval/run_gr00t_server.py`` loads a checkpoint whose embodiment
modality config is already registered. The i4h checkpoints use modality configs
registered in this package (``config.py``, ``config_catheter.py``), and their vision
backbone needs the patch-embedding fix in ``_patch_embed``. This module applies both
and then runs GR00T's server, which speaks the protocol of GR00T's ``PolicyClient``::

    tasks/gr00t_n17/.venv/bin/python -m i4h_tasks.gr00t_n17.serve scissor_pick_and_place --port 5555
"""

from __future__ import annotations

import argparse
import importlib
import logging
import os
import sys
from pathlib import Path
from types import ModuleType

logger = logging.getLogger("i4h_tasks.gr00t_n17.serve")

#: Tasks served here; each one's checkpoint and modality config are in manifest/<task>.yaml.
TASKS = ("scissor_pick_and_place", "catheter_navigation")

#: Registered when a task names none: the SO-ARM's.
DEFAULT_MODALITY_CONFIG = "config"


def register_modalities(module: str) -> ModuleType:
    """Import a sibling modality config for its registration side effect, and return it.

    Registration has to happen before the policy reads the checkpoint processor's
    embodiment metadata. Names are checked against the modules that exist rather than
    passed to ``import_module`` as given, so a typo in a manifest names the
    alternatives instead of raising a bare ImportError.
    """
    here = os.path.dirname(__file__)
    if not os.path.isfile(os.path.join(here, f"{module}.py")):
        available = sorted(name[:-3] for name in os.listdir(here) if name.startswith("config") and name.endswith(".py"))
        raise ValueError(f"no modality config {module!r} in this stack; have {available}")
    return importlib.import_module(f"{__package__}.{module}")


def resolve_model_path(path: str) -> str:
    expanded = os.path.expanduser(path)
    if os.path.exists(expanded):
        return expanded
    # A filesystem path that is not there is a missing checkpoint, not a hub repo.
    # Saying so beats the HFValidationError that asking the hub about an absolute path
    # produces, which reads as a credentials or naming problem when the real answer is
    # that training never got far enough to save. A repo id is `namespace/name`, so one
    # separator is still hub-shaped.
    if os.path.isabs(expanded) or expanded.startswith(("./", "../", "~")) or expanded.count("/") > 1:
        raise FileNotFoundError(f"no checkpoint at {expanded}")
    from huggingface_hub import snapshot_download

    logger.info("downloading %s", path)
    return snapshot_download(repo_id=path)


def _check(path: str, task: str, config: dict, tag: str) -> None:
    """Refuse a supplied checkpoint whose processor declares other cameras or groups than the task's.

    ``config`` is the modality config this stack registers for the task, the one its
    train module fine-tunes with; GR00T 1.7 records exactly those keys in the processor.
    """
    from i4h_common.checkpoint_fit import Modalities, gr00t_processor_modalities, require_fit, tags_in

    expected = Modalities(
        tuple(config["video"].modality_keys),
        dict.fromkeys(config["state"].modality_keys),
        dict.fromkeys(config["action"].modality_keys),
    )
    require_fit(
        path,
        f"gr00t_n17/{task}",
        gr00t_processor_modalities(Path(path), tag),
        expected,
        exact=True,
        tags_found=tags_in(path),
    )


def _check_image_transforms(path: str) -> str | None:
    """A reason to refuse a checkpoint whose processor uses the torchvision image path on an unpatched checkout.

    GR00T-H fine-tunes have ``use_albumentations`` false. Only the patched Isaac-GR00T
    (third_party/gr00t_n17_gr00t_h_base.patch) fits those images keeping the aspect ratio, as they were trained;
    an unpatched checkout stretches them to another shape without an error.
    """
    import json

    from gr00t.model.gr00t_n1d7 import image_augmentations

    for folder in (Path(path), Path(path) / "processor"):
        config = folder / "processor_config.json"
        if config.is_file():
            kwargs = (json.loads(config.read_text(encoding="utf-8")).get("processor_kwargs")) or {}
            if kwargs.get("use_albumentations", True) is False and not hasattr(
                image_augmentations, "ResizeWithPadding"
            ):
                return (
                    f"{path} has a processor with use_albumentations false, which needs the Isaac-GR00T checkout "
                    "patched by third_party/gr00t_n17_gr00t_h_base.patch (ResizeWithPadding); run third_party/setup.sh"
                )
            return None
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="i4h_tasks.gr00t_n17.serve", description=__doc__.split("\n\n")[0])
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--model-path", help="local or finetuned checkpoint; default: the manifest's repo")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    from gr00t.eval.run_gr00t_server import ServerConfig
    from gr00t.eval.run_gr00t_server import main as run_server

    from i4h_common.checkpoint_fit import CheckpointMismatch
    from i4h_common.training import task_spec
    from i4h_tasks.gr00t_n17._patch_embed import install_linear_patch_embed

    model = task_spec(f"gr00t_n17/{args.task}").model
    path = args.model_path or model.get("repo")
    if not path:
        parser.error(f"{args.task} names no published checkpoint; pass --model-path")
    install_linear_patch_embed()
    modalities = register_modalities(str(model.get("modality_config") or DEFAULT_MODALITY_CONFIG))
    resolved = resolve_model_path(str(path))
    tag = str(model.get("embodiment_tag", "new_embodiment"))
    reason = _check_image_transforms(resolved)
    if reason:
        print(reason, file=sys.stderr)
        return 1
    if args.model_path:
        try:
            _check(resolved, args.task, modalities.MODALITY_CONFIG, tag)
        except CheckpointMismatch as error:
            print(error, file=sys.stderr)
            return 1
    run_server(
        ServerConfig(
            model_path=resolved,
            embodiment_tag=tag,
            device=args.device,
            host=args.host,
            port=args.port,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
