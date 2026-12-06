# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whether a supplied checkpoint was trained for the scene it is about to drive.

A policy stack's serve module loads whatever ``--model-path`` it is given. A
checkpoint trained for another robot or camera set used to fail, if at all, deep
inside the model library (``Video key room not found ...``) after its weights had
loaded, or not at all when its keys happened to agree. The serve modules call
:func:`require_fit` after the path resolves and before any weights load, with the
modality keys the task sends and applies, and refuse the checkpoint with one message
that names every difference (NVBug 7048344).

What the checkpoint declares is read from the files the model library itself reads:
GR00T 1.5's ``experiment_cfg/metadata.json`` and GR00T 1.6/1.7's
``processor_config.json``. Only key sets are compared. Widths appear in the message
when the checkpoint records them, but the server has no second source of truth for
the scene's widths; the i4h Arena clients compare each served chunk's width with the
scene's instead.

Limits:

- Another robot with the same keys and widths cannot be told apart from this one.
- GR00T 1.5 records every group of the dataset it was trained on, not only the ones
  its data config used, so extra N1.5 groups are allowed (the task's keys need only
  be a subset). GR00T 1.6/1.7 processors record exactly the configured keys, so
  there the key sets must be equal.
- There is no escape hatch. Refusing such a checkpoint is the expected behaviour; a
  checkpoint refused wrongly is a bug to report, with the message as evidence.

Standard library only: every stack venv and the arena venv import it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: Where a GR00T N1.7 fine-tuning run records the groups it normalized against.
#: Written from the dataset before the first optimizer step, so every
#: checkpoint carries it, including one abandoned after a handful of steps.
CHECKPOINT_STATISTICS = "experiment_cfg/dataset_statistics.json"

#: GR00T 1.5's record of the dataset a checkpoint was trained on.
N15_METADATA = "experiment_cfg/metadata.json"

#: GR00T 1.6/1.7's processor config, at the checkpoint root or, as training saves
#: it, under ``processor/`` (the fallback GR00T 1.7's ``Gr00tPolicy`` applies).
PROCESSOR_CONFIG = "processor_config.json"

SCENE_MISMATCH = (
    "The checkpoint does not match this scene: it was trained for another robot or camera set; "
    "pass one trained for this scene."
)


class CheckpointMismatch(ValueError):
    """A checkpoint trained for another robot or camera set.

    A serve module's ``main()`` turns it into exit 1 without a traceback.
    """


@dataclass(frozen=True)
class Modalities:
    """Camera keys and state/action groups, each group with its width (``None`` when unknown)."""

    video: tuple[str, ...]
    state: dict[str, int | None]
    action: dict[str, int | None]


def strip_prefix(key: str) -> str:
    """``video.room`` -> ``room``, ``action.left_arm`` -> ``left_arm``; a bare key stays as it is."""
    return key.split(".", 1)[1] if key.startswith(("video.", "state.", "action.")) else key


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise CheckpointMismatch(f"cannot read {path}: {error}") from error


def _width(shape: Any) -> int | None:
    if isinstance(shape, Sequence) and not isinstance(shape, str) and shape and isinstance(shape[-1], int):
        return int(shape[-1])
    return None


def gr00t_n15_modalities(ckpt: Path, tag: str) -> Modalities | None:
    """What a GR00T 1.5 checkpoint was trained on for ``tag``, from ``experiment_cfg/metadata.json``.

    ``None`` when the checkpoint records nothing for ``tag``. A missing or unreadable
    file raises :class:`CheckpointMismatch`: GR00T 1.5 cannot load the checkpoint without it.
    """
    path = Path(ckpt).expanduser() / N15_METADATA
    if not path.is_file():
        raise CheckpointMismatch(
            f"no {N15_METADATA} under {ckpt}; GR00T N1.5 cannot load a checkpoint without it. {SCENE_MISMATCH}"
        )
    recorded = _read_json(path)
    entry = recorded.get(tag) if isinstance(recorded, Mapping) else None
    if not isinstance(entry, Mapping):
        return None
    modalities = entry.get("modalities") or {}

    def groups(name: str) -> dict[str, int | None]:
        values = modalities.get(name) or {}
        return {
            strip_prefix(key): _width(value.get("shape") if isinstance(value, Mapping) else None)
            for key, value in values.items()
        }

    return Modalities(tuple(map(strip_prefix, modalities.get("video") or {})), groups("state"), groups("action"))


def gr00t_trained_groups(ckpt: Path | str, tag: str) -> dict[str, dict[str, int]]:
    """``{"state": {group: width}, "action": {...}}`` a GR00T N1.7 checkpoint was fine-tuned on.

    Read off the normalization statistics because they are the only part of a
    checkpoint that names its groups with the widths they were trained at. The length
    of a group's ``min`` vector is the width its projector was sized for. The same
    reading as the catheter RL adapter's ``_checkpoint_contract``.
    """
    statistics = Path(ckpt).expanduser() / CHECKPOINT_STATISTICS
    if not statistics.is_file():
        raise FileNotFoundError(
            f"no {CHECKPOINT_STATISTICS} under {ckpt}; a checkpoint that does not record "
            "what it was fine-tuned on cannot be checked against this adapter"
        )
    recorded = json.loads(statistics.read_text(encoding="utf-8"))
    if tag not in recorded:
        raise ValueError(f"{statistics} records embodiments {sorted(recorded)}, not {tag!r}")
    tagged = recorded[tag]
    return {
        modality: {group: len(values["min"]) for group, values in tagged.get(modality, {}).items()}
        for modality in ("state", "action")
    }


def _processor_dir(ckpt: Path) -> Path | None:
    for directory in (ckpt, ckpt / "processor"):
        if (directory / PROCESSOR_CONFIG).is_file():
            return directory
    return None


def _processor_widths(ckpt: Path, directory: Path, tag: str) -> dict[str, dict[str, int]]:
    """Group widths, for the message only: the fine-tuning statistics, else ``statistics.json``."""
    try:
        return gr00t_trained_groups(ckpt, tag)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        tagged = json.loads((directory / "statistics.json").read_text(encoding="utf-8"))[tag]
        # ``min``, never ``mean``: the base N1.7-3B leaves ``mean`` empty for some groups.
        return {
            modality: {group: len(values["min"]) for group, values in (tagged.get(modality) or {}).items()}
            for modality in ("state", "action")
        }
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def gr00t_processor_modalities(ckpt: Path, tag: str) -> Modalities | None:
    """What a GR00T 1.6/1.7 checkpoint's processor declares for ``tag``.

    Keys come from ``processor_kwargs.modality_configs[tag]``. ``None`` when the
    processor has no config for ``tag``; no ``processor_config.json`` at the root or
    under ``processor/`` raises :class:`CheckpointMismatch`.
    """
    ckpt = Path(ckpt).expanduser()
    directory = _processor_dir(ckpt)
    if directory is None:
        raise CheckpointMismatch(
            f"no {PROCESSOR_CONFIG} under {ckpt} or {ckpt / 'processor'}; GR00T cannot load a checkpoint "
            f"without it. {SCENE_MISMATCH}"
        )
    config = _read_json(directory / PROCESSOR_CONFIG)
    configs = (
        ((config.get("processor_kwargs") or {}).get("modality_configs") or {}) if isinstance(config, Mapping) else {}
    )
    entry = configs.get(tag)
    if not isinstance(entry, Mapping):
        return None

    def keys(name: str) -> list[str]:
        value = entry.get(name) or {}
        return [strip_prefix(str(key)) for key in (value.get("modality_keys") or ())]

    widths = _processor_widths(ckpt, directory, tag)
    return Modalities(
        tuple(keys("video")),
        {key: (widths.get("state") or {}).get(key) for key in keys("state")},
        {key: (widths.get("action") or {}).get(key) for key in keys("action")},
    )


def tags_in(ckpt: Path | str) -> list[str]:
    """The embodiment tags a checkpoint records, for the message when the task's is absent."""
    ckpt = Path(ckpt).expanduser()
    found: set[str] = set()
    try:
        recorded = json.loads((ckpt / N15_METADATA).read_text(encoding="utf-8"))
        found.update(str(tag) for tag in recorded)
    except (OSError, ValueError, TypeError):
        pass
    directory = _processor_dir(ckpt)
    if directory is not None:
        try:
            config = json.loads((directory / PROCESSOR_CONFIG).read_text(encoding="utf-8"))
            found.update(str(tag) for tag in config["processor_kwargs"]["modality_configs"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return sorted(found)


def _listed(groups: Sequence[str] | Mapping[str, int | None]) -> str:
    if isinstance(groups, Mapping):
        return "[" + ", ".join(key if width is None else f"{key} {width}" for key, width in groups.items()) + "]"
    return "[" + ", ".join(groups) + "]"


def require_fit(
    checkpoint: str,
    task: str,
    found: Modalities | None,
    expected: Modalities,
    *,
    exact: bool,
    tags_found: Sequence[str] = (),
) -> None:
    """Raise :class:`CheckpointMismatch` naming every difference between ``found`` and ``expected``.

    ``exact=False`` (GR00T 1.5) requires the task's cameras, state groups and action
    groups each to be a subset of the checkpoint's; ``exact=True`` (GR00T 1.6/1.7)
    requires equal sets. ``found=None`` means the checkpoint has nothing for the task's
    embodiment tag. Widths are shown but never compared.
    """
    head = f"--checkpoint {checkpoint} does not fit {task}"
    if found is None:
        carried = _listed(list(tags_found)) if tags_found else "none"
        raise CheckpointMismatch(
            f"{head}: it records no modalities for this task's embodiment tag; it carries tags {carried}. "
            f"{SCENE_MISMATCH}"
        )

    def fits(task_keys: Sequence[str], checkpoint_keys: Sequence[str]) -> bool:
        return set(task_keys) == set(checkpoint_keys) if exact else set(task_keys) <= set(checkpoint_keys)

    problems = []
    if not fits(expected.video, found.video):
        problems.append(
            f"cameras: the task sends {_listed(expected.video)}, the checkpoint was trained on {_listed(found.video)}"
        )
    if not fits(list(expected.state), list(found.state)):
        problems.append(f"state: the task sends {_listed(expected.state)}, the checkpoint reads {_listed(found.state)}")
    if not fits(list(expected.action), list(found.action)):
        problems.append(
            f"actions: the task applies {_listed(expected.action)}, the checkpoint emits {_listed(found.action)}"
        )
    if problems:
        raise CheckpointMismatch(f"{head}: {'; '.join(problems)}. {SCENE_MISMATCH}")
