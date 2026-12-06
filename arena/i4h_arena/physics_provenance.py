# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which physics a run asked for and which one its environment was built with.

``SceneEnvironment.get_env`` logs the backend, adds both to a recording's ``run.json``
and has the recorder write them into the dataset's ``data.attrs["env_args"]``.

Imports stay standard-library only at module level: Isaac Lab imports the environments
module, and so this one, before its AppLauncher starts Kit.
"""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def requested_preset(args_cli: Any) -> str | None:
    """The ``--presets`` value the runner was started with, as a plain string; None for the scene's default."""
    value = getattr(args_cli, "presets", None)
    # Arena parses it as its PhysicsBackend(str, Enum); JSON and HDF5 attributes want the plain value.
    value = getattr(value, "value", value)
    return None if value is None else str(value)


def physics_backend_of(env_cfg: Any) -> str | None:
    """``"newton"`` or ``"physx"``: the backend ``env_cfg`` builds its simulation with, or None if neither."""
    physics = getattr(getattr(env_cfg, "sim", None), "physics", None)
    if physics is None:
        return None
    try:
        from isaaclab_newton.physics import NewtonCfg  # noqa: PLC0415
    except ImportError:
        pass
    else:
        if isinstance(physics, NewtonCfg):
            return "newton"
    try:
        from isaaclab_physx.physics import PhysxCfg  # noqa: PLC0415
    except ImportError:
        pass
    else:
        if isinstance(physics, PhysxCfg):
            return "physx"
    for cls in type(physics).__mro__:
        if cls.__name__ == "NewtonCfg":
            return "newton"
        if cls.__name__ == "PhysxCfg":
            return "physx"
    return None


def update_run_metadata(path: Path, **fields: Any) -> None:
    """Add ``fields`` to the launcher's ``run.json`` at ``path``; nothing when there is none.

    Takes the launcher's directory lock and publishes the whole file with ``os.replace``, as
    ``scripts/run_workflow.py`` and ``scripts/native_fluoro_bootstrap.py`` do, so the three
    writers never lose each other's keys.
    """
    path = Path(path)
    if not path.exists():
        # A runner started directly, not through run.sh, has no launcher sidecar to add to.
        return
    with (path.parent / ".run-metadata.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        payload = json.loads(path.read_text())
        if not isinstance(payload, dict):
            raise ValueError(f"{path} holds no JSON object")
        payload.update(fields)
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(payload, stream, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        os.replace(temporary, path)
