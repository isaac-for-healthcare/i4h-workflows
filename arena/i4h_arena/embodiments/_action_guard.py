# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Refuse a non-finite action at the step that carries it.

``torch.clamp`` passes NaN through, so an action term that only clamps hands a
NaN from a policy, a device or a corrupted recording straight to the solver, and
the run fails steps later with a message that names neither. Action terms call
:func:`refuse_non_finite_action` first in ``process_actions``, which Isaac Lab
runs at the top of ``env.step`` before any physics.
"""

from __future__ import annotations

from typing import Any

import torch


def refuse_non_finite_action(env: Any, term: str, actions: torch.Tensor, *, report_nonzero: bool = False) -> bool:
    """Raise ``RuntimeError`` naming the episode step, env and action if ``actions`` is not finite.

    The step is the env's ``episode_length_buf`` for that env, which is the index of
    this action in its episode, since Isaac Lab advances it after the physics step.

    Returns whether any action is nonzero. With ``report_nonzero`` that is read back
    with the finite check in one transfer, so a term can learn it without a second
    synchronization; without it the answer is a conservative True.
    """
    finite = torch.isfinite(actions).reshape(actions.shape[0], -1).all(dim=-1)
    if report_nonzero:
        all_finite, nonzero = torch.stack((finite.all(), (actions != 0).any())).tolist()
    else:
        all_finite, nonzero = bool(finite.all()), True
    if all_finite:
        return nonzero
    env_id = int((~finite).nonzero()[0, 0])
    steps = getattr(env, "episode_length_buf", None)
    step = "?" if steps is None else int(steps[env_id])
    raise RuntimeError(
        f"step {step} (env {env_id}): non-finite {term} action {actions[env_id].tolist()}; "
        "refusing to step on it, check the policy, device or recording that produced it"
    )
