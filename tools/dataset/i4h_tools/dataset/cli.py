# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""HDF5 → LeRobot conversion, recording inspection, and action diagnostics."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import logging
import os
import platform
import re
from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

from i4h_common.config import get_robot_config
from i4h_common.episode import DATA_GROUP, Episode, camera_keys, demo_names
from i4h_common.joint_utils import isaaclab_rad_to_lerobot
from i4h_common.navigation_route import (
    GOAL_COLUMN_NAMES,
    NavigationRoute,
    goal_columns,
    resolve_navigation_route,
)

logger = logging.getLogger("i4h_tools.dataset")

# Hugging Face repo-id rule, which LeRobot's visualizer also relies on:
# exactly one "/", each part starts and ends with [A-Za-z0-9_], no "--" or "..".
_REPO_ID_PART = r"[A-Za-z0-9_](?:[A-Za-z0-9._-]*[A-Za-z0-9_])?"
_REPO_ID_RE = re.compile(rf"{_REPO_ID_PART}/{_REPO_ID_PART}")


def _is_valid_repo_id(value: str) -> bool:
    return bool(_REPO_ID_RE.fullmatch(value)) and "--" not in value and ".." not in value


def _video_backend() -> str | None:
    """LeRobot's decoder for the dataset: its own choice where torchcodec is installed, else PyAV.

    LeRobot depends on torchcodec only off aarch64, and when it is missing its default choice logs a
    root-logger warning before falling back to PyAV. convert() only encodes, so naming PyAV keeps
    that fallback without the warning on DGX Station and Spark (NVBug 7211436).
    """
    return None if importlib.util.find_spec("torchcodec") else "pyav"


#: x265 settings for hevc on hosts where its own thread-pool sizing can hang: no pools, a few frame
#: threads. On a DGX Station (72 CPUs, NUMA nodes without CPUs) the x265 in PyAV's aarch64 wheel
#: sometimes created a second pool of a garbage size and spawned threads until it was killed
#: (NVBug 7067129); an encode without pools, which x265 itself sometimes falls back to there,
#: finished in the usual time.
X265_NO_POOLS = "pools=none:frame-threads=4"
#: Overrides the x265 settings for hevc on any host; empty leaves x265 to size its own pools.
X265_PARAMS_ENV = "I4H_X265_PARAMS"


def _cpuless_numa_node(root: Path = Path("/sys/devices/system/node")) -> bool:
    """Whether a NUMA node has memory but no CPUs, as on a DGX Station."""
    for cpulist in root.glob("node[0-9]*/cpulist"):
        with contextlib.suppress(OSError):
            if not cpulist.read_text().strip():
                return True
    return False


def _x265_params() -> str | None:
    """The x265-params to encode hevc with, or None to keep LeRobot's encoder settings.

    Pools are turned off on aarch64 hosts with more than 64 CPUs, x265's cap for one pool, or
    with a NUMA node without CPUs; ``I4H_X265_PARAMS`` overrides that on any host.
    """
    if X265_PARAMS_ENV in os.environ:
        return os.environ[X265_PARAMS_ENV].strip() or None
    if platform.machine() == "aarch64" and ((os.cpu_count() or 0) > 64 or _cpuless_numa_node()):
        return X265_NO_POOLS
    return None


def _encode_video_frames(imgs_dir: Path, video_path: Path, fps: int, vcodec: str, options: dict[str, str]) -> None:
    """LeRobot's ``encode_video_frames`` with its defaults (yuv420p, g=2, crf=30) plus codec
    ``options``, which LeRobot's helper cannot pass."""
    import av
    from PIL import Image

    frames = sorted(Path(imgs_dir).glob("frame_" + "[0-9]" * 6 + ".png"), key=lambda path: int(path.stem[6:]))
    if not frames:
        raise FileNotFoundError(f"No images found in {imgs_dir}.")
    width, height = Image.open(frames[0]).size
    video_path = Path(video_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    logging.getLogger("libav").setLevel(av.logging.ERROR)
    try:
        with av.open(str(video_path), "w") as output:
            stream = output.add_stream(vcodec, fps, options={"g": "2", "crf": "30", **options})
            stream.pix_fmt = "yuv420p"
            stream.width = width
            stream.height = height
            for frame in frames:
                output.mux(stream.encode(av.VideoFrame.from_image(Image.open(frame).convert("RGB"))))
            output.mux(stream.encode())
    finally:
        av.logging.restore_default_callback()
    if not video_path.exists():
        raise OSError(f"Video encoding did not work. File not found: {video_path}.")


def _normalize_repo_id(value: str) -> str:
    """An explicit --repo-id: a bare name becomes local/<name>; anything else must be <namespace>/<name>."""
    repo_id = value if "/" in value else f"local/{value}"
    if not _is_valid_repo_id(repo_id):
        raise ValueError(
            f"--repo-id {value!r} must be <namespace>/<name> (letters, digits, '_', '-', '.'; "
            "one '/'; no '--' or '..'), or a bare <name> for local/<name>"
        )
    return repo_id


def _default_repo_id(target: Path) -> str | None:
    """The id viz.sh shows today for this directory, or None when that id is not valid."""
    target = Path(os.path.abspath(target))  # abspath, not .absolute(): normalises ../x
    cache_root = Path(
        os.path.abspath(os.path.expanduser(os.environ.get("HF_LEROBOT_HOME", "~/.cache/huggingface/lerobot")))
    )
    try:
        relative = target.relative_to(cache_root).as_posix()
    except ValueError:
        relative = ""
    if _is_valid_repo_id(relative):
        return relative
    candidate = f"local/{target.name}"
    return candidate if _is_valid_repo_id(candidate) else None


def _repo_id_arg(value: str) -> str:
    """argparse ``type=`` for --repo-id, so a malformed id is a usage error."""
    try:
        return _normalize_repo_id(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="i4h-dataset", description="Convert and inspect workflow recordings.")
    sub = parser.add_subparsers(dest="command", required=True)

    convert_cmd = sub.add_parser("convert", help="HDF5 → LeRobot")
    convert_cmd.add_argument(
        "input",
        type=Path,
        nargs="+",
        help=(
            "one or more recordings, written into a single dataset; each resolves its own patient "
            "twin, so recordings of different anatomies can share one set of normalization statistics"
        ),
    )
    convert_cmd.add_argument("output", type=Path)
    convert_cmd.add_argument("--robot", required=True, help="embodiment descriptor name")
    convert_cmd.add_argument(
        "--repo-id",
        type=_repo_id_arg,
        default=None,
        help=(
            "LeRobot repo id <namespace>/<name>, recorded as repo_id in meta/info.json and shown by "
            "viz.sh; a bare name becomes local/<name>; defaults to the id viz.sh derives from the output "
            "directory (local/<dir name>, or its path inside HF_LEROBOT_HOME). Trainers still find the "
            "dataset by its path, and openpi names it <parent dir>/<dir name>."
        ),
    )
    convert_cmd.add_argument("--fps", type=int, default=30)
    convert_cmd.add_argument(
        "--video-codec",
        choices=("h264", "hevc", "libsvtav1"),
        default="h264",
        help=(
            "video codec; h264 is the default because GR00T's decord backend cannot read AV1 reliably. "
            "On aarch64 hosts with more than 64 CPUs or CPU-less NUMA nodes (DGX Station) hevc runs x265 "
            f"without thread pools ({X265_NO_POOLS}), where its own pool sizing can hang; "
            f"{X265_PARAMS_ENV} overrides the x265 settings"
        ),
    )
    convert_cmd.add_argument("--skip-frames", type=int, default=0, help="drop N leading frames per demo")
    convert_cmd.add_argument("--successful-only", action="store_true")
    convert_cmd.add_argument("--task", default="", help="natural-language task string stored per frame")
    convert_cmd.add_argument(
        "--patient-twin",
        type=Path,
        nargs="+",
        default=None,
        help=(
            "patient twin manifest, for descriptors whose trailing state columns are derived "
            "navigation goals: one per recording, in the order the recordings are given; "
            "defaults to the patient_twin in the run.json beside each recording"
        ),
    )
    convert_cmd.add_argument(
        "--g1-wbc-policy-actions",
        action="store_true",
        help="map a 23D G1 Pink teleop command plus 43D measured state to the 50D G1 policy action contract",
    )

    convert_cmd.add_argument(
        "--g1-joint-order",
        choices=("auto", "sim", "policy"),
        default="auto",
        help=(
            "joint order of the recorded G1 columns: 'sim' (Arena's simulator order, permuted to "
            "GR00T grouped order), 'policy' (already grouped, copied as is), or 'auto' (sim for "
            "recordings with a robot_head_cam observation, i.e. the native Arena runtime)"
        ),
    )

    inspect_cmd = sub.add_parser("inspect", help="summarise a recording")
    inspect_cmd.add_argument("input", type=Path)
    inspect_cmd.add_argument("--segments", action="store_true", help="show per-node frame ranges")

    actions_cmd = sub.add_parser("actions", help="decode the action tensor slot by slot")
    actions_cmd.add_argument("input", type=Path)
    actions_cmd.add_argument("--threshold", type=float, default=0.05, help="joint range to count as motion")
    actions_cmd.add_argument(
        "--embodiment",
        choices=sorted(EMBODIMENT_LAYOUTS),
        default=None,
        help="decode the actions with this embodiment's layout; by default it is read from the recording's "
        "environment name, and an unrecognised one is shown as raw columns",
    )
    return parser


def inspect(path: Path, *, show_segments: bool = False) -> None:
    with h5py.File(str(path), "r") as handle:
        names = demo_names(handle)
        data = handle[DATA_GROUP]
        print(f"{path}: {len(names)} demos")
        for name in names:
            episode = Episode(name, data[name])
            cameras = ", ".join(episode.cameras) or "none"
            flag = "ok " if episode.success else "FAIL"
            summary = (
                f"  {name:<12} {flag} {episode.num_samples:>5} frames  "
                f"actions{episode.actions.shape}  cameras: {cameras}"
            )
            observations = episode.policy_observations
            if observations is not None:
                summary += f"  policy observations{observations.shape}"
            print(summary)
            if show_segments:
                for segment in episode.segments:
                    print(f"      {segment.node:<20} {segment.task_id:<34} [{segment.start}:{segment.end}]")


#: Action-tensor layouts, keyed by recorded action dim so any env sharing the
#: embodiment decodes without being named.
ACTION_LAYOUTS: dict[int, list[tuple[str, int, int]]] = {
    # G1 whole-body: [0:43] joints, [43:46] navigate, [46] base height, [47:50] torso rpy.
    50: [
        ("joints", 0, 43),
        ("navigate_command", 43, 46),
        ("base_height_command", 46, 47),
        ("torso_orientation_rpy_command", 47, 50),
    ],
    # SO-ARM with 6 arm joints + jaw.
    7: [("arm_joints", 0, 6), ("gripper", 6, 7)],
}

#: Layouts that share a width with an embodiment that decodes differently, so the width alone
#: cannot select them. ``panda_phantom`` and ``ultrasound_probe_reach`` also record six values
#: (a relative translation and rotation, no gripper). Keyed by ``--embodiment``.
EMBODIMENT_LAYOUTS: dict[str, tuple[int, list[tuple[str, int, int]]]] = {
    # SO-101 (so101.yaml action_names): 5 arm joints + gripper.
    "so101": (6, [("arm_joints", 0, 5), ("gripper", 5, 6)]),
}

#: Substrings of a recording's environment name that identify an embodiment in ``EMBODIMENT_LAYOUTS``.
EMBODIMENT_ENV_MARKERS = {"so101": ("so101", "soarm", "so_arm")}


def _recorded_embodiment(handle: h5py.File) -> str | None:
    """The embodiment named by the recording's ``env_args`` environment name, if it is a known one."""
    try:
        env_args = json.loads(handle[DATA_GROUP].attrs.get("env_args", "{}"))
    except (ValueError, TypeError):
        return None
    env_name = str(env_args.get("env_name", "")).lower() if isinstance(env_args, dict) else ""
    for embodiment, markers in EMBODIMENT_ENV_MARKERS.items():
        if any(marker in env_name for marker in markers):
            return embodiment
    return None


#: Arena's G1 records ``obs/joint_pos`` and the first 43 action columns in simulator joint order
#: (IsaacLab-Arena ``43dof_joint_space.yaml``: left and right interleaved, hands last). The
#: GR00T G1 checkpoints and Arena's ``Gr00tG1WbcAdapter`` use grouped order
#: (``gr00t_43dof_joint_space.yaml``: legs, waist, left arm, right arm, hands), and the G1
#: modality slices below assume it, so a native recording is permuted by joint name.
G1_SIM_JOINT_ORDER = (
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "waist_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "waist_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
    "left_hand_index_0_joint",
    "left_hand_middle_0_joint",
    "left_hand_thumb_0_joint",
    "right_hand_index_0_joint",
    "right_hand_middle_0_joint",
    "right_hand_thumb_0_joint",
    "left_hand_index_1_joint",
    "left_hand_middle_1_joint",
    "left_hand_thumb_1_joint",
    "right_hand_index_1_joint",
    "right_hand_middle_1_joint",
    "right_hand_thumb_1_joint",
    "left_hand_thumb_2_joint",
    "right_hand_thumb_2_joint",
)

G1_POLICY_JOINT_ORDER = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
    "left_hand_index_0_joint",
    "left_hand_index_1_joint",
    "left_hand_middle_0_joint",
    "left_hand_middle_1_joint",
    "left_hand_thumb_0_joint",
    "left_hand_thumb_1_joint",
    "left_hand_thumb_2_joint",
    "right_hand_index_0_joint",
    "right_hand_index_1_joint",
    "right_hand_middle_0_joint",
    "right_hand_middle_1_joint",
    "right_hand_thumb_0_joint",
    "right_hand_thumb_1_joint",
    "right_hand_thumb_2_joint",
)

_G1_SIM_TO_POLICY = np.array([G1_SIM_JOINT_ORDER.index(name) for name in G1_POLICY_JOINT_ORDER])

#: Camera name that marks a recording made by the native Arena runtime, whose joint columns are in
#: simulator order. Recordings from the pre-v0.10 i4h runtime name the head camera ``head``.
G1_NATIVE_ARENA_CAMERA = "robot_head_cam"


def _g1_columns_in_sim_order(demo: h5py.Group, mode: str) -> bool:
    """Whether this G1 recording's joint columns are in simulator order and need permuting."""
    if mode == "auto":
        return G1_NATIVE_ARENA_CAMERA in camera_keys(demo)
    return mode == "sim"


def _g1_to_policy_joint_order(values: np.ndarray) -> np.ndarray:
    """Permute the 43 joint columns from simulator to GR00T grouped order; keep any WBC tail."""
    if values.shape[-1] not in (43, 50):
        return values
    return np.concatenate([values[..., _G1_SIM_TO_POLICY], values[..., 43:]], axis=-1)


def _g1_policy_order_names(config, names: list[str]) -> list[str]:
    """Relabel descriptor-ordered G1 column names to match :func:`_g1_to_policy_joint_order`."""
    if len(names) not in (43, 50):
        return names
    by_joint = dict(zip(config.joint_names, names[:43]))
    return [by_joint[joint] for joint in G1_POLICY_JOINT_ORDER] + list(names[43:])


G1_WBC_ACTION_NAMES = (
    "navigate_command.x",
    "navigate_command.y",
    "navigate_command.yaw",
    "base_height_command",
    "torso_orientation_rpy_command.roll",
    "torso_orientation_rpy_command.pitch",
    "torso_orientation_rpy_command.yaw",
)


def _column_names(config, kind: str, width: int) -> list[str]:
    """Return truthful column labels for the tensor actually recorded."""
    if kind == "action":
        # A robot can record several controllers with distinct action widths.
        layouts = getattr(config, "extra", {}).get("action_names_by_width", {})
        names = layouts.get(width)
        if names is not None:
            if len(names) != width:
                raise ValueError(f"{config.name}: action_names_by_width[{width}] must contain {width} names")
            return list(names)
    declared = list(getattr(config, f"{kind}_names"))
    if len(declared) == width:
        return declared
    if kind == "action" and len(declared) + len(G1_WBC_ACTION_NAMES) == width:
        return declared + list(G1_WBC_ACTION_NAMES)
    logger.warning(
        "%s descriptor has %s %s names for a %s-D tensor; using positional names",
        config.name,
        len(declared),
        kind,
        width,
    )
    return [f"{kind}_{index}" for index in range(width)]


def _policy_order_names(config, kind: str, width: int, reorder_g1: bool) -> list[str]:
    names = _column_names(config, kind, width)
    return _g1_policy_order_names(config, names) if reorder_g1 else names


def _g1_wbc_policy_actions(actions: np.ndarray, states: np.ndarray | None) -> np.ndarray:
    """Lift G1 Pink teleop commands into the joint-plus-WBC policy contract."""
    if actions.ndim != 2 or actions.shape[1] != 23:
        raise ValueError(f"G1 WBC policy-action mapping requires actions(N, 23), got {actions.shape}")
    if states is None or states.ndim != 2 or states.shape != (actions.shape[0], 43):
        shape = None if states is None else states.shape
        raise ValueError(f"G1 WBC policy-action mapping requires states(N, 43), got {shape}")
    return np.concatenate(
        (
            states,
            actions[:, 16:19],
            actions[:, 19:20],
            actions[:, 20:23],
        ),
        axis=1,
        dtype=np.float32,
    )


def _to_policy_joint_coordinates(values: np.ndarray, config) -> np.ndarray:
    """Map a pure joint-position tensor to the policy's calibrated coordinates."""
    isaaclab_range = config.isaaclab_joint_pos_limit_range
    lerobot_range = config.lerobot_joint_pos_limit_range
    if not isaaclab_range and not lerobot_range:
        return values
    if not isaaclab_range or not lerobot_range:
        raise ValueError(f"{config.name}: both IsaacLab and LeRobot joint ranges are required")
    if values.shape[-1] != len(isaaclab_range):
        return values
    return isaaclab_rad_to_lerobot(values, isaaclab_range, lerobot_range).astype(np.float32)


#: GR00T video keys for G1 cameras whose policy-facing name differs from the
#: recorded one. The N1.6 G1 checkpoints call the head camera ``ego_view``.
#: Native Arena recordings name it after the G1 observation term ``robot_head_cam``;
#: recordings from the pre-v0.10 i4h runtime named it ``head``.
G1_VIDEO_KEYS = {"head": "ego_view", "robot_head_cam": "ego_view"}


def _write_g1_wbc_modality(target: Path, *, cameras: tuple[str, ...]) -> Path:
    """Write the GR00T-specific semantic slices for a converted G1 dataset.

    Video entries are written only for ``cameras``, the ones the recording
    holds: GR00T asserts that every video a modality config requests exists in
    ``info.json``, so an entry for an unrecorded camera breaks the first batch.
    """
    modality = {
        "state": {
            "waist": {"start": 12, "end": 15},
            "left_arm": {"start": 15, "end": 22},
            "right_arm": {"start": 22, "end": 29},
            "left_hand": {"start": 29, "end": 36},
            "right_hand": {"start": 36, "end": 43},
        },
        "action": {
            "left_arm": {"start": 15, "end": 22},
            "right_arm": {"start": 22, "end": 29},
            "left_hand": {"start": 29, "end": 36},
            "right_hand": {"start": 36, "end": 43},
            "navigate_command": {"start": 43, "end": 46},
            "base_height_command": {"start": 46, "end": 47},
        },
        "video": {
            G1_VIDEO_KEYS.get(camera, camera): {"original_key": f"observation.images.{camera}"} for camera in cameras
        },
        "annotation": {
            "human.task_description": {"original_key": "task_index"},
        },
    }
    path = target / "meta" / "modality.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(modality, handle, indent=2)
        handle.write("\n")
    return path


def _write_split_modality(target: Path, *, config, cameras: tuple[str, ...]) -> Path:
    """Write GR00T semantic slices declared by an embodiment descriptor."""
    modality = {
        "state": {name: {"start": start, "end": end} for name, start, end in config.state_split},
        "action": {name: {"start": start, "end": end} for name, start, end in config.action_split},
        "video": {camera: {"original_key": f"observation.images.{camera}"} for camera in cameras},
        "annotation": {
            "human.task_description": {"original_key": "task_index"},
        },
    }
    path = target / "meta" / "modality.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(modality, handle, indent=2)
        handle.write("\n")
    return path


def _split_width(splits: tuple[tuple[str, int, int], ...]) -> int | None:
    """Columns a split set claims, or ``None`` when it is empty or not contiguous from 0."""
    cursor = 0
    for _name, start, end in splits:
        if start != cursor or end <= start:
            return None
        cursor = end
    return cursor if splits else None


def _uses_declared_modality(*, config, state_width: int, action_width: int) -> bool:
    """Whether descriptor splits completely cover the converted tensors."""
    return _split_width(config.state_split) == state_width and _split_width(config.action_split) == action_width


def _require_declarable_modality(*, config, robot: str, state_width: int, action_width: int) -> None:
    """Fail when a descriptor declares GR00T splits that cannot describe the real tensors.

    A descriptor declaring no splits is converting for something other than GR00T and is left
    alone. One declaring splits that do not tile the real width is a contradiction, and the
    behaviour was to write no ``modality.json`` at all and still log success -- so a descriptor
    landing ahead of the code that produces its extra columns yielded a dataset that converted
    cleanly, trained, and read the wrong columns. Nothing that previously produced a usable
    dataset reaches this raise: the cases it catches are the ones that silently produced none.

    Checked before the videos are encoded, because the alternative is finding out at the end.
    """
    if not (config.state_split or config.action_split):
        return
    if _uses_declared_modality(config=config, state_width=state_width, action_width=action_width):
        return
    if _uses_g1_wbc_modality(robot=robot, state_width=state_width, action_width=action_width):
        return

    def claim(splits: tuple[tuple[str, int, int], ...]) -> str:
        width = _split_width(splits)
        return "no contiguous range from 0" if width is None else f"{width} columns"

    raise ValueError(
        f"{config.name}: declared GR00T splits do not describe this recording. "
        f"state_split covers {claim(config.state_split)} against a converted state width of "
        f"{state_width}; action_split covers {claim(config.action_split)} against an action "
        f"width of {action_width}. Splits must start at 0, stay contiguous, and end at the "
        "tensor width. Either the descriptor is ahead of the code that produces the extra "
        "columns, or this recording predates the descriptor."
    )


def _uses_g1_wbc_modality(*, robot: str, state_width: int, action_width: int) -> bool:
    """Whether the converted tensors already match the native G1 WBC policy contract."""
    return robot == "g1" and state_width == 43 and action_width == 50


#: Where the tip trajectory the goal columns are derived from is recorded.
TIP_WORLD_DATASET = "diagnostics/tip_world_m"


def _declares_derived_goal_columns(config) -> bool:
    """Whether this descriptor's trailing state columns are derived navigation goals.

    Keyed on the declared names rather than on the robot name, so a second
    catheter embodiment -- the arm-borne one declares the same five after its
    joints -- is covered without being listed, and an unrelated descriptor that
    happens to be short of its split cannot be silently handed goal columns.
    """
    declared = tuple(getattr(config, "state_names", ()))
    return len(declared) > len(GOAL_COLUMN_NAMES) and declared[-len(GOAL_COLUMN_NAMES) :] == GOAL_COLUMN_NAMES


def _resolve_patient_twin(source: Path, explicit: Path | None) -> Path:
    """The twin whose centerline the goal columns are measured against.

    Typed navigation provenance permits relocation of the same manifest, and
    rejects a conflicting anatomy override. Otherwise native metadata or the
    launcher sidecar selects the patient; older untyped recordings retain their
    explicit-override behavior.
    """
    if explicit is not None:
        from i4h_common.catheter_backend import recording_provenance

        provenance = recording_provenance(source)
        if not explicit.is_file():
            raise ValueError(f"--patient-twin {explicit} does not exist")
        if provenance.get("catheter_backend") is not None:
            import hashlib

            expected = provenance.get("patient_twin_sha256")
            if not provenance.get("patient_twin") or (
                expected and hashlib.sha256(explicit.read_bytes()).hexdigest() != expected
            ):
                raise ValueError("explicit conversion patient conflicts with recorded anatomy provenance")
        return explicit
    from i4h_common.catheter_backend import recording_provenance

    run_json = source.parent / "run.json"
    if not run_json.is_file() and not recording_provenance(source).get("patient_twin"):
        raise ValueError(
            f"{source}: this descriptor derives its trailing state columns from the patient twin, and "
            f"there is no run.json beside the recording to name one. Pass --patient-twin."
        )
    metadata = recording_provenance(source)
    # Expanded/annotated/filtered siblings share the recording's anatomy sidecar.
    # Its recording field identifies the original capture, not an exclusive input.
    recorded = metadata.get("patient_twin")
    if not recorded:
        raise ValueError(
            f"{run_json}: no patient_twin entry, so the route these columns are measured against is "
            f"unknown. Pass --patient-twin."
        )
    resolved = Path(recorded)
    if not resolved.is_file():
        raise ValueError(
            f"{run_json}: records patient_twin {resolved}, which no longer exists. Pass --patient-twin "
            f"to point at where it moved to."
        )
    if metadata.get("patient_twin_sha256"):
        import hashlib

        if hashlib.sha256(resolved.read_bytes()).hexdigest() != metadata["patient_twin_sha256"]:
            raise ValueError(f"{run_json}: conflicting patient anatomy provenance. Pass --patient-twin.")
    return resolved


def _with_goal_columns(name: str, demo: h5py.Group, states: np.ndarray, route: NavigationRoute) -> np.ndarray:
    """``states`` with the five derived navigation goal columns appended.

    Appended rather than recorded because none of the five is reported by an
    actuator: they are facts about the anatomy and the goal. ``joint_names``
    therefore stays at the real joints and a checkpoint trained on either
    catheter scene still finds the drive channels at the offsets it expects.

    Raises when the tip trajectory is absent, rather than padding with zeros. A
    dataset whose goal columns are silently all zero trains and reads the wrong
    thing, which is the failure the modality guard above exists to stop.
    """
    if TIP_WORLD_DATASET not in demo:
        raise ValueError(
            f"{name}: no {TIP_WORLD_DATASET}, so the navigation goal columns this descriptor declares "
            f"cannot be derived. The recording predates the catheter diagnostics."
        )
    tip = np.asarray(demo[TIP_WORLD_DATASET][()], dtype=np.float64)
    if tip.shape[0] != states.shape[0]:
        raise ValueError(
            f"{name}: {TIP_WORLD_DATASET} has {tip.shape[0]} frames against {states.shape[0]} state frames"
        )
    return np.concatenate((states, goal_columns(tip, route)), axis=-1)


def _write_dataset_stats(target: Path, stats: dict) -> Path:
    """Materialize aggregate statistics required by GR00T's LeRobot loader."""
    from lerobot.common.datasets.utils import write_stats

    write_stats(stats, target)
    return target / "meta" / "stats.json"


def _slot(values: np.ndarray, name: str, start: int, end: int) -> str:
    slot = values[:, start:end]
    if slot.size == 0:
        return f"  {name:32s} [{start}:{end}] empty"
    if slot.shape[1] == 1:
        return (
            f"  {name:32s} [{start}:{end}] min={slot.min():.4f} max={slot.max():.4f} "
            f"mean={slot.mean():.4f} std={slot.std():.4f}"
        )
    spread = slot.max(axis=0) - slot.min(axis=0)
    return (
        f"  {name:32s} [{start}:{end}] max={slot.max(axis=0).round(4).tolist()} "
        f"mean={slot.mean(axis=0).round(4).tolist()} max_range={spread.max():.4f}"
    )


def _translation(demo: h5py.Group) -> tuple[float, float, float] | None:
    if "obs/robot_pos" not in demo:
        return None
    pos = demo["obs/robot_pos"][()]
    if pos.ndim < 2 or pos.shape[0] < 2:
        return None
    return float(pos[-1, 0] - pos[0, 0]), float(pos[-1, 1] - pos[0, 1]), float(np.linalg.norm(pos[-1, :2] - pos[0, :2]))


def _moving_joints(demo: h5py.Group, threshold: float) -> list[tuple[int, float, float, float]]:
    # Every recording carries obs/joint_pos (i4h_common.episode); robot_joint_pos is the
    # name some earlier recordings used.
    key = next((k for k in ("obs/joint_pos", "obs/robot_joint_pos") if k in demo), None)
    if key is None:
        return []
    joints = demo[key][()]
    if joints.ndim < 2:
        return []
    spread = joints.max(axis=0) - joints.min(axis=0)
    return [
        (i, float(r), float(joints[0, i]), float(joints[-1, i])) for i, r in enumerate(spread) if float(r) >= threshold
    ]


def actions(path: Path, *, threshold: float = 0.05, embodiment: str | None = None) -> None:
    """Decode the recorded action tensor.

    For when a policy runs but the robot does not move: it separates "the policy
    emitted nothing" from "the policy emitted commands the embodiment ignored",
    which the frame counts in ``inspect`` cannot distinguish.

    Some widths belong to more than one controller, so those layouts are chosen by
    ``embodiment`` (or the recording's environment name), never by width alone.
    """
    with h5py.File(str(path), "r") as handle:
        if DATA_GROUP not in handle:
            print(f"{path}: no {DATA_GROUP}/ group; not a recording")
            return
        embodiment = embodiment or _recorded_embodiment(handle)
        names = demo_names(handle)
        print(f"{path}: {len(names)} demos")
        for name in names:
            demo = handle[DATA_GROUP][name]
            if "actions" not in demo:
                print(f"\n--- {name} ---\n  no actions dataset")
                continue
            values = demo["actions"][()]
            print(f"\n--- {name} ---")
            print(f"  steps: {values.shape[0]}    action dim: {values.shape[1]}")

            layout = ACTION_LAYOUTS.get(values.shape[1])
            if embodiment is not None:
                width, chosen = EMBODIMENT_LAYOUTS[embodiment]
                if width == values.shape[1]:
                    layout = chosen
                else:
                    print(f"  {embodiment} layout needs action_dim={width}, recorded {values.shape[1]}")
            if layout is None:
                spread = (values.max(axis=0) - values.min(axis=0)).max()
                hint = [name for name, (width, _) in EMBODIMENT_LAYOUTS.items() if width == values.shape[1]]
                note = f" (if this is {hint[0]}, pass --embodiment {hint[0]})" if hint else ""
                print(f"  no known layout for action_dim={values.shape[1]}{note}; raw max_range={spread:.4f}")
            else:
                print("  action layout:")
                for slot_name, start, end in layout:
                    if end <= values.shape[1]:
                        print(_slot(values, slot_name, start, end))

            moved = _translation(demo)
            if moved is None:
                print("  world translation: obs/robot_pos missing")
            else:
                dx, dy, total = moved
                walked = "YES" if total > 0.3 else ("partial" if total > 0.1 else "no")
                print(f"  world translation: dx={dx:+.3f} m dy={dy:+.3f} m total={total:.3f} m  walked? {walked}")

            motion = sorted(_moving_joints(demo, threshold), key=lambda t: -t[1])[:8]
            if motion:
                print(f"  joint ranges above {threshold} (top {len(motion)}):")
                for index, spread, first, last in motion:
                    print(f"    joint {index:<3} range={spread:.4f} start={first:+.4f} end={last:+.4f}")
            else:
                print(f"  no joint moved more than {threshold}")


def convert(
    sources: Sequence[Path],
    target: Path,
    *,
    robot: str,
    repo_id: str | None = None,
    fps: int = 30,
    video_codec: str = "h264",
    skip_frames: int = 0,
    successful_only: bool = False,
    task: str = "",
    g1_wbc_policy_actions: bool = False,
    g1_joint_order: str = "auto",
    patient_twin: Path | Sequence[Path] | None = None,
) -> int:
    """Write one LeRobot dataset from one or more recordings.

    Several recordings land in a single dataset rather than one each because
    GR00T's normalization statistics are per-dataset: a channel that never moves
    in the recording it is normalized against gets ``min == max``, and
    ``unnormalize_values_minmax`` has no guard for that, so the policy's output
    on that channel denormalizes to exactly zero however it was trained. Pooling
    the recordings makes the statistics span everything the operator actually
    did. Each recording resolves its own patient twin, given in ``patient_twin``
    in the order of ``sources`` or named in its run.json, so the goal columns stay
    measured against the route that recording was navigated on.

    Returns the number of episodes written.
    """
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.common.datasets.utils import write_info
    from lerobot.common.datasets.video_utils import encode_video_frames

    class _CodecLeRobotDataset(LeRobotDataset):
        """Use the caller-selected codec instead of LeRobot's hard-coded AV1 default."""

        def encode_episode_videos(self, episode_index: int) -> dict:
            x265_params = _x265_params() if video_codec == "hevc" else None
            video_paths = {}
            for key in self.meta.video_keys:
                video_path = self.root / self.meta.get_video_file_path(episode_index, key)
                video_paths[key] = str(video_path)
                if video_path.is_file():
                    continue
                image_dir = self._get_image_file_path(
                    episode_index=episode_index,
                    image_key=key,
                    frame_index=0,
                ).parent
                if x265_params:
                    _encode_video_frames(image_dir, video_path, self.fps, video_codec, {"x265-params": x265_params})
                    continue
                encode_video_frames(
                    image_dir,
                    video_path,
                    self.fps,
                    vcodec=video_codec,
                    overwrite=True,
                )
            return video_paths

    sources = [Path(source) for source in sources]
    if not sources:
        raise ValueError("no recordings to convert")
    absolute_target = Path(os.path.abspath(target))
    if repo_id is not None:
        repo_id = _normalize_repo_id(repo_id)  # idempotent for CLI-normalised ids; guards API callers
        path_id = f"{absolute_target.parent.name}/{absolute_target.name}"
        if repo_id != path_id:
            logger.warning(
                "repo id %s is recorded in meta/info.json and shown by viz.sh; trainers find the dataset "
                "by its path, and openpi names it %s",
                repo_id,
                path_id,
            )
        recorded_id = repo_id
    else:
        recorded_id = _default_repo_id(target)
        if recorded_id is None:
            logger.info(
                "not recording a repo id: %s is not a valid <namespace>/<name>; viz.sh derives one from the path",
                f"local/{absolute_target.name}",
            )
    twins = [Path(patient_twin)] if isinstance(patient_twin, str | Path) else list(patient_twin or ())
    if twins and len(twins) != len(sources):
        raise ValueError(
            f"{len(twins)} --patient-twin manifests for {len(sources)} recordings: one anatomy cannot "
            "describe several recordings, so name one twin per recording, in the same order."
        )

    config = get_robot_config(robot)
    derives_goal_columns = _declares_derived_goal_columns(config)
    target.parent.mkdir(parents=True, exist_ok=True)

    with contextlib.ExitStack() as stack:
        # Every twin is resolved and every recording opened before the output
        # directory is touched and before any video is encoded, because a missing
        # twin is a usage error and finding it out after an hour of encoding is
        # the thing the modality guard was added to stop. With several recordings
        # that matters more, not less: the failure would land after the earlier
        # ones had already been written.
        inputs: list[tuple[Path, NavigationRoute | None, h5py.Group, list[str]]] = []
        for index, source in enumerate(sources):
            route = (
                resolve_navigation_route(_resolve_patient_twin(source, twins[index] if twins else None))
                if derives_goal_columns
                else None
            )
            if route is not None:
                # Named by the run directory: every recording is called
                # demos.hdf5, so the file name alone identifies nothing.
                logger.info(
                    "%s: deriving %s goal columns against a %.0f mm route of %s samples",
                    source.parent.name or source.name,
                    len(GOAL_COLUMN_NAMES),
                    1000.0 * route.total_length_m,
                    len(route.path_world_m),
                )
            handle = stack.enter_context(h5py.File(str(source), "r"))
            data = handle[DATA_GROUP]
            names = demo_names(handle)
            if successful_only:
                names = [n for n in names if bool(data[n].attrs.get("success", False))]
            if not names:
                raise ValueError(f"{source}: nothing to convert")
            inputs.append((source, route, data, names))

        # The first episode of the first recording fixes the feature schema. Every
        # later episode is width-checked against it, so a recording made under a
        # different descriptor fails loudly instead of being silently padded.
        source, route, data, names = inputs[0]
        sample_episode = Episode(names[0], data[names[0]])
        sample_states = sample_episode.states
        sample_actions = sample_episode.actions
        if g1_wbc_policy_actions:
            if robot != "g1":
                raise ValueError("--g1-wbc-policy-actions requires --robot g1")
            sample_actions = _g1_wbc_policy_actions(sample_actions, sample_states)
        sample_states = _to_policy_joint_coordinates(sample_states, config) if sample_states is not None else None
        if route is not None and sample_states is not None:
            sample_states = _with_goal_columns(names[0], data[names[0]], sample_states, route)
        sample_actions = _to_policy_joint_coordinates(sample_actions, config)
        reorder_g1 = robot == "g1" and _g1_columns_in_sim_order(data[names[0]], g1_joint_order)
        if reorder_g1:
            logger.info("%s: permuting G1 joint columns from simulator to GR00T grouped order", source)
            sample_actions = _g1_to_policy_joint_order(sample_actions)
            if sample_states is not None:
                sample_states = _g1_to_policy_joint_order(sample_states)
        action_width = int(sample_actions.shape[-1])
        state_width = int(sample_states.shape[-1]) if sample_states is not None else action_width
        _require_declarable_modality(
            config=config,
            robot=robot,
            state_width=state_width,
            action_width=action_width,
        )
        cameras = camera_keys(data[names[0]])
        features = {
            "observation.state": {
                "dtype": "float32",
                "shape": (state_width,),
                "names": _policy_order_names(config, "state", state_width, reorder_g1),
            },
            "action": {
                "dtype": "float32",
                "shape": (action_width,),
                "names": _policy_order_names(config, "action", action_width, reorder_g1),
            },
        }
        for camera in cameras:
            sample = data[names[0]][f"obs/{camera}"]
            features[f"observation.images.{camera}"] = {
                "dtype": "video",
                "shape": tuple(int(v) for v in sample.shape[1:]),
                "names": ["height", "width", "channel"],
            }

        dataset = _CodecLeRobotDataset.create(
            repo_id=recorded_id or target.name,
            fps=fps,
            root=target,
            features=features,
            use_videos=bool(cameras),
            video_backend=_video_backend(),
        )
        if recorded_id is not None:
            # LeRobot v2.1's info.json has no repo-id field. Record it in meta.info so
            # that create()'s file and every save_episode() rewrite carry it,
            # including a dataset left partial by a failed conversion.
            dataset.meta.info["repo_id"] = recorded_id
            write_info(dataset.meta.info, target)
            logger.info("recorded repo id %s in meta/info.json", recorded_id)

        written = 0
        for source, route, data, names in inputs:
            # Labelled by the run directory rather than "episodes", so a long
            # multi-recording conversion says which one it is working on.
            for name in tqdm(names, desc=source.parent.name or source.name):
                episode = Episode(name, data[name])
                states = episode.states
                actions = episode.actions
                if g1_wbc_policy_actions:
                    actions = _g1_wbc_policy_actions(actions, states)
                states = _to_policy_joint_coordinates(states, config) if states is not None else None
                if route is not None and states is not None:
                    states = _with_goal_columns(name, data[name], states, route)
                actions = _to_policy_joint_coordinates(actions, config)
                if robot == "g1" and _g1_columns_in_sim_order(data[name], g1_joint_order) != reorder_g1:
                    raise ValueError(
                        f"{source}:{name}: joint order differs from the first episode's; convert recordings "
                        "made by the native Arena runtime and by the older i4h runtime separately, or pass "
                        "--g1-joint-order explicitly"
                    )
                if reorder_g1:
                    actions = _g1_to_policy_joint_order(actions)
                    if states is not None:
                        states = _g1_to_policy_joint_order(states)
                actions = actions[skip_frames:]
                states = states[skip_frames:] if states is not None else actions
                if actions.shape[-1] != action_width:
                    raise ValueError(
                        f"{source}:{name}: action width {actions.shape[-1]} differs from the first "
                        f"episode's {action_width}"
                    )
                if states.shape[-1] != state_width:
                    raise ValueError(
                        f"{source}:{name}: state width {states.shape[-1]} differs from the first "
                        f"episode's {state_width}"
                    )
                videos = {c: data[name][f"obs/{c}"][()][skip_frames:] for c in cameras}
                for index in range(len(actions)):
                    frame = {
                        "observation.state": np.asarray(states[index], dtype=np.float32),
                        "action": np.asarray(actions[index], dtype=np.float32),
                    }
                    for camera, video in videos.items():
                        frame[f"observation.images.{camera}"] = video[index]
                    dataset.add_frame(frame, task=task)
                dataset.save_episode()
                written += 1

        from i4h_common.catheter_backend import recording_provenance

        provenance = []
        episode_start = 0
        for index, (source, route, _data, names) in enumerate(inputs):
            provenance.append(
                dict(
                    recording=str(source),
                    **recording_provenance(source),
                    conversion_patient_twin=str(_resolve_patient_twin(source, twins[index] if twins else None))
                    if route is not None
                    else None,
                    episode_start=episode_start,
                    episode_count=len(names),
                    source_demos=names,
                )
            )
            episode_start += len(names)
        (target / "meta" / "source_recordings.json").write_text(json.dumps(provenance, indent=2) + "\n")
        _write_dataset_stats(target, dataset.meta.stats)
        if _uses_declared_modality(
            config=config,
            state_width=state_width,
            action_width=action_width,
        ):
            _write_split_modality(target, config=config, cameras=cameras)
        elif _uses_g1_wbc_modality(
            robot=robot,
            state_width=state_width,
            action_width=action_width,
        ):
            _write_g1_wbc_modality(target, cameras=cameras)
        logger.info("wrote %s episodes from %s recordings to %s", written, len(inputs), target)
        return written


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[dataset] %(message)s")
    # ``convert`` takes a list and the other two a single path, so the existence
    # check is written over a list either way.
    inputs = args.input if isinstance(args.input, list) else [args.input]
    for source in inputs:
        if not source.is_file():
            print(f"error: no recording at {source}")
            return 1
    if args.command == "inspect":
        inspect(args.input, show_segments=args.segments)
        return 0
    if args.command == "actions":
        actions(args.input, threshold=args.threshold, embodiment=args.embodiment)
        return 0
    written = convert(
        inputs,
        args.output,
        robot=args.robot,
        repo_id=args.repo_id,
        fps=args.fps,
        video_codec=args.video_codec,
        skip_frames=args.skip_frames,
        successful_only=args.successful_only,
        task=args.task,
        g1_wbc_policy_actions=args.g1_wbc_policy_actions,
        g1_joint_order=args.g1_joint_order,
        patient_twin=args.patient_twin,
    )
    print(f"wrote {written} episodes to {args.output}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
