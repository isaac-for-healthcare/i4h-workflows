# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""VLM success labelling for recorded episodes.

Offline artifact processing; no ``engine`` dependency.

``--node`` is the capability node-tagged recordings unlock: ask the model
"did the grasp succeed?" over just the grasp frames instead of "did the episode
succeed?" over all of them. A per-episode verdict cannot tell you *which* skill
failed, which is exactly what you need in order to fix anything.

What to show the model is a property of the task, not of this tool. A
placement is judged by where the object ends up (``--judge terminal``, the
default); a scan or sweep is judged by whether the motion happens at all
(``--judge trajectory``), because its end state looks much like its start.
``--camera`` may name several cameras when no single view shows the task. A
scene declares these choices in its manifest's ``annotate`` block;
``--scene <scene or workflow>`` reads them from it, any flag given as well
overrides its field, and ``scripts/e2e/run.sh`` passes them here.

A task whose success needs a state to last, such as a probe resting on a
phantom for most of a scan, names that state with ``--state``. The model is
then asked a yes/no question about it at ``--state-samples`` evenly spaced
instants from the first frame to the last, each shown from every camera, and an
attempt where it holds at fewer than ``--min-fraction`` of them is a FAILURE
without the whole-attempt question being asked. With N instants, a state first
reached at the fraction t of the attempt holds at about N - ceil(t (N - 1))
of them. One question over all the frames left "for most of the attempt" to
the model, which passed probes that touch down only at the very end (NVBug
7066075); the count is now the code's.

Episodes whose sampled frames are identical get one verdict: ``tools/mimic``
copies a source demo's camera frames into each variant and jitters only the
actions, so a second call would grade the same pictures again. The summary
counts verdicts graded by the model apart from those reused this way.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import logging
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import h5py
import numpy as np

from i4h_common.annotate import Annotate
from i4h_common.episode import (
    DATA_GROUP,
    RECORDING_VERSION,
    camera_keys,
    dataset_format_version,
    demo_names,
    from_workflow_runtime,
    read_segments,
    recording_version,
    write_dataset_format_version,
)

logger = logging.getLogger("i4h_tools.annotator")

#: The checkout this tool runs from: ``tools/annotator`` is installed editable from it.
REPO_ROOT = Path(__file__).resolve().parents[4]
SCENE_MANIFESTS = REPO_ROOT / "arena" / "i4h_arena" / "scenes" / "manifest"
WORKFLOWS = REPO_ROOT / "workflows"

DEFAULT_MODEL = os.environ.get("I4H_ANNOTATOR_VLLM_MODEL", "Qwen/Qwen3-VL-8B-Instruct")

#: Frames sampled per camera when ``--frames`` is not given.
DEFAULT_FRAMES = 6
#: Images the default hosted vision models accept in one prompt (a request with more is a 400).
MAX_PROMPT_IMAGES = 8
#: Instants asked about when ``--state`` is given and ``--state-samples`` is not. Each is its own
#: prompt with one image per camera, so the prompt image budget does not limit them.
DEFAULT_STATE_SAMPLES = 8
#: Fewest instants ``--state-samples`` accepts. The instants include the last frame, so a state that shows
#: only there counts 1 of N; at 4 or more that stays at most 25%, not a pass at the default fraction.
MIN_STATE_SAMPLES = 4
#: Fraction of those instants the state must hold at when ``--min-fraction`` is not given.
DEFAULT_MIN_FRACTION = 0.5
#: Shorter side, in pixels, a state question's frames are enlarged to (by a whole factor, bicubic).
#: At 224 px, Qwen3-VL-8B could not tell a probe resting on the phantom from one hovering a few
#: pixels above it; at twice that it could.
STATE_MIN_SIDE = 448

_INTRO = (
    "You are grading a robot manipulation attempt. The images are evenly spaced frames from a single attempt, in order."
)
_CAMERAS = " They come from {count} cameras: each camera's frames follow its label and cover the same instants."
#: How to read the frames, by ``--judge``.
JUDGES = {
    # A placement: the object's final resting place is the evidence.
    "terminal": (
        " Judge completion primarily from the visible terminal state in the final images; use earlier images as"
        " motion context. Successful placement does not require the robot to keep holding the object after"
        " releasing it at the target."
    ),
    # A scan or sweep: the motion is the evidence, and the robot may lift away
    # or hold still once it is done, so the last frame proves little.
    "trajectory": (
        " The task is an action to perform during the attempt rather than a state to leave behind, so judge"
        " whether that action visibly happens across the images. The robot may hold still or withdraw near the"
        " end; that does not undo an action it already completed."
    ),
}
_QUESTION = (
    "\n\nTask: {task}\n\n"
    "Answer with exactly one word — SUCCESS if the task was completed, FAILURE otherwise — "
    "then a newline and one short sentence of justification."
)


def build_prompt(task: str, *, judge: str = "terminal", cameras: int = 1) -> str:
    """The grading instruction for ``task`` over frames from ``cameras`` cameras."""
    if judge not in JUDGES:
        raise ValueError(f"unknown judge {judge!r}; expected one of {sorted(JUDGES)}")
    camera_note = _CAMERAS.format(count=cameras) if cameras > 1 else ""
    return _INTRO + camera_note + JUDGES[judge] + _QUESTION.format(task=task)


#: The single-camera placement prompt, unchanged since the annotator shipped.
PROMPT = build_prompt("{task}")

_STATE_QUESTION = (
    "You are checking a single instant of a robot manipulation attempt. {view}\n\n"
    "Statement: {state}\n\n"
    "Answer with exactly one word: YES if the statement is true at this instant, NO otherwise."
)


def build_state_prompt(state: str, *, cameras: int = 1) -> str:
    """The yes/no question about ``state`` at one instant, shown from ``cameras`` cameras."""
    view = (
        f"The images show that one instant from {cameras} cameras, each after its label."
        if cameras > 1
        else "The image shows that one instant."
    )
    return _STATE_QUESTION.format(view=view, state=state)


def scene_annotate(value: str) -> tuple[Path, Annotate]:
    """The manifest and ``annotate`` block of the scene ``value`` names.

    ``value`` is a scene (``panda_phantom``), a workflow (``ultrasound_liver_scan``, read for
    its ``scene:``), or a scene manifest's path. Recordings do not carry their scene's name
    (Arena stores ``env_args.env_name`` empty), so the caller names it.

    Raises:
        ValueError: If no scene manifest matches, or the scene declares no ``annotate`` block.
    """
    import yaml  # noqa: PLC0415

    from i4h_common.manifest import ManifestError, load_scene_spec  # noqa: PLC0415

    path = Path(value).expanduser()
    if not (path.suffix in {".yaml", ".yml"} or path.is_file()):
        path = SCENE_MANIFESTS / f"{value}.yaml"
        workflow = next(iter(sorted(WORKFLOWS.glob(f"*/{value}.yaml"))), None)
        if not path.is_file() and workflow is not None:
            scene = (yaml.safe_load(workflow.read_text()) or {}).get("scene")
            path = SCENE_MANIFESTS / f"{scene}.yaml"
    if not path.is_file():
        raise ValueError(f"no scene manifest for {value!r}: name a scene in {SCENE_MANIFESTS}, a workflow, or a path")
    try:
        annotate = load_scene_spec(path).annotate
    except ManifestError as exc:
        raise ValueError(str(exc)) from exc
    if annotate is None:
        raise ValueError(f"{path} declares no annotate block; pass --task and the other grading flags")
    return path, annotate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="i4h-annotator", description="Label episodes with a VLM.")
    parser.add_argument(
        "--scene",
        default=None,
        help="grade with the annotate block of this scene's manifest (a scene, a workflow, or a manifest path): "
        "its criterion, cameras, judge, frames, state and min_fraction; flags given as well override them. "
        "The block's min_fraction also applies to a --state given as well; --state '' grades without the "
        "state count. Scenes are looked up in the i4h-workflows checkout "
        "this annotator is installed from (uv run --project tools/annotator); a manifest path works anywhere",
    )
    parser.add_argument("--task", default=None, help="what success looks like, in words (required without --scene)")
    parser.add_argument(
        "--camera",
        action="append",
        default=None,
        help="camera to grade; repeat or comma-separate to show several (default: the first available)",
    )
    parser.add_argument(
        "--judge",
        choices=sorted(JUDGES),
        default=None,
        help="terminal: judge the end state (placements, the default); trajectory: judge whether the action "
        "happens (scans)",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=None,
        help=(
            f"frames sampled per attempt, per camera (default {DEFAULT_FRAMES}; with several cameras, fewer, "
            f"so one prompt holds at most {MAX_PROMPT_IMAGES} images, which the default vision model accepts)"
        ),
    )
    parser.add_argument(
        "--state",
        default=None,
        help="a statement about one instant that must hold for much of the attempt, such as the probe touching "
        "the phantom; asked as a yes/no question at evenly spaced instants from the first frame to the last",
    )
    parser.add_argument(
        "--min-fraction",
        type=float,
        default=None,
        help=f"fraction of those instants --state must hold at, or the attempt fails (default: the --scene "
        f"block's min_fraction, else {DEFAULT_MIN_FRACTION})",
    )
    parser.add_argument(
        "--state-samples",
        type=int,
        default=None,
        help=f"instants --state is asked about, each a prompt of one image per camera; at least {MIN_STATE_SAMPLES} "
        f"(default {DEFAULT_STATE_SAMPLES})",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=os.environ.get("I4H_VLM_URL", "http://localhost:8000/v1"))
    key = parser.add_mutually_exclusive_group()
    key.add_argument("--api-key", default=None, help="API key (default: OPENAI_API_KEY, else EMPTY)")
    key.add_argument(
        "--api-key-file",
        type=Path,
        default=None,
        metavar="PATH",
        help="read the API key from this file, so only its path appears on the command line "
        "(default: OPENAI_API_KEY, else EMPTY)",
    )
    parser.add_argument("--dry-run", action="store_true", help="sample frames and report, without calling the model")
    sub = parser.add_subparsers(dest="command", required=True)

    off = sub.add_parser("offline", help="grade a recording")
    off.add_argument("dataset", type=Path)
    off.add_argument("--node", default=None, help="grade only this workflow node's frames")
    off.add_argument("--write", action="store_true", help="write verdicts back as HDF5 attributes")
    off.add_argument("--filter", type=Path, default=None, help="write a new HDF5 of only the successful episodes")
    return parser


def _encode(frame: np.ndarray, min_side: int = 0) -> str:
    """``frame`` as base64 JPEG, enlarged by a whole factor until its shorter side is at least ``min_side``."""
    from PIL import Image  # noqa: PLC0415

    image = Image.fromarray(frame.astype(np.uint8))
    scale = -(-min_side // min(image.size)) if min_side else 1
    if scale > 1:
        image = image.resize((image.width * scale, image.height * scale), Image.BICUBIC)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode()


class Verdict(NamedTuple):
    """One episode's grade."""

    name: str
    success: bool
    reason: str
    #: The episode whose identical frames earned this verdict; empty when the model graded this one.
    reused_from: str = ""
    #: Fraction of the sampled instants at which ``--state`` held; ``None`` without ``--state``.
    state_fraction: float | None = None


def _sample_indices(length: int, count: int) -> list[int]:
    """``count`` evenly spaced frame indices into ``length`` frames, ascending and distinct.

    A single sample is the last frame: it is the outcome, where frame 0 is only the start.
    """
    if length <= count:
        return list(range(length))
    if count == 1:
        return [length - 1]
    return np.linspace(0, length - 1, count).astype(int).tolist()


def _read_frames(video: h5py.Dataset, count: int, start: int = 0, stop: int | None = None) -> list[np.ndarray]:
    """The sampled frames of ``video[start:stop]``, read without loading the rest of it."""
    start, stop, _ = slice(start, stop).indices(len(video))
    indices = [start + index for index in _sample_indices(stop - start, count)]
    return list(video[indices]) if indices else []


def camera_list(value: str | Sequence[str] | None) -> list[str]:
    """``--camera`` values as names: repeated flags and comma-separated lists both work."""
    if value is None:
        return []
    items = [value] if isinstance(value, str) else list(value)
    return [name.strip() for item in items for name in item.split(",") if name.strip()]


def build_content(task: str, frames: dict[str, list[np.ndarray]], *, judge: str = "terminal") -> list[dict]:
    """One chat message: the instruction, then each camera's frames behind its label."""
    content: list[dict] = [{"type": "text", "text": build_prompt(task, judge=judge, cameras=len(frames))}]
    for name, sampled in frames.items():
        if len(frames) > 1:
            content.append({"type": "text", "text": f"Camera {name}:"})
        content += [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_encode(f)}"}} for f in sampled
        ]
    return content


def build_state_content(state: str, instant: dict[str, np.ndarray]) -> list[dict]:
    """One chat message: the yes/no question, then each camera's frame of one instant."""
    content: list[dict] = [{"type": "text", "text": build_state_prompt(state, cameras=len(instant))}]
    for name, frame in instant.items():
        if len(instant) > 1:
            content.append({"type": "text", "text": f"Camera {name}:"})
        url = f"data:image/jpeg;base64,{_encode(frame, STATE_MIN_SIDE)}"
        content.append({"type": "image_url", "image_url": {"url": url}})
    return content


def _fingerprint(*groups: dict[str, list[np.ndarray]]) -> str:
    digest = hashlib.sha256()
    for index, frames in enumerate(groups):
        if index:
            # Keep "these frames for the verdict" apart from "these for the state count".
            digest.update(f"\0group{index}\0".encode())
        for name, sampled in frames.items():
            digest.update(name.encode())
            for frame in sampled:
                digest.update(np.ascontiguousarray(frame).tobytes())
    return digest.hexdigest()


class EndpointError(RuntimeError):
    """The VLM endpoint could not be reached."""


def _complete(client, model: str, content: list[dict], base_url: str, max_tokens: int) -> str:
    """One VLM call; returns the reply text."""
    import openai  # noqa: PLC0415

    try:
        reply = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": content}], max_tokens=max_tokens, temperature=0.0
        )
    except openai.APIConnectionError as exc:
        cause = exc.__cause__ or exc
        raise EndpointError(
            f"cannot reach the VLM endpoint {base_url or client.base_url} ({cause}); start one with "
            "tools/annotator/scripts/vllm.sh ensure, or set --base-url / I4H_VLM_URL"
        ) from exc
    return (reply.choices[0].message.content or "").strip()


def _ask(client, model: str, content: list[dict], base_url: str = "") -> tuple[bool, str]:
    """One whole-attempt question; returns ``(success, justification)``."""
    text = _complete(client, model, content, base_url, max_tokens=120)
    return text.upper().startswith("SUCCESS"), text.split("\n", 1)[1].strip() if "\n" in text else ""


def _holds(client, model: str, content: list[dict], base_url: str = "") -> bool:
    """One yes/no question about a single instant."""
    return _complete(client, model, content, base_url, max_tokens=8).upper().startswith("YES")


def _count_state(
    client, model: str, state: str, frames: dict[str, list[np.ndarray]], base_url: str = ""
) -> tuple[int, int]:
    """``(held, asked)``: at how many of the sampled instants the model says ``state`` holds."""
    instants = min((len(sampled) for sampled in frames.values()), default=0)
    held = sum(
        _holds(client, model, build_state_content(state, {k: v[i] for k, v in frames.items()}), base_url)
        for i in range(instants)
    )
    return held, instants


def annotate(
    dataset: Path,
    *,
    task: str,
    camera: str | Sequence[str] | None = None,
    node: str | None = None,
    frames: int | None = None,
    judge: str = "terminal",
    state: str = "",
    min_fraction: float | None = None,
    state_samples: int | None = None,
    model: str = DEFAULT_MODEL,
    base_url: str = "http://localhost:8000/v1",
    api_key: str = "EMPTY",
    write: bool = False,
    dry_run: bool = False,
) -> list[Verdict]:
    """Return one :class:`Verdict` per episode.

    With ``state``, an episode where the model says it holds at fewer than
    ``min_fraction`` of ``state_samples`` evenly spaced instants is a FAILURE,
    and the whole-attempt question is asked only of the others.
    """
    if judge not in JUDGES:
        raise ValueError(f"unknown judge {judge!r}; expected one of {sorted(JUDGES)}")
    if frames is not None and frames < 1:
        raise ValueError(f"frames must be at least 1, got {frames}")
    state = " ".join(state.split())
    if not state and (min_fraction is not None or state_samples is not None):
        raise ValueError("--min-fraction and --state-samples need --state")
    if min_fraction is None:
        min_fraction = DEFAULT_MIN_FRACTION
    if not 0 < min_fraction <= 1:
        raise ValueError(f"min_fraction must be above 0 and at most 1, got {min_fraction}")
    if state_samples is None:
        state_samples = DEFAULT_STATE_SAMPLES
    if state_samples < MIN_STATE_SAMPLES:
        raise ValueError(f"state_samples must be at least {MIN_STATE_SAMPLES}, got {state_samples}")
    requested = camera_list(camera)
    if frames is None and len(requested) > MAX_PROMPT_IMAGES:
        raise ValueError(
            f"{len(requested)} cameras cannot share one prompt of at most {MAX_PROMPT_IMAGES} images; "
            f"name at most {MAX_PROMPT_IMAGES} cameras, or pass --frames to take the prompt size on yourself"
        )
    client = None
    if not dry_run:
        from openai import OpenAI  # noqa: PLC0415

        client = OpenAI(base_url=base_url, api_key=api_key)

    results: list[Verdict] = []
    #: Verdict per distinct set of sampled frames, and the demo that earned it.
    graded: dict[str, Verdict] = {}
    unversioned: list[str] = []
    with h5py.File(str(dataset), "a" if write else "r") as handle:
        data = handle[DATA_GROUP]
        # Only the earlier run.sh runtime could record a frame of the next episode.
        runtime_recording = from_workflow_runtime(handle)
        for name in demo_names(handle):
            demo = data[name]
            if runtime_recording and recording_version(demo) < RECORDING_VERSION:
                unversioned.append(name)
            available = camera_keys(demo)
            if not available:
                logger.warning("%s has no camera datasets; skipping", name)
                continue
            keys = requested or available[:1]
            missing = [key for key in keys if key not in available]
            if missing:
                raise KeyError(f"{name}: no camera {missing[0]!r}; have {available}")

            segment = None
            if node:
                segment = next((s for s in read_segments(demo) if s.node == node), None)
                if segment is None:
                    logger.warning("%s has no segment for node %r; skipping", name, node)
                    continue
            # Unless --frames says otherwise, several cameras share one prompt's image budget.
            per_camera = frames if frames is not None else max(1, min(DEFAULT_FRAMES, MAX_PROMPT_IMAGES // len(keys)))
            sampled: dict[str, list[np.ndarray]] = {}
            instants: dict[str, list[np.ndarray]] = {}
            # Only the sampled frames leave the file: a long recording's
            # full video, times every camera, need not fit in memory.
            bounds = (segment.start, segment.end) if segment is not None else (0, None)
            for key in keys:
                sampled[key] = _read_frames(demo[f"obs/{key}"], per_camera, *bounds)
                if state:
                    instants[key] = _read_frames(demo[f"obs/{key}"], state_samples, *bounds)

            if dry_run:
                counts = ", ".join(f"{len(v)} frames from {k}" for k, v in sampled.items())
                if state:
                    asked = min(len(v) for v in instants.values())
                    counts += f"; {asked} instants for the state, at least {min_fraction:.0%} to hold"
                results.append(Verdict(name, False, f"dry-run: {counts} ({judge})"))
                continue

            fingerprint = _fingerprint(sampled, instants)
            source = graded.get(fingerprint)
            if source is None:
                fraction, counted = None, ""
                available_instants = min(len(v) for v in instants.values()) if state else 0
                insufficient = bool(state) and available_instants < MIN_STATE_SAMPLES
                if state and not insufficient:
                    held, asked = _count_state(client, model, state, instants, base_url)
                    fraction = held / asked if asked else 0.0
                    counted = f"the state held at {held}/{asked} sampled instants"
                if insufficient:
                    success, justification = (
                        False,
                        (
                            f"only {available_instants} sampled instants available for the state; "
                            f"at least {MIN_STATE_SAMPLES} required."
                        ),
                    )
                elif fraction is not None and fraction < min_fraction:
                    # Too brief to be the task, whatever one look at all the frames would say.
                    success, justification = False, f"{counted}, under the required {min_fraction:.0%}."
                else:
                    success, justification = _ask(client, model, build_content(task, sampled, judge=judge), base_url)
                    if counted:
                        justification = f"{justification} ({counted})".strip()
                verdict = graded[fingerprint] = Verdict(name, success, justification, state_fraction=fraction)
            else:
                # A mimic variant: its frames are its source's, so the verdict is too.
                logger.info("%s shows the same frames as %s; reusing its verdict", name, source.name)
                verdict = source._replace(name=name, reused_from=source.name)
            results.append(verdict)

            if write:
                attribute = f"vlm_success_{node}" if node else "vlm_success"
                demo.attrs[attribute] = verdict.success
                demo.attrs[f"{attribute}_reason"] = verdict.reason
                if verdict.reused_from:
                    demo.attrs[f"{attribute}_from"] = verdict.reused_from
                elif f"{attribute}_from" in demo.attrs:
                    del demo.attrs[f"{attribute}_from"]
                if verdict.state_fraction is not None:
                    demo.attrs[f"{attribute}_state_fraction"] = verdict.state_fraction
                elif f"{attribute}_state_fraction" in demo.attrs:
                    del demo.attrs[f"{attribute}_state_fraction"]
    if unversioned:
        logger.warning(
            "%d demo(s) predate recording_version %d (%s): one whose episode ended through a termination "
            "term ends on a frame of the next episode; re-record before trusting its final frames",
            len(unversioned),
            RECORDING_VERSION,
            ", ".join(unversioned[:5]) + (", ..." if len(unversioned) > 5 else ""),
        )
    return results


def filter_successful(source: Path, target: Path, results: Sequence[Sequence]) -> int:
    """Write a recording holding only the episodes the model passed.

    Kept demos are renumbered from ``demo_0``. Each records its name in the
    source as ``filtered_from_demo``, and a ``vlm_success*_from`` reference is
    rewritten to the new name of the demo it names.
    """
    keep = [result[0] for result in results if result[1]]
    if not keep:
        raise ValueError("no successful episodes; refusing to write an empty recording")
    renamed = {name: f"demo_{index}" for index, name in enumerate(keep)}
    target.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(str(source), "r") as src, h5py.File(str(target), "w") as dst:
        src_data = src[DATA_GROUP]
        # File-root attributes too, such as Isaac Lab's format_version.
        for key, value in src.attrs.items():
            dst.attrs[key] = value
        dst_data = dst.create_group(DATA_GROUP)
        for key, value in src_data.attrs.items():
            dst_data.attrs[key] = value
        # The copies keep the source's root poses, so they keep its declared
        # format; an undeclared i4h recording is XYZW and is declared so here.
        write_dataset_format_version(dst, dataset_format_version(src))
        for name, new_name in renamed.items():
            demo = _copy(src_data[name], dst_data, new_name)
            demo.attrs["filtered_from_demo"] = name
            for key in [key for key in demo.attrs if key.startswith("vlm_success") and key.endswith("_from")]:
                referenced = demo.attrs[key]
                referenced = referenced.decode() if isinstance(referenced, bytes) else str(referenced)
                if referenced in renamed:
                    demo.attrs[key] = renamed[referenced]
                else:
                    # Its verdict came from a demo this file does not hold; the
                    # old name would point at whichever demo now carries it.
                    del demo.attrs[key]
                    logger.warning("%s: removed %s reference to %s, absent from filtered output", name, key, referenced)
        dst_data.attrs["total"] = len(keep)
        dst_data.attrs["filtered_from"] = str(source)
    logger.info("wrote %s successful demos to %s", len(keep), target)
    return len(keep)


def _copy(src: h5py.Group, dst_parent: h5py.Group, name: str) -> h5py.Group:
    dst = dst_parent.create_group(name)
    for key, value in src.attrs.items():
        dst.attrs[key] = value
    for key, item in src.items():
        if isinstance(item, h5py.Group):
            _copy(item, dst, key)
        else:
            dst.create_dataset(key, data=item[()], dtype=item.dtype)
    return dst


def _resolve_api_key(args: argparse.Namespace, environ: Mapping[str, str]) -> str:
    """``--api-key``, else the ``--api-key-file`` contents, else ``OPENAI_API_KEY``, else ``EMPTY``.

    A key file that cannot be read or is empty is an error, never a silent ``EMPTY``; the
    message names the path and never the contents (NVBug 7074720).
    """
    if args.api_key is not None:
        return args.api_key
    if args.api_key_file is not None:
        try:
            key = Path(args.api_key_file).read_text().strip()
        except OSError as exc:
            raise SystemExit(f"error: --api-key-file {args.api_key_file}: cannot read ({exc.strerror})") from None
        if not key:
            raise SystemExit(f"error: --api-key-file {args.api_key_file} is empty")
        return key
    return environ.get("OPENAI_API_KEY", "EMPTY")


def _apply_scene(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Fill the grading flags the caller left out from ``--scene``'s annotate block (NVBug 7066075)."""
    if args.scene is not None:
        try:
            path, annotate = scene_annotate(args.scene)
        except ValueError as exc:
            parser.error(f"--scene: {exc}")
        args.task = args.task if args.task is not None else (annotate.criterion or None)
        args.camera = args.camera if args.camera is not None else (list(annotate.cameras) or None)
        args.judge = args.judge if args.judge is not None else (annotate.judge or None)
        args.frames = args.frames if args.frames is not None else (annotate.frames or None)
        args.state = args.state if args.state is not None else annotate.state
        # The block's min_fraction is how long the scene's task must hold its state, whatever words
        # name that state, so it applies to a --state given as well; only --state '' (no count) drops it.
        if args.state.strip() and args.min_fraction is None:
            args.min_fraction = annotate.min_fraction or None
        if args.task is None:
            parser.error(f"--scene: {path} declares no criterion; pass --task")
    if args.task is None:
        parser.error("--task is required without --scene")
    args.judge = args.judge or "terminal"
    args.state = args.state or ""


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _apply_scene(args, parser)
    if not args.state.strip() and (args.min_fraction is not None or args.state_samples is not None):
        parser.error("--min-fraction and --state-samples need --state")
    if args.min_fraction is not None and not 0 < args.min_fraction <= 1:
        parser.error(f"--min-fraction must be above 0 and at most 1, got {args.min_fraction}")
    if args.state_samples is not None and args.state_samples < MIN_STATE_SAMPLES:
        parser.error(f"--state-samples must be at least {MIN_STATE_SAMPLES}, got {args.state_samples}")
    logging.basicConfig(level=logging.INFO, format="[annotator] %(message)s")

    cameras = camera_list(args.camera)
    if args.scene is not None:
        state = f' state="{args.state}" min_fraction={args.min_fraction or DEFAULT_MIN_FRACTION}' if args.state else ""
        logger.info(
            "grading as scene %s: judge=%s cameras=%s%s task=%r",
            args.scene,
            args.judge,
            ",".join(cameras) or "(first)",
            state,
            args.task,
        )
    if not args.dataset.is_file():
        print(f"error: no recording at {args.dataset}")
        return 1
    try:
        results = annotate(
            args.dataset,
            task=args.task,
            camera=cameras or None,
            node=args.node,
            frames=args.frames,
            judge=args.judge,
            state=args.state,
            min_fraction=args.min_fraction,
            state_samples=args.state_samples,
            model=args.model,
            base_url=args.base_url,
            api_key="EMPTY" if args.dry_run else _resolve_api_key(args, os.environ),
            write=args.write,
            dry_run=args.dry_run,
        )
    except EndpointError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for verdict in results:
        print(f"{verdict.name:<12} {'SUCCESS' if verdict.success else 'FAILURE'}  {verdict.reason}")
    passed = sum(1 for verdict in results if verdict.success)
    split = ""
    if not args.dry_run:
        # Reused verdicts are mimic variants no model looked at; say how many.
        reused = sum(1 for verdict in results if verdict.reused_from)
        split = f" ({len(results) - reused} graded, {reused} reused)"
    print(f"\n{passed}/{len(results)} succeeded{split}")
    if args.filter is not None:
        kept = filter_successful(args.dataset, args.filter, results)
        print(f"wrote {kept} successful demos to {args.filter}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
