# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the annotator shows the VLM, and how it turns replies into labels (NVBug 6941887)."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import openai
import pytest

from i4h_common.annotate import JUDGES as ANNOTATE_JUDGES
from i4h_common.episode import DATASET_FORMAT_VERSION, RECORDING_VERSION
from i4h_tools.annotator import cli

#: The prompt every placement task has been graded with; scissor pick-and-place
#: passes 6/6 against it, so the default must not drift.
SHIPPED_PROMPT = (
    "You are grading a robot manipulation attempt. The images are evenly spaced frames "
    "from a single attempt, in order. Judge completion primarily from the visible terminal "
    "state in the final images; use earlier images as motion context. Successful placement "
    "does not require the robot to keep holding the object after releasing it at the target.\n\n"
    "Task: {task}\n\n"
    "Answer with exactly one word — SUCCESS if the task was completed, FAILURE otherwise — "
    "then a newline and one short sentence of justification."
)


class _FakeVLM:
    """Stands in for ``openai.OpenAI``; answers FAILURE for demos whose frames are dark."""

    calls: list[list[dict]] = []
    api_keys: list[str] = []

    def __init__(self, **kwargs) -> None:
        type(self).api_keys.append(kwargs.get("api_key"))
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, *, model, messages, max_tokens, temperature):
        assert temperature == 0.0
        content = messages[0]["content"]
        type(self).calls.append(content)
        verdict = "FAILURE\nThe probe never reaches the phantom." if _dark(content) else "SUCCESS\nThe probe scans."
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=verdict))])


def _dark(content: list[dict]) -> bool:
    import base64
    import io

    from PIL import Image

    image = next(item for item in content if item["type"] == "image_url")
    payload = image["image_url"]["url"].split(",", 1)[1]
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(payload)))).mean() < 64


@pytest.fixture
def vlm(monkeypatch: pytest.MonkeyPatch) -> type[_FakeVLM]:
    _FakeVLM.calls = []
    _FakeVLM.api_keys = []
    monkeypatch.setattr(openai, "OpenAI", _FakeVLM)
    return _FakeVLM


def _video(frames: int, value: int) -> np.ndarray:
    video = np.full((frames, 8, 8, 3), value, dtype=np.uint8)
    video[:, 0, 0, 0] = np.arange(frames)  # distinct frames, so sampling is observable
    return video


def _recording(path: Path, demos: dict[str, dict[str, np.ndarray]]) -> Path:
    with h5py.File(path, "w") as handle:
        data = handle.create_group("data")
        for name, cameras in demos.items():
            demo = data.create_group(name)
            frames = len(next(iter(cameras.values())))
            demo.create_dataset("actions", data=np.zeros((frames, 6), dtype=np.float32))
            demo.attrs["success"] = True
            demo.attrs["recording_version"] = RECORDING_VERSION
            for camera, video in cameras.items():
                demo.create_dataset(f"obs/{camera}", data=video)
        data.attrs["total"] = len(demos)
    return path


def test_the_default_prompt_is_the_shipped_placement_prompt() -> None:
    assert cli.PROMPT == SHIPPED_PROMPT
    assert cli.build_prompt("Put it in the tray") == SHIPPED_PROMPT.format(task="Put it in the tray")


def test_the_trajectory_judge_does_not_ask_for_a_terminal_state() -> None:
    prompt = cli.build_prompt("Scan the phantom", judge="trajectory", cameras=2)

    assert "terminal state" not in prompt
    assert "visibly happens across the images" in prompt
    assert "2 cameras" in prompt
    assert prompt.endswith(SHIPPED_PROMPT.split("{task}")[1])
    assert "Task: Scan the phantom" in prompt


def test_the_annotator_knows_every_judge_a_manifest_may_name() -> None:
    assert set(cli.JUDGES) == set(ANNOTATE_JUDGES)
    with pytest.raises(ValueError, match="unknown judge"):
        cli.build_prompt("x", judge="final")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, []),
        ("wrist", ["wrist"]),
        ("room,wrist", ["room", "wrist"]),
        (["room", "wrist"], ["room", "wrist"]),
        (["room, wrist", "head"], ["room", "wrist", "head"]),
    ],
)
def test_camera_list(value, expected) -> None:
    assert cli.camera_list(value) == expected


def test_one_camera_is_sent_without_labels_and_several_with_them() -> None:
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    single = cli.build_content("t", {"room": [frame, frame]})
    double = cli.build_content("t", {"room": [frame], "wrist": [frame]}, judge="trajectory")

    assert [item["type"] for item in single] == ["text", "image_url", "image_url"]
    assert single[0]["text"] == SHIPPED_PROMPT.format(task="t")
    assert [item.get("text") for item in double if item["type"] == "text"][1:] == ["Camera room:", "Camera wrist:"]
    assert [item["type"] for item in double] == ["text", "text", "image_url", "text", "image_url"]


def test_without_camera_the_first_by_name_is_graded(tmp_path, vlm) -> None:
    # Only the room camera is bright, so a SUCCESS proves it was the one graded.
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"wrist": _video(20, 10), "room": _video(20, 200)}})

    results = cli.annotate(path, task="Put it in the tray")

    assert results == [cli.Verdict("demo_0", True, "The probe scans.")]
    (content,) = vlm.calls
    assert content[0]["text"] == SHIPPED_PROMPT.format(task="Put it in the tray")
    assert sum(item["type"] == "image_url" for item in content) == 6


def test_several_cameras_are_sampled_at_the_same_instants(tmp_path, vlm) -> None:
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"room": _video(30, 200), "wrist": _video(30, 200)}})

    cli.annotate(path, task="Scan", camera="room,wrist", judge="trajectory", frames=4)

    (content,) = vlm.calls
    assert sum(item["type"] == "image_url" for item in content) == 8
    assert "visibly happens across the images" in content[0]["text"]


def test_a_failed_episode_is_still_labelled_failure_and_filtered_out(tmp_path, vlm) -> None:
    path = _recording(
        tmp_path / "r.hdf5",
        {"demo_0": {"wrist": _video(20, 200)}, "demo_1": {"wrist": _video(20, 10)}},
    )

    results = cli.annotate(path, task="Scan", camera="wrist", write=True)
    kept = cli.filter_successful(path, tmp_path / "filtered.hdf5", results)

    assert [(verdict.name, verdict.success) for verdict in results] == [("demo_0", True), ("demo_1", False)]
    assert kept == 1
    with h5py.File(path, "r") as handle:
        assert not handle["data/demo_1"].attrs["vlm_success"]
        assert handle["data/demo_1"].attrs["vlm_success_reason"] == "The probe never reaches the phantom."
    # The source declares no format, as recordings made before the attribute do;
    # the filtered copy must still tell Isaac Lab its root poses are XYZW.
    with h5py.File(tmp_path / "filtered.hdf5", "r") as handle:
        assert handle.attrs["format_version"] == DATASET_FORMAT_VERSION


def test_filtering_keeps_the_source_file_attributes(tmp_path, vlm) -> None:
    """Isaac Lab reads format_version from the file root, so the filtered copy has to carry it."""
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"wrist": _video(20, 200)}})
    with h5py.File(path, "a") as handle:
        handle.attrs["format_version"] = 1

    results = cli.annotate(path, task="Scan", camera="wrist")
    cli.filter_successful(path, tmp_path / "filtered.hdf5", results)

    with h5py.File(tmp_path / "filtered.hdf5", "r") as handle:
        assert handle.attrs["format_version"] == 1


def test_all_failures_refuse_to_write_an_empty_filter(tmp_path, vlm) -> None:
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"wrist": _video(20, 10)}})

    results = cli.annotate(path, task="Scan")

    with pytest.raises(ValueError, match="no successful episodes"):
        cli.filter_successful(path, tmp_path / "filtered.hdf5", results)


def test_mimic_variants_share_their_source_verdict_without_a_second_call(tmp_path, vlm) -> None:
    source, other = _video(20, 200), _video(20, 10)
    path = _recording(
        tmp_path / "r.hdf5",
        {
            "demo_0": {"wrist": source},
            "demo_1": {"wrist": other},
            "demo_2": {"wrist": source.copy()},  # a mimic clone of demo_0
            "demo_3": {"wrist": other.copy()},  # and of demo_1
        },
    )

    results = cli.annotate(path, task="Scan", write=True)

    assert len(vlm.calls) == 2
    assert [verdict.success for verdict in results] == [True, False, True, False]
    assert [verdict.reused_from for verdict in results] == ["", "", "demo_0", "demo_1"]
    with h5py.File(path, "r") as handle:
        assert handle["data/demo_2"].attrs["vlm_success_from"] == "demo_0"
        assert handle["data/demo_3"].attrs["vlm_success_from"] == "demo_1"
        assert "vlm_success_from" not in handle["data/demo_0"].attrs


def test_an_unknown_camera_is_an_error(tmp_path, vlm) -> None:
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"room": _video(5, 200)}})

    with pytest.raises(KeyError, match="no camera 'wrist'"):
        cli.annotate(path, task="Scan", camera=["room", "wrist"])


def test_dry_run_reports_what_would_be_sent(tmp_path, vlm) -> None:
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"room": _video(30, 200), "wrist": _video(30, 200)}})

    results = cli.annotate(path, task="Scan", camera="room,wrist", judge="trajectory", dry_run=True)

    assert results == [cli.Verdict("demo_0", False, "dry-run: 4 frames from room, 4 frames from wrist (trajectory)")]
    assert vlm.calls == []


def test_main_accepts_repeated_cameras_and_a_judge(tmp_path, vlm, capsys) -> None:
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"room": _video(12, 200), "wrist": _video(12, 200)}})

    code = cli.main(
        ["--task", "Scan", "--camera", "room", "--camera", "wrist", "--judge", "trajectory", "offline", str(path)]
    )

    assert code == 0
    assert "1/1 succeeded" in capsys.readouterr().out
    (content,) = vlm.calls
    assert [item["text"] for item in content if item["type"] == "text"][1:] == ["Camera room:", "Camera wrist:"]


# -- review of PR 275 ------------------------------------------------------


class _Video:
    """An HDF5 video that records which frames are read, and refuses a whole read."""

    def __init__(self, frames: int) -> None:
        self.video = _video(frames, 200)
        self.reads: list[list[int]] = []

    def __len__(self) -> int:
        return len(self.video)

    def __getitem__(self, key):
        if not isinstance(key, list):
            raise AssertionError(f"read {key!r}; only the sampled frames should be read")
        self.reads.append(key)
        return self.video[key]


def test_only_the_sampled_frames_are_read_from_the_file() -> None:
    video = _Video(1000)

    frames = cli._read_frames(video, 6)

    assert video.reads == [[0, 199, 399, 599, 799, 999]]
    assert [int(frame[0, 0, 0]) for frame in frames] == [0, 199, 143, 87, 31, 231]  # arange(1000) as uint8


def test_a_segment_is_sampled_inside_its_bounds() -> None:
    video = _Video(100)

    cli._read_frames(video, 4, 10, 40)
    cli._read_frames(video, 6, 50, 53)

    assert video.reads == [[10, 19, 29, 39], [50, 51, 52]]


def test_the_summary_separates_graded_from_reused_verdicts(tmp_path, vlm, capsys) -> None:
    source = _video(12, 200)
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"room": source}, "demo_1": {"room": source.copy()}})

    assert cli.main(["--task", "Scan", "offline", str(path)]) == 0

    assert "2/2 succeeded (1 graded, 1 reused)" in capsys.readouterr().out
    assert len(vlm.calls) == 1


def test_filtering_renames_the_demo_a_reused_verdict_points_at(tmp_path, vlm) -> None:
    """Sources demo_0..2 and their mimic variants demo_3..5; demo_1 fails, so the filter renumbers."""
    sources = [_video(20, 200), _video(20, 10), _video(20, 201)]
    demos = {f"demo_{index}": {"wrist": video} for index, video in enumerate(sources)}
    demos.update({f"demo_{index + 3}": {"wrist": video.copy()} for index, video in enumerate(sources)})
    path = _recording(tmp_path / "r.hdf5", demos)

    results = cli.annotate(path, task="Scan", write=True)
    cli.filter_successful(path, tmp_path / "filtered.hdf5", results)

    with h5py.File(tmp_path / "filtered.hdf5", "r") as handle:
        data = handle["data"]
        assert sorted(data) == ["demo_0", "demo_1", "demo_2", "demo_3"]
        origin = {name: data[name].attrs["filtered_from_demo"] for name in data}
        assert origin == {"demo_0": "demo_0", "demo_1": "demo_2", "demo_2": "demo_3", "demo_3": "demo_5"}
        # Old demo_5 reused old demo_2's verdict; old demo_2 is filtered demo_1.
        assert data["demo_3"].attrs["vlm_success_from"] == "demo_1"
        assert data["demo_2"].attrs["vlm_success_from"] == "demo_0"
        assert "vlm_success_from" not in data["demo_0"].attrs


def test_runtime_demos_recorded_before_the_reset_step_rule_are_named(tmp_path, vlm, caplog) -> None:
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"room": _video(5, 200)}, "demo_1": {"room": _video(5, 200)}})
    with h5py.File(path, "a") as handle:
        handle["data"].attrs["workflow"] = "ultrasound_liver_scan"
        del handle["data/demo_1"].attrs["recording_version"]

    with caplog.at_level("WARNING", logger="i4h_tools.annotator"):
        cli.annotate(path, task="Scan", dry_run=True)

    assert "1 demo(s) predate recording_version 1 (demo_1)" in caplog.text


def test_isaac_lab_recordings_are_not_suspected_of_the_reset_step(tmp_path, vlm, caplog) -> None:
    """Isaac Lab writes an episode before resetting it, and stamps no recording_version."""
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"room": _video(5, 200)}})
    with h5py.File(path, "a") as handle:
        handle["data"].attrs["env_args"] = "{}"
        del handle["data/demo_0"].attrs["recording_version"]

    with caplog.at_level("WARNING", logger="i4h_tools.annotator"):
        cli.annotate(path, task="Scan", dry_run=True)

    assert "predate" not in caplog.text


def test_filter_remaps_reused_episode_and_node_verdicts_and_can_be_filtered_again(tmp_path, vlm, caplog) -> None:
    path = _recording(
        tmp_path / "r.hdf5",
        {
            "demo_0": {"wrist": _video(20, 10)},
            "demo_1": {"wrist": _video(20, 200)},
            "demo_2": {"wrist": _video(20, 200)},
            "demo_3": {"wrist": _video(20, 200)},
        },
    )
    results = cli.annotate(path, task="Scan", write=True)
    with h5py.File(path, "a") as handle:
        # A forward reference requires the complete mapping before copying.
        attrs = handle["data/demo_1"].attrs
        attrs["vlm_success_scan"] = True
        attrs["vlm_success_scan_reason"] = "Scanned"
        attrs["vlm_success_scan_from"] = "demo_3"
        attrs = handle["data/demo_3"].attrs
        attrs["vlm_success_grasp"] = False
        attrs["vlm_success_grasp_reason"] = "No grasp"
        attrs["vlm_success_grasp_from"] = "demo_0"
        attrs["vlm_success_other_from"] = "demo_99"
    filtered = tmp_path / "filtered.hdf5"
    assert cli.filter_successful(path, filtered, results) == 3
    with h5py.File(filtered, "r") as handle:
        data = handle["data"]
        assert data["demo_1"].attrs["vlm_success_from"] == "demo_0"
        assert data["demo_2"].attrs["vlm_success_from"] == "demo_0"
        assert data["demo_0"].attrs["vlm_success_scan_from"] == "demo_2"
        assert "vlm_success_grasp_from" not in data["demo_2"].attrs
        assert "vlm_success_other_from" not in data["demo_2"].attrs
        assert not data["demo_2"].attrs["vlm_success_grasp"]
        assert data["demo_2"].attrs["vlm_success_grasp_reason"] == "No grasp"
    assert "demo_0" in caplog.text and "demo_99" in caplog.text
    assert "absent from filtered output" in caplog.text

    surviving_source = tmp_path / "surviving_source.hdf5"
    cli.filter_successful(filtered, surviving_source, [("demo_0", True, ""), ("demo_2", True, "")])
    with h5py.File(surviving_source, "r") as handle:
        assert handle["data/demo_0"].attrs["vlm_success_scan_from"] == "demo_1"
        assert handle["data/demo_1"].attrs["vlm_success_from"] == "demo_0"

    again = tmp_path / "again.hdf5"
    cli.filter_successful(filtered, again, [("demo_1", True, ""), ("demo_2", True, "")])
    with h5py.File(again, "r") as handle:
        for name in ("demo_0", "demo_1"):
            attrs = handle[f"data/{name}"].attrs
            assert "vlm_success_from" not in attrs
            assert attrs["vlm_success"]
            assert attrs["vlm_success_reason"] == "The probe scans."


@pytest.mark.parametrize(
    ("length", "segment", "count", "expected"),
    [
        (30, None, 4, [0, 9, 19, 29]),
        (30, (5, 21), 4, [5, 10, 15, 20]),
        (3, None, 6, [0, 1, 2]),
        (30, (5, 8), 6, [5, 6, 7]),
        (30, (25, 40), 3, [25, 27, 29]),
        (30, (-5, 30), 3, [25, 27, 29]),
        (30, (8, 5), 6, []),
    ],
)
def test_sampling_reads_only_selected_pixels(tmp_path, vlm, monkeypatch, length, segment, count, expected) -> None:
    from i4h_common.episode import Segment, write_segments

    videos = {"room": _video(length, 200), "wrist": _video(length, 150)}
    path = _recording(tmp_path / "r.hdf5", {"demo_0": videos})
    if segment is not None:
        with h5py.File(path, "a") as handle:
            write_segments(handle["data/demo_0"], [Segment("scan", "scan/task", *segment)])

    reads = {key: [] for key in videos}
    getitem = h5py.Dataset.__getitem__

    def bounded_read(dataset, index):
        camera = dataset.name.rsplit("/", 1)[-1]
        if camera in reads:
            assert isinstance(index, list), "must read only sampled indices"
            reads[camera].extend(index)
        return getitem(dataset, index)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", bounded_read)
    content_builder = cli.build_content
    captured = {}

    def capture_content(task, frames, **kwargs):
        captured.update(frames)
        return content_builder(task, frames, **kwargs)

    monkeypatch.setattr(cli, "build_content", capture_content)
    # Empty segments have no images for the pixel-based fake VLM to inspect.
    monkeypatch.setattr(cli, "_ask", lambda *_args: (True, "Scanned"))
    cli.annotate(path, task="Scan", camera="room,wrist", node="scan" if segment else None, frames=count)

    assert reads == {key: expected for key in videos}
    reference = {key: [video[i] for i in expected] for key, video in videos.items()}
    for key in videos:
        np.testing.assert_array_equal(captured[key], reference[key])
    assert cli._fingerprint(captured) == cli._fingerprint(reference)
    assert content_builder("Scan", captured) == content_builder("Scan", reference)


def test_two_cameras_by_default_fit_the_images_a_hosted_model_takes(tmp_path, vlm) -> None:
    """12 images per prompt made the default vision model answer 400 (NVBug 7079727)."""
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"room": _video(30, 200), "wrist": _video(30, 200)}})

    cli.annotate(path, task="Scan", camera="room,wrist")
    cli.annotate(path, task="Scan", camera="room,wrist", frames=6)

    default, explicit = vlm.calls
    assert sum(item["type"] == "image_url" for item in default) == cli.MAX_PROMPT_IMAGES
    assert sum(item["type"] == "image_url" for item in explicit) == 12  # an explicit --frames is honoured


def test_an_unreachable_endpoint_is_a_one_line_error_naming_the_url(tmp_path, monkeypatch, capsys) -> None:
    """The user used to get a 91-line traceback that never said which URL failed (NVBug 7066559)."""
    import httpx

    class _Down:
        def __init__(self, **_kwargs) -> None:
            def refuse(**_kw):
                raise openai.APIConnectionError(request=httpx.Request("POST", "http://127.0.0.1:9/v1"))

            self.chat = SimpleNamespace(completions=SimpleNamespace(create=refuse))

    monkeypatch.setattr(openai, "OpenAI", _Down)
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"room": _video(12, 200)}})

    code = cli.main(["--task", "Scan", "--base-url", "http://127.0.0.1:9/v1", "offline", str(path)])

    err = capsys.readouterr().err
    assert code == 1
    assert err.count("\n") == 1
    assert "http://127.0.0.1:9/v1" in err and "vllm.sh ensure" in err


def test_a_single_frame_per_camera_is_the_final_state(tmp_path, vlm, monkeypatch) -> None:
    """Five cameras share the budget at one frame each; frame 0 would hide the outcome from the judge."""
    names = [f"cam{i}" for i in range(5)]
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {name: _video(30, 200) for name in names}})
    captured = {}
    monkeypatch.setattr(cli, "_ask", lambda _c, _m, content, _u: (captured.update(content=content) or (True, "ok")))
    monkeypatch.setattr(cli, "build_content", lambda task, frames, **_kw: captured.update(frames=frames) or [])

    cli.annotate(path, task="Place it", camera=",".join(names))

    assert all(len(sampled) == 1 for sampled in captured["frames"].values())
    with h5py.File(path, "r") as handle:
        final = handle["data/demo_0/obs/cam0"][29]
    np.testing.assert_array_equal(captured["frames"]["cam0"][0], final)


def test_more_cameras_than_the_image_budget_are_rejected(tmp_path, vlm) -> None:
    names = [f"cam{i}" for i in range(cli.MAX_PROMPT_IMAGES + 1)]
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {name: _video(30, 200) for name in names}})

    with pytest.raises(ValueError, match="cannot share one prompt"):
        cli.annotate(path, task="Place it", camera=",".join(names))
    assert vlm.calls == []


# NVBug 7074720: under the Local Agent the annotate skill passes the vision key's file, not its value.


def _key_args(*argv: str):
    return cli.build_parser().parse_args([*argv, "--task", "t", "offline", "rec.hdf5"])


@pytest.mark.parametrize(
    ("argv", "environ", "expected"),
    [
        (["--api-key", "explicit"], {"OPENAI_API_KEY": "env"}, "explicit"),
        ([], {"OPENAI_API_KEY": "env"}, "env"),
        ([], {}, "EMPTY"),
        ([], {"OPENAI_API_KEY": ""}, ""),
    ],
)
def test_the_api_key_without_a_file_is_resolved_as_before(argv, environ, expected) -> None:
    assert cli._resolve_api_key(_key_args(*argv), environ) == expected
    if not argv:
        assert expected == environ.get("OPENAI_API_KEY", "EMPTY")  # today's default


def test_the_api_key_file_is_read_and_stripped(tmp_path) -> None:
    key_file = tmp_path / "vl-key"
    key_file.write_text("file-key\n")
    assert cli._resolve_api_key(_key_args("--api-key-file", str(key_file)), {"OPENAI_API_KEY": "env"}) == "file-key"


def test_a_key_and_a_key_file_cannot_both_be_given(tmp_path) -> None:
    with pytest.raises(SystemExit) as exc:
        _key_args("--api-key", "k", "--api-key-file", str(tmp_path / "f"))
    assert exc.value.code == 2


@pytest.mark.parametrize("problem", ["missing", "empty", "unreadable"])
def test_a_bad_key_file_is_an_error_naming_only_its_path(tmp_path, problem) -> None:
    key_file = tmp_path / "vl-key"
    if problem == "empty":
        key_file.write_text("\n")
    elif problem == "unreadable":
        if os.geteuid() == 0:
            pytest.skip("root reads a mode-000 file")
        key_file.write_text("secret-file-key")
        key_file.chmod(0)
    with pytest.raises(SystemExit) as exc:
        cli._resolve_api_key(_key_args("--api-key-file", str(key_file)), {"OPENAI_API_KEY": "env"})
    message = str(exc.value.code)
    assert message.startswith(f"error: --api-key-file {key_file}")
    assert ("is empty" in message) if problem == "empty" else ("cannot read" in message)
    assert "secret-file-key" not in message


def test_main_sends_the_key_from_the_key_file(tmp_path, vlm) -> None:
    key_file = tmp_path / "vl-key"
    key_file.write_text("file-key\n")
    path = _recording(tmp_path / "rec.hdf5", {"demo_0": {"cam": _video(8, 200)}})

    assert cli.main(["--task", "Scan", "--api-key-file", str(key_file), "offline", str(path)]) == 0
    assert vlm.api_keys == ["file-key"]


# -- NVBug 7066075: "for most of the attempt" is counted by the code, not inferred by the model ----------


class _ContactVLM:
    """Says SUCCESS to every whole-attempt question, as Qwen3-VL did for probes that touch down only at the
    end, and answers a state question YES when that instant's frames are bright (the probe on the phantom)."""

    whole: list[list[dict]] = []
    instants: list[list[dict]] = []

    def __init__(self, **_kwargs) -> None:
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, *, model, messages, max_tokens, temperature):
        assert temperature == 0.0
        content = messages[0]["content"]
        if content[0]["text"].startswith("You are checking a single instant"):
            type(self).instants.append(content)
            images = [item for item in content if item["type"] == "image_url"]
            reply = "YES" if all(not _dark([image]) for image in images) else "NO"
        else:
            type(self).whole.append(content)
            reply = "SUCCESS\nThe probe visibly makes contact with the phantom."
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])


@pytest.fixture
def contact_vlm(monkeypatch: pytest.MonkeyPatch) -> type[_ContactVLM]:
    _ContactVLM.whole = []
    _ContactVLM.instants = []
    monkeypatch.setattr(openai, "OpenAI", _ContactVLM)
    return _ContactVLM


def _touching_from(frames: int, first: int) -> np.ndarray:
    """A camera whose frames are dark (probe off the phantom) before ``first`` and bright from it on."""
    video = _video(frames, 10)
    video[first:, 1:] = 200
    return video


STATE = "The probe is touching the phantom."


def test_an_attempt_that_only_touches_down_at_the_end_fails_however_the_whole_attempt_is_judged(
    tmp_path, contact_vlm
) -> None:
    """The cut attempts of the report: 40 steps, contact in the last few, and a judge that says SUCCESS."""
    path = _recording(
        tmp_path / "r.hdf5",
        {
            "demo_0": {"room": _touching_from(100, 35), "wrist": _touching_from(100, 35)},  # a real scan
            "demo_1": {"room": _touching_from(40, 35), "wrist": _touching_from(40, 35)},  # cut at 40 steps
        },
    )

    results = cli.annotate(path, task="Scan", camera="room,wrist", judge="trajectory", state=STATE, write=True)

    scan, cut = results
    assert (scan.success, cut.success) == (True, False)
    assert scan.state_fraction == 5 / 8  # instants 0, 14, 28 are before contact
    assert scan.reason == "The probe visibly makes contact with the phantom. (the state held at 5/8 sampled instants)"
    assert cut.state_fraction == 1 / 8  # only the last instant, 39
    assert cut.reason == "the state held at 1/8 sampled instants, under the required 50%."
    # The whole-attempt question is asked only of the attempt that held the state long enough.
    assert len(contact_vlm.whole) == 1
    assert len(contact_vlm.instants) == 16
    with h5py.File(path, "r") as handle:
        assert handle["data/demo_0"].attrs["vlm_success_state_fraction"] == 5 / 8
        assert not handle["data/demo_1"].attrs["vlm_success"]
        assert handle["data/demo_1"].attrs["vlm_success_state_fraction"] == 1 / 8


def test_each_instant_is_one_question_with_every_cameras_frame_of_it(tmp_path, contact_vlm) -> None:
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"room": _video(30, 200), "wrist": _video(30, 200)}})

    cli.annotate(path, task="Scan", camera="room,wrist", judge="trajectory", state=STATE, state_samples=4)

    assert len(contact_vlm.instants) == 4
    for content in contact_vlm.instants:
        assert content[0]["text"] == cli.build_state_prompt(STATE, cameras=2)
        assert [item.get("text") for item in content[1:] if item["type"] == "text"] == ["Camera room:", "Camera wrist:"]
        assert sum(item["type"] == "image_url" for item in content) == 2
    assert "Statement: The probe is touching the phantom." in cli.build_state_prompt(STATE)
    assert "from 2 cameras" in cli.build_state_prompt(STATE, cameras=2)
    # The whole-attempt question is the trajectory prompt it always was.
    (whole,) = contact_vlm.whole
    assert whole[0]["text"] == cli.build_prompt("Scan", judge="trajectory", cameras=2)


@pytest.mark.parametrize(
    ("first", "min_fraction", "success"),
    [(12, 0.5, True), (12, 0.75, False), (16, 0.75, False), (11, 0.75, True), (35, 0.125, True), (35, 0.25, False)],
)
def test_min_fraction_sets_how_long_the_state_must_hold(tmp_path, contact_vlm, first, min_fraction, success) -> None:
    # 8 instants of 40 frames: 0, 5, 11, 16, 22, 27, 33, 39.
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"wrist": _touching_from(40, first)}})

    (verdict,) = cli.annotate(path, task="Scan", judge="trajectory", state=STATE, min_fraction=min_fraction)

    assert verdict.success is success


def test_without_a_state_no_instant_is_asked_about(tmp_path, contact_vlm) -> None:
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"wrist": _touching_from(40, 35)}})

    (verdict,) = cli.annotate(path, task="Scan", judge="trajectory")

    assert verdict == cli.Verdict("demo_0", True, "The probe visibly makes contact with the phantom.")
    assert contact_vlm.instants == []


def test_state_frames_are_enlarged_and_the_whole_attempt_frames_are_not() -> None:
    """At 224 px Qwen3-VL-8B could not see the gap between a hovering probe and the phantom."""
    import base64
    import io

    from PIL import Image

    def size(item: dict) -> tuple[int, int]:
        payload = item["image_url"]["url"].split(",", 1)[1]
        return Image.open(io.BytesIO(base64.b64decode(payload))).size

    frame = np.zeros((224, 224, 3), dtype=np.uint8)
    (state_image,) = [i for i in cli.build_state_content(STATE, {"room": frame}) if i["type"] == "image_url"]
    (whole_image,) = [i for i in cli.build_content("Scan", {"room": [frame]}) if i["type"] == "image_url"]
    (large_image,) = [
        i
        for i in cli.build_state_content(STATE, {"room": np.zeros((480, 640, 3), np.uint8)})
        if i["type"] == "image_url"
    ]

    assert size(state_image) == (448, 448)
    assert size(whole_image) == (224, 224)
    assert size(large_image) == (640, 480)  # already large enough
    assert size({"image_url": {"url": "x," + cli._encode(np.zeros((100, 150, 3), np.uint8), 448)}}) == (750, 500)


def test_mimic_variants_reuse_the_state_count_too(tmp_path, contact_vlm) -> None:
    source = _touching_from(40, 35)
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"wrist": source}, "demo_1": {"wrist": source.copy()}})

    first, variant = cli.annotate(path, task="Scan", state=STATE, write=True)

    assert variant == first._replace(name="demo_1", reused_from="demo_0")
    assert len(contact_vlm.instants) == 8
    with h5py.File(path, "r") as handle:
        assert handle["data/demo_1"].attrs["vlm_success_state_fraction"] == 1 / 8


def test_grading_again_without_a_state_drops_the_old_count(tmp_path, contact_vlm) -> None:
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"wrist": _touching_from(40, 0)}})

    cli.annotate(path, task="Scan", state=STATE, write=True)
    cli.annotate(path, task="Scan", write=True)

    with h5py.File(path, "r") as handle:
        assert "vlm_success_state_fraction" not in handle["data/demo_0"].attrs


def test_dry_run_reports_the_instants_of_the_state_check(tmp_path, contact_vlm) -> None:
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"room": _video(30, 200), "wrist": _video(30, 200)}})

    (verdict,) = cli.annotate(path, task="Scan", camera="room,wrist", judge="trajectory", state=STATE, dry_run=True)

    assert verdict.reason == (
        "dry-run: 4 frames from room, 4 frames from wrist; 8 instants for the state, at least 50% to hold (trajectory)"
    )
    assert contact_vlm.instants == contact_vlm.whole == []


def test_main_passes_the_state_check(tmp_path, contact_vlm, capsys) -> None:
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"wrist": _touching_from(40, 35)}})

    code = cli.main(
        ["--task", "Scan", "--judge", "trajectory", "--state", STATE, "--min-fraction", "0.1", "offline", str(path)]
    )

    assert code == 0
    assert "1/1 succeeded" in capsys.readouterr().out
    assert len(contact_vlm.instants) == cli.DEFAULT_STATE_SAMPLES


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--min-fraction", "0.5"], "need --state"),
        (["--state-samples", "4"], "need --state"),
        (["--state", STATE, "--min-fraction", "0"], "above 0 and at most 1"),
        (["--state", STATE, "--min-fraction", "1.5"], "above 0 and at most 1"),
        (["--state", STATE, "--state-samples", "0"], "at least 4"),
        (["--state", STATE, "--state-samples", "1"], "at least 4"),
        (["--state", STATE, "--state-samples", "3"], "at least 4"),
    ],
)
def test_state_options_are_checked_before_any_call(tmp_path, contact_vlm, capsys, argv, message) -> None:
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"wrist": _video(8, 200)}})

    with pytest.raises(SystemExit) as exc:
        cli.main(["--task", "Scan", *argv, "offline", str(path)])

    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    assert contact_vlm.instants == contact_vlm.whole == []
    with pytest.raises(ValueError, match=message.replace("--state", "")):
        cli.annotate(path, task="Scan", **_annotate_kwargs(argv))


def _annotate_kwargs(argv: list[str]) -> dict:
    names = {"--state": "state", "--min-fraction": "min_fraction", "--state-samples": "state_samples"}
    types = {"state": str, "min_fraction": float, "state_samples": int}
    pairs = dict(zip(argv[::2], argv[1::2], strict=True))
    return {names[key]: types[names[key]](value) for key, value in pairs.items()}


def test_the_fewest_instants_keep_a_last_frame_only_touchdown_a_failure(tmp_path, contact_vlm) -> None:
    """Review of NVBug 7066075: one sample was the last frame, so a touchdown there counted 1/1. The instants
    run from the first frame to the last, and at the minimum of 4 a last-frame-only state counts 1/4."""
    assert cli.MIN_STATE_SAMPLES == 4
    assert cli._sample_indices(40, 4) == [0, 13, 26, 39]
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"wrist": _touching_from(40, 39)}})

    (verdict,) = cli.annotate(path, task="Scan", state=STATE, state_samples=cli.MIN_STATE_SAMPLES)

    assert (verdict.success, verdict.state_fraction) == (False, 1 / 4)
    assert verdict.reason == "the state held at 1/4 sampled instants, under the required 50%."
    assert contact_vlm.whole == []


@pytest.mark.parametrize("frames", [1, 2, 3, 4])
@pytest.mark.parametrize("node", [None, "scan"])
def test_state_requires_enough_actual_instants(tmp_path, contact_vlm, frames, node) -> None:
    from i4h_common.episode import Segment, write_segments

    length = 20 if node else frames
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"wrist": _touching_from(length, 0)}})
    attribute = f"vlm_success_{node}" if node else "vlm_success"
    with h5py.File(path, "a") as handle:
        demo = handle["data/demo_0"]
        if node:
            write_segments(demo, [Segment(node, "scan/task", 5, 5 + frames)])
        # A failed re-grade must also clear an earlier measured fraction.
        demo.attrs[f"{attribute}_state_fraction"] = 1.0

    (verdict,) = cli.annotate(path, task="Scan", state=STATE, node=node, write=True)

    enough = frames >= cli.MIN_STATE_SAMPLES
    assert verdict.success is enough
    assert verdict.state_fraction == (1.0 if enough else None)
    assert len(contact_vlm.instants) == (frames if enough else 0)
    assert len(contact_vlm.whole) == int(enough)
    if not enough:
        assert verdict.reason == f"only {frames} sampled instants available for the state; at least 4 required."
    with h5py.File(path, "r") as handle:
        attrs = handle["data/demo_0"].attrs
        assert bool(attrs[attribute]) is enough
        assert attrs[f"{attribute}_reason"] == verdict.reason
        assert (f"{attribute}_state_fraction" in attrs) is enough


def test_state_requires_enough_instants_from_every_camera(tmp_path, contact_vlm) -> None:
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"room": _video(20, 200), "wrist": _video(3, 200)}})

    (verdict,) = cli.annotate(path, task="Scan", state=STATE, camera="room,wrist")

    assert not verdict.success
    assert verdict.state_fraction is None
    assert verdict.reason == "only 3 sampled instants available for the state; at least 4 required."
    assert contact_vlm.instants == contact_vlm.whole == []


# -- --scene: the manifest's settings for direct calls (NVBug 7066075) --------------------------


@pytest.fixture
def annotate_kwargs(monkeypatch: pytest.MonkeyPatch) -> dict:
    """What main() passes to annotate(), without calling a model."""
    seen: dict = {}

    def fake(dataset, **kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr(cli, "annotate", fake)
    return seen


def _panda_phantom():
    from i4h_common.manifest import load_scene_spec

    return load_scene_spec(cli.SCENE_MANIFESTS / "panda_phantom.yaml").annotate


@pytest.mark.parametrize(
    "scene", ["panda_phantom", "ultrasound_liver_scan", str(cli.SCENE_MANIFESTS / "panda_phantom.yaml")]
)
def test_scene_grades_with_the_manifest_settings(tmp_path, annotate_kwargs, scene) -> None:
    # The bug's direct annotator call graded without the touchdown count #362 added to the manifest.
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"room": _video(8, 200)}})
    expected = _panda_phantom()

    assert cli.main(["--scene", scene, "offline", str(path)]) == 0

    assert annotate_kwargs["task"] == expected.criterion
    assert annotate_kwargs["camera"] == ["room", "wrist"] == list(expected.cameras)
    assert annotate_kwargs["judge"] == expected.judge == "trajectory"
    assert annotate_kwargs["state"] == expected.state and expected.state
    assert annotate_kwargs["min_fraction"] == expected.min_fraction == 0.6
    assert annotate_kwargs["frames"] is None


def test_flags_given_with_scene_override_its_fields(tmp_path, annotate_kwargs) -> None:
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"room": _video(8, 200)}})
    argv = ["--scene", "panda_phantom", "--task", "Scan", "--camera", "wrist", "--judge", "terminal"]

    assert cli.main([*argv, "--frames", "4", "--min-fraction", "0.75", "offline", str(path)]) == 0

    assert (annotate_kwargs["task"], annotate_kwargs["camera"], annotate_kwargs["judge"]) == (
        "Scan",
        ["wrist"],
        "terminal",
    )
    assert (annotate_kwargs["frames"], annotate_kwargs["min_fraction"]) == (4, 0.75)
    assert annotate_kwargs["state"] == _panda_phantom().state


def test_an_empty_state_with_scene_turns_the_count_off(tmp_path, annotate_kwargs) -> None:
    # --state '' grades with the scene's criterion and cameras but without the touchdown count
    # (and so without the block's min_fraction), instead of a usage error.
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"room": _video(8, 200)}})

    assert cli.main(["--scene", "panda_phantom", "--state", "", "offline", str(path)]) == 0

    assert (annotate_kwargs["state"], annotate_kwargs["min_fraction"]) == ("", None)
    assert annotate_kwargs["task"] == _panda_phantom().criterion
    assert annotate_kwargs["camera"] == ["room", "wrist"]


@pytest.mark.parametrize(
    ("flags", "state", "min_fraction"),
    [
        ([], "scene", 0.6),
        (["--state", "scene"], "scene", 0.6),
        (["--state", "The probe is near the phantom."], "The probe is near the phantom.", 0.6),
        (["--min-fraction", "0.9"], "scene", 0.9),
        (["--state", "The probe is near the phantom.", "--min-fraction", "0.3"], "The probe is near the phantom.", 0.3),
        (["--state", ""], "", None),
    ],
    ids=["scene-state", "same-state", "other-state", "min-fraction", "other-state-min-fraction", "no-state"],
)
def test_scene_min_fraction_applies_to_any_counted_state(tmp_path, annotate_kwargs, flags, state, min_fraction) -> None:
    # Review of #367: an explicit --state with --scene used to drop the block's 0.6 for the default
    # 0.5, so 4 of 8 instants passed. The block's min_fraction is the task's, whatever words name the
    # state; only --min-fraction replaces it and only --state '' (no count) drops it.
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"room": _video(8, 200)}})
    scene_state = _panda_phantom().state
    flags = [scene_state if flag == "scene" else flag for flag in flags]

    assert cli.main(["--scene", "panda_phantom", *flags, "offline", str(path)]) == 0

    assert annotate_kwargs["state"] == (scene_state if state == "scene" else state)
    assert annotate_kwargs["min_fraction"] == min_fraction


def test_scene_min_fraction_with_no_state_is_a_usage_error(tmp_path, annotate_kwargs, capsys) -> None:
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"room": _video(8, 200)}})

    with pytest.raises(SystemExit):
        cli.main(["--scene", "panda_phantom", "--state", "", "--min-fraction", "0.6", "offline", str(path)])

    assert "--min-fraction and --state-samples need --state" in capsys.readouterr().err
    assert annotate_kwargs == {}


def test_without_scene_the_defaults_are_unchanged(tmp_path, annotate_kwargs) -> None:
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"room": _video(8, 200)}})

    assert cli.main(["--task", "Scan", "offline", str(path)]) == 0

    assert (annotate_kwargs["judge"], annotate_kwargs["state"], annotate_kwargs["min_fraction"]) == (
        "terminal",
        "",
        None,
    )


def _scene_manifest(tmp_path: Path, name: str, annotate: str = "") -> Path:
    path = tmp_path / f"{name}.yaml"
    path.write_text(f"impl: x:Y\nembodiment: panda\naction_space: ee_pose\ndof: 6\ncameras: [room]\n{annotate}")
    return path


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--scene", "no_such_scene"], "--scene: no scene manifest for 'no_such_scene'"),
        ([], "--task is required without --scene"),
    ],
)
def test_scene_and_task_errors_are_usage_errors(tmp_path, annotate_kwargs, capsys, argv, message) -> None:
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"room": _video(8, 200)}})

    with pytest.raises(SystemExit) as exc:
        cli.main([*argv, "offline", str(path)])

    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    assert annotate_kwargs == {}


def test_a_scene_without_an_annotate_block_or_criterion_needs_task(tmp_path, annotate_kwargs, capsys) -> None:
    path = _recording(tmp_path / "r.hdf5", {"demo_0": {"room": _video(8, 200)}})
    for manifest, message in (
        (_scene_manifest(tmp_path, "bare"), "declares no annotate block"),
        (_scene_manifest(tmp_path, "judged", "annotate:\n  judge: trajectory\n"), "declares no criterion; pass --task"),
    ):
        with pytest.raises(SystemExit):
            cli.main(["--scene", str(manifest), "offline", str(path)])
        assert message in capsys.readouterr().err
    assert cli.main(["--scene", str(manifest), "--task", "Scan", "offline", str(path)]) == 0
    assert (annotate_kwargs["task"], annotate_kwargs["judge"]) == ("Scan", "trajectory")
