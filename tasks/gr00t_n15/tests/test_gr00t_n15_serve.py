# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The N1.5 server loads requests without running code they carry (NVBug 7173595).

GR00T 1.5's ``TorchSerializer.from_bytes`` unpickles every request with
``torch.load(weights_only=False)`` before it looks at the endpoint, so any peer that
reached the port could run code as the user who started the server. These tests run
``serve.main`` on loopback with a stand-in policy, in the gr00t_n15 venv; the light
suite has no torch and skips them::

    NO_ALBUMENTATIONS_UPDATE=1 tasks/gr00t_n15/.venv/bin/python -m pytest tasks/gr00t_n15/tests
"""

from __future__ import annotations

import io
import os
import socket
import sys
import threading
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
zmq = pytest.importorskip("zmq")
np = pytest.importorskip("numpy")
robot = pytest.importorskip("gr00t.eval.robot")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gr00t.eval import service  # noqa: E402

from i4h_tasks.gr00t_n15 import serve  # noqa: E402


class _Policy:
    """Stands in for the checkpoint: records what reached it and answers with numpy actions."""

    def __init__(self) -> None:
        self.received: list[dict] = []

    def get_action(self, observations: dict) -> dict:
        self.received.append(observations)
        return {"action.single_arm": np.zeros((16, 5)), "action.gripper": np.zeros(16)}

    def get_modality_config(self) -> dict:
        return {}


class _Code:
    """Unpickling this runs a shell command, as a crafted request would."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self):
        return os.system, (f"touch {self.marker}",)


def _saved(obj) -> bytes:
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    return buffer.getvalue()


def _request(port: int, payload: bytes) -> bytes:
    context = zmq.Context()
    sock = context.socket(zmq.REQ)
    sock.setsockopt(zmq.RCVTIMEO, 10_000)
    sock.connect(f"tcp://127.0.0.1:{port}")
    try:
        sock.send(payload)
        return sock.recv()
    finally:
        sock.close(linger=0)
        context.term()


@pytest.fixture
def server(monkeypatch):
    """Run ``serve.main`` on loopback with a stand-in policy; yield its port and policy, then stop it."""
    # Recorded so the stock loader is back in place after the test.
    monkeypatch.setattr(service.TorchSerializer, "from_bytes", service.TorchSerializer.__dict__["from_bytes"])
    policy = _Policy()
    monkeypatch.setattr(serve, "load", lambda *_args, **_kwargs: policy)
    started = []

    class _Server(robot.RobotInferenceServer):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            started.append(self)

    monkeypatch.setattr(robot, "RobotInferenceServer", _Server)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    argv = ["scissor_pick_and_place", "--host", "127.0.0.1", "--port", str(port), "--device", "cpu"]
    thread = threading.Thread(target=serve.main, args=(argv,), daemon=True)
    thread.start()
    try:
        yield port, policy
    finally:
        try:
            _request(port, _saved({"endpoint": "kill"}))
        except zmq.Again:
            pass
        thread.join(timeout=10)
        for running in started:
            running.socket.close(linger=0)
            running.context.term()


def test_a_request_cannot_run_code_on_the_server(server, tmp_path: Path) -> None:
    port, policy = server
    marker = tmp_path / "ran"

    reply = _request(port, _saved({"endpoint": "get_action", "data": {"state.single_arm": _Code(marker)}}))

    assert not marker.exists()
    assert reply == b"ERROR"
    assert policy.received == []


def _scissors_request() -> dict:
    """What the Arena client sends for so101_scissors: unbatched, float64 joints in LeRobot units."""
    joints = torch.arange(6, dtype=torch.float64)
    image = torch.full((8, 8, 3), 7, dtype=torch.uint8)
    return {
        "state.single_arm": joints[0:5].reshape(1, -1),
        "state.gripper": joints[5:6].reshape(1, -1),
        "video.room": image.reshape(1, *image.shape),
        "video.wrist": image.reshape(1, *image.shape),
        "annotation.human.task_description": "Grip the scissors and put it into the tray",
    }


def _trocar_request(prompt: str | None) -> dict:
    """What it sends for g1_trocar: views with a batch axis ahead of the time axis, and a list prompt."""
    joints = torch.arange(43, dtype=torch.float32)
    frames = torch.full((2, 8, 8, 3), 7, dtype=torch.uint8)  # one camera across two envs; env 0 is sent
    request = {
        f"state.{part}": joints[start : start + 7].reshape(1, 1, -1)
        for part, start in (("left_arm", 15), ("right_arm", 22), ("left_hand", 29), ("right_hand", 36))
    }
    for key in ("video.room_view", "video.left_wrist_view", "video.right_wrist_view"):
        request[key] = frames[0].reshape(1, 1, *frames[0].shape)
    request["annotation.human.task_description"] = [prompt]
    return request


@pytest.mark.parametrize(
    "data",
    [_scissors_request(), _trocar_request("install trocar from box"), _trocar_request(None)],
    ids=["so101_scissors", "g1_trocar", "g1_trocar_without_prompt"],
)
def test_the_arena_clients_requests_still_reach_the_policy(server, data: dict) -> None:
    port, policy = server

    reply = _request(port, _saved({"endpoint": "get_action", "data": data}))

    actions = torch.load(io.BytesIO(reply), weights_only=True)
    assert sorted(actions) == ["action.gripper", "action.single_arm"]
    (received,) = policy.received
    assert received.keys() == data.keys()
    for key, sent in data.items():
        if torch.is_tensor(sent):
            assert received[key].dtype == sent.numpy().dtype
            np.testing.assert_array_equal(received[key], sent.numpy())
        else:
            assert received[key] == sent


def test_ping_still_answers(server) -> None:
    port, _policy = server

    reply = torch.load(io.BytesIO(_request(port, _saved({"endpoint": "ping"}))), weights_only=True)

    assert reply["status"] == "ok"


# A supplied checkpoint must fit the task before its weights load (NVBug 7048344).


def _n15_checkpoint(root: Path, video: list[str], groups: dict[str, int]) -> Path:
    """GR00T 1.5's ``experiment_cfg/metadata.json``, as the pinned checkpoints carry it."""
    import json

    shaped = {
        name: {"absolute": True, "rotation_type": None, "shape": [width], "continuous": True}
        for name, width in groups.items()
    }
    metadata = {
        "new_embodiment": {
            "statistics": {},
            "modalities": {
                "video": {name: {"resolution": [640, 480], "channels": 3, "fps": 30.0} for name in video},
                "state": shaped,
                "action": shaped,
            },
            "embodiment_tag": "new_embodiment",
        }
    }
    (root / "experiment_cfg").mkdir(parents=True)
    (root / "experiment_cfg" / "metadata.json").write_text(json.dumps(metadata))
    return root


def _trocar_checkpoint(root: Path) -> Path:
    arms = {"left_arm": 7, "right_arm": 7, "left_hand": 7, "right_hand": 7}
    return _n15_checkpoint(root, ["left_wrist_view", "right_wrist_view", "room_view"], arms)


def _scissors_checkpoint(root: Path) -> Path:
    return _n15_checkpoint(root, ["room", "wrist"], {"single_arm": 5, "gripper": 1})


@pytest.fixture
def constructed(monkeypatch) -> list[dict]:
    """Replace GR00T's policy with a recorder of the arguments it was built with."""
    from gr00t.model import policy

    built: list[dict] = []
    monkeypatch.setattr(policy, "Gr00tPolicy", lambda **kwargs: built.append(kwargs) or object())
    return built


def test_another_robots_checkpoint_is_refused_before_weights_load(tmp_path: Path, constructed) -> None:
    from i4h_common.checkpoint_fit import CheckpointMismatch

    ckpt = _trocar_checkpoint(tmp_path / "trocar")

    with pytest.raises(CheckpointMismatch) as raised:
        serve.load("scissor_pick_and_place", str(ckpt), device="cpu")

    message = str(raised.value)
    for part in (str(ckpt), "scissor_pick_and_place", "room_view", "does not match this scene"):
        assert part in message
    assert constructed == []


def test_a_scissors_checkpoint_is_refused_by_the_trocar_task(tmp_path: Path, monkeypatch) -> None:
    from i4h_common.checkpoint_fit import CheckpointMismatch
    from i4h_tasks.gr00t_n15.assemble_trocar.infer import policy as trocar

    loaded: list = []
    monkeypatch.setattr(trocar, "load_assemble_trocar_policy", lambda *args, **kwargs: loaded.append(args) or object())
    ckpt = _scissors_checkpoint(tmp_path / "scissors")

    with pytest.raises(CheckpointMismatch, match=r"assemble_trocar: cameras: the task sends \[left_wrist_view"):
        serve.load("assemble_trocar", str(ckpt), device="cpu")
    assert loaded == []

    serve.load("assemble_trocar", str(_trocar_checkpoint(tmp_path / "trocar")), device="cpu")
    assert len(loaded) == 1


def test_the_scissors_checkpoint_builds_the_policy(tmp_path: Path, constructed) -> None:
    ckpt = _scissors_checkpoint(tmp_path / "scissors")

    serve.load("scissor_pick_and_place", str(ckpt), device="cpu")

    (kwargs,) = constructed
    assert kwargs["model_path"] == str(ckpt)


def test_the_pinned_checkpoint_is_not_inspected(constructed, monkeypatch) -> None:
    """Without --model-path nothing is read or downloaded ahead of GR00T's own load."""
    from i4h_common import checkpoint_fit

    def refuse(*_args):
        raise AssertionError("the default path read checkpoint metadata")

    monkeypatch.setattr(checkpoint_fit, "gr00t_n15_modalities", refuse)

    serve.load("scissor_pick_and_place", None, device="cpu")

    (kwargs,) = constructed
    assert kwargs["model_path"] == "nvidia/SO_ARM_Starter_Gr00t"


def test_main_exits_1_with_the_message_and_no_traceback(tmp_path: Path, constructed, capsys) -> None:
    ckpt = _trocar_checkpoint(tmp_path / "trocar")

    code = serve.main(["scissor_pick_and_place", "--model-path", str(ckpt), "--device", "cpu"])

    err = capsys.readouterr().err
    assert code == 1
    assert f"--checkpoint {ckpt} does not fit gr00t_n15/scissor_pick_and_place" in err
    assert "The checkpoint does not match this scene" in err
    assert "Traceback" not in err
    assert constructed == []
