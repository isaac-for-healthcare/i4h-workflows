# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``local-agent/run.sh start`` stops waiting when the model container dies (NVBug 7048351).

``docker``, ``curl`` and ``id`` are stubs: ``docker inspect`` answers from a list of states, one
per call (the last one repeats; the first after ``STUB_INSPECT_SLEEP`` seconds when set), ``docker run``
records its arguments (NUL-separated, as the launch script spans lines), ``docker info`` and
``docker --version`` answer from
``STUB_SECURITY``/``STUB_VERSION``, ``curl`` answers the health URL with a fixed code, and ``id``
reports uid ``STUB_UID`` (4242 unless set).
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUN_SH = ROOT / "local-agent" / "run.sh"

DOCKER = """#!/bin/sh
case "$1" in
  ps) exit 0 ;;
  inspect)
    n=$(cat "$STUB/inspect_calls" 2>/dev/null || echo 0)
    echo $((n + 1)) > "$STUB/inspect_calls"
    [ "$n" -eq 0 ] && [ -n "${STUB_INSPECT_SLEEP:-}" ] && sleep "$STUB_INSPECT_SLEEP"
    total=$(wc -l < "$STUB/states")
    [ "$n" -ge "$total" ] && n=$((total - 1))
    sed -n "$((n + 1))p" "$STUB/states"
    ;;
  logs) echo "torch.OutOfMemoryError: CUDA out of memory" ;;
  run) printf '%s\\0' "$@" > "$STUB/run_args" ;;
  info) printf '%s\n' "${STUB_SECURITY:-[]}" ;;
  --version) printf '%s\n' "${STUB_VERSION:-Docker version 27.0.0}" ;;
  *) : ;;
esac
"""

# A fixed caller (uid 4242, groups 4242 and 4343) whether CI runs as root or not.
ID = """#!/bin/sh
case "$1" in
  -u|-g) echo "${STUB_UID:-4242}" ;;
  -G) echo "${STUB_UID:-4242} 4343" ;;
  *) exit 1 ;;
esac
"""

CURL = """#!/bin/sh
printf '%s' "$STUB_HEALTH"
"""


def _start(
    tmp_path: Path,
    states: list[str],
    *,
    health: str = "000",
    timeout: int = 600,
    extra_env=None,
    stubs: dict[str, str] | None = None,
):
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "states").write_text("".join(f"{state}\n" for state in states))
    for name, body in (("docker", DOCKER), ("curl", CURL), ("id", ID), *(stubs or {}).items()):
        (stub / name).write_text(body)
        (stub / name).chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("I4H_AGENT_")}
    env.update(
        PATH=f"{stub}:{env['PATH']}",
        HOME=str(tmp_path),
        STUB=str(stub),
        STUB_HEALTH=health,
        I4H_AGENT_PROFILE="nemotron-3.5-lightning",
        I4H_AGENT_GPU="0",
        I4H_AGENT_HF_CACHE=str(tmp_path / "hf"),
        I4H_AGENT_STARTUP_TIMEOUT=str(timeout),
        I4H_AGENT_WARMUP="0",
    )
    env.update(extra_env or {})
    began = time.monotonic()
    result = subprocess.run(
        ["bash", str(RUN_SH), "start"], env=env, capture_output=True, text=True, timeout=60, check=False
    )
    return result, time.monotonic() - began


pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bash is not installed")


@pytest.mark.parametrize("state", ["exited 0", "dead 0", "restarting 1"])
def test_start_stops_waiting_when_the_container_stops(tmp_path, state) -> None:
    result, elapsed = _start(tmp_path, ["running 0", state])

    assert result.returncode == 1
    assert elapsed < 30
    assert f"is {state.split()[0]} after" in result.stderr
    assert "CUDA out of memory" in result.stderr
    assert "timed out" not in result.stderr


def test_start_stops_waiting_when_the_restart_policy_relaunches_a_crash(tmp_path) -> None:
    result, _ = _start(tmp_path, ["running 0", "running 1"])

    assert result.returncode == 1
    assert "is running after 1 restart(s) while loading" in result.stderr
    assert "CUDA out of memory" in result.stderr


def test_start_stops_waiting_when_the_container_is_removed(tmp_path) -> None:
    result, _ = _start(tmp_path, ["running 0", ""])

    assert result.returncode == 1
    assert "no longer exists" in result.stderr


def test_start_reports_ready_from_the_health_url(tmp_path) -> None:
    result, _ = _start(tmp_path, ["running 0"], health="200")

    assert result.returncode == 0, result.stderr
    assert "model ready at" in result.stdout


@pytest.mark.parametrize(
    ("extra_env", "host"),
    [({}, "127.0.0.1"), ({"I4H_AGENT_HOST": "0.0.0.0"}, "0.0.0.0")],
    ids=["default", "I4H_AGENT_HOST"],
)
def test_the_model_server_listens_on_loopback_unless_asked(tmp_path, extra_env, host) -> None:
    # NVBug 7028930: the container shares the host's network, so --host is the host's own bind address.
    result, _ = _start(tmp_path, ["running 0"], health="200", extra_env=extra_env)

    assert result.returncode == 0, result.stderr
    run_args = (tmp_path / "stub" / "run_args").read_text().split("\0")[:-1]
    assert "--network=host" in run_args
    launch = shlex.split(run_args[-1])
    assert "sglang.launch_server" in launch
    assert launch[launch.index("--host") + 1] == host


# NVBug 7209804: the wait set its deadline, then asked docker for the container's state, then polled
# only while SECONDS was below the deadline. When a second boundary passed during that docker call
# (about 3% of runs on a DGX Station, where spawning the stub takes ~31 ms), a 1 s timeout never
# probed the model. A first docker call that takes longer than the whole timeout makes that certain.
@pytest.mark.parametrize("first_inspect_sleep", ["", "1.2"], ids=["fast_docker", "docker_slower_than_the_timeout"])
def test_start_still_times_out_when_the_container_stays_up(tmp_path, first_inspect_sleep) -> None:
    # A positive timeout probes the model at least once: a container still loading keeps the wait going.
    result, elapsed = _start(tmp_path, ["running 0"], timeout=1, extra_env={"STUB_INSPECT_SLEEP": first_inspect_sleep})

    assert result.returncode == 1
    assert "waiting for model (HTTP 000)" in result.stdout
    assert int((tmp_path / "stub" / "inspect_calls").read_text()) >= 2
    assert "timed out waiting for model" in result.stderr
    assert "error: model server container" not in result.stderr
    # The last sleep stops at the deadline instead of a full 10 s poll interval.
    assert elapsed < 8, elapsed


def _snapshot(tmp_path: Path, *files: str) -> None:
    snap = tmp_path / "hf" / "hub" / "models--org--model" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    for name in files:
        (snap / name).write_text("{}")


@pytest.mark.parametrize(
    ("files", "offline"),
    [
        (("model.safetensors", "config.json", "tokenizer.json"), True),
        (("model.safetensors", "tokenizer.json"), False),  # no config.json
        (("model.safetensors", "config.json"), False),  # no tokenizer
        (("config.json", "tokenizer.json"), False),  # no weights
    ],
)
def test_offline_mode_needs_a_snapshot_the_server_can_load_without_the_network(tmp_path, files, offline) -> None:
    _snapshot(tmp_path, *files)
    env = {"I4H_AGENT_MODEL": "org/model", "I4H_AGENT_HF_OFFLINE": "auto"}

    result, _ = _start(tmp_path, ["running 0"], health="200", extra_env=env)

    assert result.returncode == 0, result.stderr
    assert ("using Hugging Face offline mode" in result.stdout) is offline
    assert ("cached model is incomplete" in result.stdout) is not offline


def _write_agent_config(tmp_path: Path, **extra_env: str) -> tuple[subprocess.CompletedProcess, Path]:
    """Run run.sh's write_opencode_config alone, with config.env sourced and only extra_env's I4H_AGENT_* set."""
    import re

    source = RUN_SH.read_text()
    function = re.search(r"^write_opencode_config\(\) \{.*?^\}\n", source, re.S | re.M).group(0)
    root = tmp_path / "agent"
    root.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("I4H_AGENT_")}
    env.update(HOME=str(tmp_path), I4H_AGENT_HF_CACHE=str(tmp_path / "hf"))
    env.setdefault("I4H_AGENT_PROFILE", "nemotron-3.5-lightning")
    env.update(extra_env)
    script = (
        f'ROOT="{root}"; source "{ROOT}/local-agent/config.env"; is_remote() {{ return 1; }}; '
        f"API_BASE=http://x/v1; {function}\nwrite_opencode_config served"
    )
    done = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=60, check=False)
    return done, root


def _agent_config(root: Path) -> dict:
    import json

    return json.loads((root / "opencode.json").read_text())


def test_the_agent_config_denies_directories_it_was_not_given(tmp_path) -> None:
    done, root = _write_agent_config(tmp_path, I4H_AGENT_ALLOWED_DIRS="/data/runs:/data/cache/")
    assert done.returncode == 0, done.stderr
    external = _agent_config(root)["permission"]["external_directory"]
    assert external["*"] == "deny"
    assert external["/data/runs/**"] == "allow" and external["/data/cache/**"] == "allow"
    assert external[f"{tmp_path}/.cache/**"] == "allow"
    assert external[f"{root}/**"] == "allow"


# NVBug 7176732: a long --continue chain sent 242586 input + 20480 output tokens to a 262144-token
# SGLang window. OpenCode compacts only once the previous request reaches its threshold, so the
# config must leave room below the window for the tool outputs the next request adds.
def _opencode_compaction_threshold(cfg: dict) -> int:
    """Token count of a request at which OpenCode 1.19.3/1.19.6 compacts the session.

    Mirrors SessionCompaction usable():
        out = min(limit.output, 32000)
        reserved = compaction.reserved if present else min(20000, out)
        threshold = max(0, limit.input - reserved) if limit.input else max(0, context - out)
    """
    limit = cfg["provider"]["local"]["models"]["served"]["limit"]
    out = min(limit["output"], 32000)
    reserved = cfg.get("compaction", {}).get("reserved", min(20000, out))
    if limit.get("input"):
        return max(0, limit["input"] - reserved)
    return max(0, limit["context"] - out)


@pytest.mark.parametrize(
    ("profile", "context", "output", "input_limit", "trigger"),
    [
        ("nemotron-3.5-lightning", 262144, 20480, 241664, 208896),
        ("nemotron-3.5-lightning-dgx-spark-bf16", 262144, 20480, 241664, 208896),
        ("nemotron-3.5-lightning-nvfp4", 262144, 20480, 241664, 208896),
        ("nvidia-hosted", 202752, 16384, 186368, 153600),
    ],
)
def test_the_agent_config_compacts_before_a_request_can_overflow(
    tmp_path, profile, context, output, input_limit, trigger
) -> None:
    extra = {"I4H_AGENT_PROFILE": profile}
    if profile == "nvidia-hosted":
        extra["I4H_AGENT_API_KEY"] = "dummy"
    done, root = _write_agent_config(tmp_path, **extra)
    assert done.returncode == 0, done.stderr
    cfg = _agent_config(root)
    assert cfg["provider"]["local"]["models"]["served"]["limit"] == {
        "context": context,
        "input": input_limit,
        "output": output,
    }
    # Only the reserve: OpenCode's own compaction.auto default (true) and a user's override still apply.
    assert cfg["compaction"] == {"reserved": 32768}
    assert "auto" not in cfg["compaction"]
    assert _opencode_compaction_threshold(cfg) == trigger
    if context == 262144:
        # The bug: a step that reached 235000 tokens, then 7586 tokens of tool output, made the next
        # request 242586 + 20480 > 262144. OpenCode must compact after the 235000-token step.
        assert 242586 + output > context
        assert _opencode_compaction_threshold(cfg) <= 235000


def test_compaction_reserved_zero_keeps_the_pre_fix_trigger(tmp_path) -> None:
    done, root = _write_agent_config(tmp_path, I4H_AGENT_COMPACTION_RESERVED="0")
    assert done.returncode == 0, done.stderr
    cfg = _agent_config(root)
    assert cfg["compaction"] == {"reserved": 0}
    assert _opencode_compaction_threshold(cfg) == 262144 - 20480


@pytest.mark.parametrize(("max_model_len", "reserved"), [("32768", 3072), ("65536", 11264)])
def test_a_small_window_override_still_starts(tmp_path, max_model_len, reserved) -> None:
    done, root = _write_agent_config(tmp_path, I4H_AGENT_MAX_MODEL_LEN=max_model_len)
    assert done.returncode == 0, done.stderr
    cfg = _agent_config(root)
    assert cfg["compaction"] == {"reserved": reserved}
    threshold = _opencode_compaction_threshold(cfg)
    assert threshold == int(max_model_len) - 20480 - reserved
    assert threshold > 0


def _assert_no_config_left(root: Path) -> None:
    assert not (root / "opencode.json").exists()
    assert not list(root.glob(".opencode.json.*"))


@pytest.mark.parametrize("reserved", ["abc", "-1", str(241664 // 2 + 1)])
def test_an_invalid_compaction_reserve_stops_the_agent(tmp_path, reserved) -> None:
    done, root = _write_agent_config(tmp_path, I4H_AGENT_COMPACTION_RESERVED=reserved)
    assert done.returncode != 0
    assert "I4H_AGENT_COMPACTION_RESERVED" in done.stderr
    assert "Traceback" not in done.stderr
    _assert_no_config_left(root)


def test_an_output_limit_at_or_above_the_window_stops_the_agent(tmp_path) -> None:
    done, root = _write_agent_config(tmp_path, I4H_AGENT_OUTPUT_LIMIT="262144")
    assert done.returncode != 0
    assert "I4H_AGENT_OUTPUT_LIMIT" in done.stderr
    assert "Traceback" not in done.stderr
    _assert_no_config_left(root)


# NVBug 7035666: the SGLang container ran as root with the cache mounted under /root, so the
# model folders it downloaded into the user's Hugging Face cache were root-owned.
def _run_args(tmp_path: Path, extra_env=None) -> tuple[list[str], str]:
    result, _ = _start(tmp_path, ["running 0"], health="200", extra_env=extra_env)
    assert result.returncode == 0, result.stderr
    return (tmp_path / "stub" / "run_args").read_text().split("\0")[:-1], result.stdout + result.stderr


def _follows(args: list[str], flag: str, value: str) -> bool:
    return any(a == flag and b == value for a, b in zip(args, args[1:], strict=False))


def _assert_runs_as_caller(args: list[str], cache: Path, uid: str = "4242:4242") -> None:
    assert _follows(args, "--user", uid), args
    assert _follows(args, "-v", f"{cache}:/hf-home"), args
    assert _follows(args, "-e", "HF_HOME=/hf-home") and _follows(args, "-e", "HOME=/tmp"), args
    assert not any("/root/.cache" in arg for arg in args), args


def _assert_old_invocation(args: list[str], cache: Path) -> None:
    assert "--user" not in args, args
    assert _follows(args, "-v", f"{cache}:/root/.cache/huggingface"), args
    assert _follows(args, "-e", "HF_HOME=/root/.cache/huggingface"), args
    assert "/hf-home" not in " ".join(args), args


def test_the_model_server_runs_as_the_caller(tmp_path) -> None:
    args, _ = _run_args(tmp_path)

    assert (tmp_path / "hf").is_dir()
    _assert_runs_as_caller(args, tmp_path / "hf")
    assert _follows(args, "--group-add", "4343"), args


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write any directory")
def test_an_unwritable_cache_falls_back_to_the_old_invocation(tmp_path) -> None:
    hub = tmp_path / "hf" / "hub"
    hub.mkdir(parents=True)
    hub.chmod(0o555)
    try:
        args, output = _run_args(tmp_path)
    finally:
        hub.chmod(0o755)

    _assert_old_invocation(args, tmp_path / "hf")
    assert "not writable" in output
    assert "sudo chown -R 4242:4242" in output


@pytest.mark.parametrize(
    "extra_env",
    [
        {"STUB_UID": "0"},
        {"STUB_SECURITY": '["name=seccomp,profile=builtin","name=userns"]'},
        {"STUB_VERSION": "podman version 5.0"},
    ],
    ids=["root-caller", "userns-docker", "podman"],
)
def test_root_caller_and_mapping_engines_keep_the_image_user(tmp_path, extra_env) -> None:
    args, _ = _run_args(tmp_path, extra_env)

    _assert_old_invocation(args, tmp_path / "hf")


@pytest.mark.parametrize(("setting", "user"), [("image", None), ("1000:1000", "1000:1000")], ids=["image", "uid-gid"])
def test_docker_user_override(tmp_path, setting, user) -> None:
    args, _ = _run_args(tmp_path, {"I4H_AGENT_DOCKER_USER": setting})

    if user is None:
        _assert_old_invocation(args, tmp_path / "hf")
    else:
        _assert_runs_as_caller(args, tmp_path / "hf", uid=user)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write any directory")
@pytest.mark.parametrize(
    ("files", "as_caller"),
    [
        (("model.safetensors", "config.json", "tokenizer.json"), True),  # served offline: nothing to write
        (("config.json", "tokenizer.json"), False),  # the download resumes into the root-owned folder
    ],
    ids=["complete", "incomplete"],
)
def test_a_root_owned_model_folder_forces_root_only_when_the_server_downloads(tmp_path, files, as_caller) -> None:
    # The spark-0065 state: the cache and hub/ are the user's, the model folder is not writable.
    _snapshot(tmp_path, *files)
    model = tmp_path / "hf" / "hub" / "models--org--model"
    dirs = [model, *(d for d in model.rglob("*") if d.is_dir())]
    for d in dirs:
        d.chmod(0o555)
    try:
        args, output = _run_args(tmp_path, {"I4H_AGENT_MODEL": "org/model", "I4H_AGENT_HF_OFFLINE": "auto"})
    finally:
        for d in dirs:
            d.chmod(0o755)

    if as_caller:
        _assert_runs_as_caller(args, tmp_path / "hf")
        assert _follows(args, "-e", "HF_HUB_OFFLINE=1"), args
    else:
        _assert_old_invocation(args, tmp_path / "hf")
        assert "not writable" in output


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write any file")
@pytest.mark.parametrize(
    ("leftover", "weights", "as_caller"),
    [
        (".locks/models--org--model/abc.lock", False, False),
        ("models--org--model/blobs/abc.incomplete", False, False),
        (".locks/models--org--model/abc.lock", True, True),  # served offline: nothing to write
    ],
    ids=["lock-file", "partial-download", "complete"],
)
def test_a_root_owned_file_in_writable_folders_forces_root_when_the_server_downloads(
    tmp_path, leftover, weights, as_caller
) -> None:
    # Mixed ownership: every folder is the caller's, but an earlier root container left a lock file or an
    # unfinished download that a download resumed as the caller would have to open for writing.
    _snapshot(tmp_path, "config.json", "tokenizer.json", *(("model.safetensors",) if weights else ()))
    path = tmp_path / "hf" / "hub" / leftover
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")
    path.chmod(0o444)

    args, output = _run_args(tmp_path, {"I4H_AGENT_MODEL": "org/model", "I4H_AGENT_HF_OFFLINE": "auto"})

    if as_caller:
        _assert_runs_as_caller(args, tmp_path / "hf")
        assert _follows(args, "-e", "HF_HUB_OFFLINE=1"), args
    else:
        _assert_old_invocation(args, tmp_path / "hf")
        assert f"{path} is not writable" in output


# NVBug 7079723: the BF16 profile reserved 0.85 of whatever GPU it landed on, 216 GiB of a DGX
# Station's only GB300, and the skills sharing that GPU ran out of memory.
GB300_MIB = 256703
RTX_PRO_6000_MIB = 97887


def _nvidia_smi(*totals_mib: int) -> str:
    """nvidia-smi answering the memory query with these totals and recording how it was asked."""
    lines = "".join(f"{total}\n" for total in totals_mib)
    return f"""#!/bin/sh
printf '%s\\n' "$*" >> "$STUB/nvidia_smi_calls"
case "$*" in
  *memory.total*) printf '{lines}' ;;
  *) exit 0 ;;
esac
"""


def _mem_fraction(tmp_path: Path, *totals_mib: int, extra_env=None) -> tuple[str, str]:
    # The stub shadows the host's nvidia-smi; with no totals it answers nothing, as a broken driver does.
    stubs = {"nvidia-smi": _nvidia_smi(*totals_mib)}
    result, _ = _start(tmp_path, ["running 0"], health="200", extra_env=extra_env, stubs=stubs)
    assert result.returncode == 0, result.stderr
    args = (tmp_path / "stub" / "run_args").read_text()
    fraction = args.split("--mem-fraction-static ", 1)[1].split()[0]
    return fraction, result.stdout + result.stderr


def test_a_large_gpu_reserves_what_the_profile_takes_of_a_96_gb_one(tmp_path) -> None:
    fraction, output = _mem_fraction(tmp_path, GB300_MIB)

    assert fraction == "0.32"
    assert 0.32 * GB300_MIB <= 82 * 1024
    assert "reserving 0.32 of GPU 0 instead of the profile's 0.85, at most 82 GiB" in output
    assert "-i 0" in (tmp_path / "stub" / "nvidia_smi_calls").read_text()


def test_a_96_gb_gpu_keeps_the_profile_fraction(tmp_path) -> None:
    fraction, output = _mem_fraction(tmp_path, RTX_PRO_6000_MIB)

    assert fraction == "0.85"
    assert "instead of the profile's" not in output


@pytest.mark.parametrize(
    ("totals", "extra_env", "expected"),
    [
        # An explicit fraction is used as is, even on a GB300.
        ((GB300_MIB,), {"I4H_AGENT_GPU_UTIL": "0.85"}, "0.85"),
        ((GB300_MIB,), {"I4H_AGENT_GPU_UTIL": "0.5", "I4H_AGENT_GPU_MEM_CAP_GIB": "20"}, "0.5"),
        # An empty cap reserves the profile's fraction of any GPU; a smaller cap lowers it further.
        ((GB300_MIB,), {"I4H_AGENT_GPU_MEM_CAP_GIB": ""}, "0.85"),
        ((RTX_PRO_6000_MIB,), {"I4H_AGENT_GPU_MEM_CAP_GIB": "40"}, "0.41"),
        ((GB300_MIB,), {"I4H_AGENT_GPU_MEM_CAP_GIB": "2.51"}, "0.01"),
        # Without an answer from nvidia-smi the profile's fraction stands.
        ((), {}, "0.85"),
        # Tensor parallel over two GPUs: the cap holds on the smaller one.
        ((GB300_MIB, RTX_PRO_6000_MIB), {"I4H_AGENT_GPU": "0,1"}, "0.85"),
    ],
)
def test_the_cap_yields_to_explicit_settings(tmp_path, totals, extra_env, expected) -> None:
    fraction, _ = _mem_fraction(tmp_path, *totals, extra_env=extra_env)

    assert fraction == expected


@pytest.mark.parametrize("profile", ["nemotron-3.5-lightning-dgx-spark-bf16", "nemotron-3.5-lightning-nvfp4"])
def test_a_dgx_spark_keeps_memory_for_isaac_sim(tmp_path, profile) -> None:
    """NVBug 7184853: at 0.78 the model left about 21 GB, and Isaac Sim could often not create its GPU device."""
    fraction, _ = _mem_fraction(tmp_path, extra_env={"I4H_AGENT_PROFILE": profile})

    assert 80 <= float(fraction) * 121.7 <= 83  # GiB: what the same model and context get on a 96 GB GPU


@pytest.mark.parametrize("cap", ["0", "0.0", "0.1", "1", "2.5"])
def test_a_cap_that_rounds_to_zero_stops_before_starting_the_server(tmp_path, cap) -> None:
    result, _ = _start(
        tmp_path,
        ["running 0"],
        health="200",
        extra_env={"I4H_AGENT_GPU_MEM_CAP_GIB": cap},
        stubs={"nvidia-smi": _nvidia_smi(GB300_MIB)},
    )

    assert result.returncode == 2
    assert f"I4H_AGENT_GPU_MEM_CAP_GIB={cap} is too small" in result.stderr
    assert "increase the cap" in result.stderr
    assert not (tmp_path / "stub" / "run_args").exists()


def test_an_invalid_cap_stops_start(tmp_path) -> None:
    result, _ = _start(
        tmp_path,
        ["running 0"],
        health="200",
        extra_env={"I4H_AGENT_GPU_MEM_CAP_GIB": "80GB"},
        stubs={"nvidia-smi": _nvidia_smi(GB300_MIB)},
    )

    assert result.returncode == 2
    assert "I4H_AGENT_GPU_MEM_CAP_GIB must be a number of GiB" in result.stderr
    assert not (tmp_path / "stub" / "run_args").exists()


# NVBug 7208602: run as the caller (NVBug 7035666), the SGLang server died on GB300 in its first MoE
# call, because flashinfer links a kernel inside the image's root-owned flashinfer_cubin/cubins.
GUARD = "i4h_pyshadow"


def _launch(args: list[str]) -> str:
    assert args[-3:-1] == ["bash", "-lc"], args
    return args[-1]


def test_a_server_run_as_the_caller_gets_a_writable_flashinfer_cubin(tmp_path) -> None:
    args, _ = _run_args(tmp_path)

    _assert_runs_as_caller(args, tmp_path / "hf")
    launch = _launch(args)
    assert GUARD in launch and 'find_spec("flashinfer_cubin")' in launch
    # The guard runs first, the server last, still through exec.
    assert launch.index(GUARD) < launch.index("exec python3 -m sglang.launch_server")
    assert launch.rstrip().splitlines()[-1].startswith("exec python3 -m sglang.launch_server")


def test_the_prelaunch_hook_runs_after_the_guard_and_before_the_server(tmp_path) -> None:
    args, _ = _run_args(tmp_path, {"I4H_AGENT_PRELAUNCH": "echo hook"})

    launch = _launch(args)
    assert launch.index(GUARD) < launch.index("echo hook; exec python3 -m sglang.launch_server")


@pytest.mark.parametrize(
    "extra_env",
    [
        {"STUB_UID": "0"},
        {"I4H_AGENT_DOCKER_USER": "image"},
        {"STUB_SECURITY": '["name=seccomp,profile=builtin","name=rootless"]'},
        {"STUB_VERSION": "podman version 5.0"},
    ],
    ids=["root-caller", "image", "rootless-docker", "podman"],
)
def test_a_server_run_as_the_image_user_starts_as_before(tmp_path, extra_env) -> None:
    args, _ = _run_args(tmp_path, extra_env)

    _assert_old_invocation(args, tmp_path / "hf")
    launch = _launch(args)
    assert GUARD not in launch
    assert launch.startswith("exec python3 -m sglang.launch_server")


def _guard_script() -> str:
    import re

    source = RUN_SH.read_text()
    function = re.search(r"^writable_flashinfer_cubin\(\) \{.*?^\}\n", source, re.S | re.M).group(0)
    return subprocess.run(
        ["bash", "-c", f"{function}\nwritable_flashinfer_cubin"], capture_output=True, text=True, check=True
    ).stdout


def _fake_flashinfer_cubin(site: Path, *, writable: bool) -> Path:
    # flashinfer_cubin's own layout: CUBIN_DIR = Path(__file__).parent / "cubins".
    package = site / "flashinfer_cubin"
    cubins = package / "cubins" / "abc"
    cubins.mkdir(parents=True)
    (cubins / "kernel.cubin").write_bytes(b"\x7fELF-cubin")
    (package / "__init__.py").write_text(
        "from pathlib import Path\nCUBIN_DIR = Path(__file__).parent / 'cubins'\n"
        "def get_cubin_dir():\n    return str(CUBIN_DIR)\n"
    )
    if not writable:
        for d in (package / "cubins", cubins, package):
            d.chmod(0o555)
    return package


# What the first MoE call on GB300 does: link a kernel inside the cubins folder, then read it back.
PROBE = (
    "import os, flashinfer_cubin as f; d = f.get_cubin_dir(); "
    "os.symlink(os.path.join(d, 'abc'), os.path.join(d, 'flashinfer')); "
    "print(d); print(open(os.path.join(d, 'flashinfer', 'kernel.cubin'), 'rb').read().decode())"
)


def _run_guard(tmp_path: Path, site: Path) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(PYTHONPATH=str(site), TMPDIR=str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    script = _guard_script() + f"exec python3 -c {shlex.quote(PROBE)}\n"
    return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=60, check=False)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write any directory")
def test_the_guard_serves_a_writable_copy_of_a_read_only_flashinfer_cubin(tmp_path) -> None:
    site = tmp_path / "site-packages"
    package = _fake_flashinfer_cubin(site, writable=False)
    try:
        done = _run_guard(tmp_path, site)
    finally:
        for d in (package, package / "cubins", package / "cubins" / "abc"):
            d.chmod(0o755)

    shadow = tmp_path / "tmp" / GUARD / "flashinfer_cubin"
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == [str(shadow / "cubins"), "\x7fELF-cubin"]
    assert "NVBug 7208602" in done.stderr
    # The copy's folders are the caller's, its files link to the image's; the image is unchanged.
    assert (shadow / "cubins" / "abc" / "kernel.cubin").is_symlink()
    assert (shadow / "cubins" / "abc" / "kernel.cubin").resolve() == package / "cubins" / "abc" / "kernel.cubin"
    assert not (package / "cubins" / "flashinfer").exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write any directory")
def test_without_the_guard_the_read_only_folder_fails_like_the_bug(tmp_path) -> None:
    site = tmp_path / "site-packages"
    package = _fake_flashinfer_cubin(site, writable=False)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(site)
    try:
        done = subprocess.run(["python3", "-c", PROBE], env=env, capture_output=True, text=True, check=False)
    finally:
        for d in (package, package / "cubins", package / "cubins" / "abc"):
            d.chmod(0o755)

    assert done.returncode != 0
    assert "PermissionError" in done.stderr


@pytest.mark.parametrize("installed", [True, False], ids=["writable-package", "no-package"])
def test_the_guard_leaves_a_writable_or_missing_package_alone(tmp_path, installed) -> None:
    site = tmp_path / "site-packages"
    site.mkdir()
    if installed:
        _fake_flashinfer_cubin(site, writable=True)
        done = _run_guard(tmp_path, site)
        assert done.returncode == 0, done.stderr
        assert done.stdout.splitlines()[0] == str(site / "flashinfer_cubin" / "cubins")
    else:
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env.update(PYTHONPATH=str(site), TMPDIR=str(tmp_path / "tmp"))
        (tmp_path / "tmp").mkdir()
        done = subprocess.run(
            ["bash", "-c", _guard_script() + 'printf "%s" "$PYTHONPATH"'],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout == str(site)
    assert not (tmp_path / "tmp" / GUARD).exists()
    assert "NVBug 7208602" not in done.stderr


def test_the_annotator_keeps_the_same_guard() -> None:
    import re

    pattern = r"^writable_flashinfer_cubin\(\) \{.*?^\}\n"
    vllm = (ROOT / "tools" / "annotator" / "scripts" / "vllm.sh").read_text()
    ours = re.search(pattern, RUN_SH.read_text(), re.S | re.M).group(0)
    theirs = re.search(pattern, vllm, re.S | re.M).group(0)
    assert ours == theirs


# NVBug 7184853: the routing gate was prose only, and whole sessions ran without one skill call.
SKILL_GATE = ROOT / "local-agent" / "opencode-plugin" / "skill-gate.js"


def test_the_agent_config_loads_the_skill_gate_plugin(tmp_path) -> None:
    done, root = _write_agent_config(tmp_path)
    assert done.returncode == 0, done.stderr
    assert _agent_config(root)["plugin"] == [SKILL_GATE.as_uri()]
    assert SKILL_GATE.is_file()


def test_skill_gate_zero_keeps_execution_authorization_enforcement(tmp_path) -> None:
    done, root = _write_agent_config(tmp_path, I4H_AGENT_SKILL_GATE="0")
    assert done.returncode == 0, done.stderr
    assert _agent_config(root)["plugin"] == [SKILL_GATE.as_uri()]


def test_an_invalid_skill_gate_setting_stops_the_agent(tmp_path) -> None:
    done, root = _write_agent_config(tmp_path, I4H_AGENT_SKILL_GATE="off")
    assert done.returncode != 0
    assert "I4H_AGENT_SKILL_GATE must be 1 (on) or 0 (off)" in done.stderr
    _assert_no_config_left(root)


def test_a_repo_root_without_the_skill_gate_stops_the_agent(tmp_path) -> None:
    old_checkout = tmp_path / "old checkout #2"
    old_checkout.mkdir()
    done, root = _write_agent_config(tmp_path, I4H_AGENT_REPO_ROOT=str(old_checkout))
    assert done.returncode != 0
    assert "opencode-plugin/skill-gate.js is missing" in done.stderr
    _assert_no_config_left(root)


def test_the_skill_gate_url_is_percent_encoded(tmp_path) -> None:
    checkout = tmp_path / "my checkout #2"
    plugin = checkout / "local-agent" / "opencode-plugin" / "skill-gate.js"
    plugin.parent.mkdir(parents=True)
    plugin.write_text("")
    done, root = _write_agent_config(tmp_path, I4H_AGENT_REPO_ROOT=str(checkout))
    assert done.returncode == 0, done.stderr
    assert _agent_config(root)["plugin"] == [plugin.as_uri()]
    assert "%20" in plugin.as_uri() and "%23" in plugin.as_uri()
