# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``tools/annotator/scripts/vllm.sh`` with ``docker``, ``uname`` and ``id`` stubbed (NVBug 7035673).

The ``docker`` stub records the arguments of ``docker run`` (NUL-separated) instead of starting a container, answers
``docker info``/``docker --version`` from ``STUB_SECURITY``/``STUB_VERSION``, or reports the annotator's
container as running; ``uname`` reports x86_64 so the script never takes its DGX Spark branch; ``id``
reports ``STUB_UID`` (4242 unless set) so the tests do not depend on whether CI runs as root. The health
checks run against a ``curl`` stub that records each URL, and against the real ``curl`` with a stand-in
vLLM server and a proxy that refuses every connection.
"""

from __future__ import annotations

import http.server
import os
import shutil
import socket
import socketserver
import subprocess
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VLLM_SH = ROOT / "tools" / "annotator" / "scripts" / "vllm.sh"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bash is not installed")


DOCKER = """#!/bin/sh
case "$1" in
  run) printf '%s\\0' "$@" > "$STUB/docker_args" ;;
  info) printf '%s\\n' "${STUB_SECURITY:-[]}" ;;
  --version) printf '%s\\n' "${STUB_VERSION:-Docker version 27.0.0}" ;;
  *) : ;;
esac
"""

ID = """#!/bin/sh
case "$1" in
  -u|-g) echo "${STUB_UID:-4242}" ;;
  -G) echo "${STUB_UID:-4242} 4343" ;;
  *) exit 1 ;;
esac
"""


def _start_with_stderr(tmp_path: Path, **overrides: str) -> tuple[list[str], str]:
    stub = tmp_path / "stub"
    stub.mkdir()
    for name, body in (("docker", DOCKER), ("uname", "#!/bin/sh\necho x86_64\n"), ("id", ID)):
        (stub / name).write_text(body)
        (stub / name).chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("I4H_ANNOTATOR_VLLM_")}
    env.update(PATH=f"{stub}:{env['PATH']}", HOME=str(tmp_path), STUB=str(stub), **overrides)
    result = subprocess.run(
        ["bash", str(VLLM_SH), "start"], env=env, capture_output=True, text=True, timeout=60, check=False
    )
    assert result.returncode == 0, result.stderr
    return (stub / "docker_args").read_text().split("\0")[:-1], result.stderr


def _start(tmp_path: Path, **overrides: str) -> list[str]:
    return _start_with_stderr(tmp_path, **overrides)[0]


def _follows(args: list[str], flag: str, value: str) -> bool:
    return any(a == flag and b == value for a, b in zip(args, args[1:], strict=False))


@pytest.mark.parametrize(
    ("overrides", "host"),
    [
        ({}, "127.0.0.1"),
        ({"I4H_ANNOTATOR_VLLM_HOST": "0.0.0.0"}, "0.0.0.0"),
        ({"I4H_ANNOTATOR_VLLM_HOST": "192.0.2.10"}, "192.0.2.10"),
    ],
    ids=["default", "wildcard", "specific-address"],
)
def test_vllm_listens_on_loopback_unless_asked(tmp_path, overrides, host) -> None:
    # The container shares the host's network, so --host is the host's own bind address.
    args = _start(tmp_path, **overrides)

    assert args[0] == "run" and "--network=host" in args
    serve = args[args.index("serve") + 1 :]
    assert serve[0] == "Qwen/Qwen3-VL-8B-Instruct"
    assert serve[serve.index("--host") + 1] == host


@pytest.mark.parametrize("mode", ["status", "wait", "ensure"])
@pytest.mark.parametrize(
    ("host", "url_host"),
    [
        ("127.0.0.1", "127.0.0.1"),
        ("192.0.2.10", "192.0.2.10"),
        ("0.0.0.0", "127.0.0.1"),
        ("::", "[::1]"),
        ("2001:db8::10", "[2001:db8::10]"),
    ],
)
def test_health_checks_follow_the_bind_address(tmp_path, mode, host, url_host) -> None:
    stub = tmp_path / "stub"
    stub.mkdir()
    for name, body in {
        "docker": 'echo "fake-container Up i4h-workflows-annotator-vllm"\n',
        "curl": (
            'for arg in "$@"; do\n'
            '  case "$arg" in\n'
            '    http://*) printf "%s\\n" "$arg" >> "$STUB/urls" ;;\n'
            "  esac\n"
            "done\n"
            'case "$arg" in */health) printf 200 ;; *) printf "{}" ;; esac\n'
        ),
    }.items():
        (stub / name).write_text(f"#!/bin/sh\n{body}")
        (stub / name).chmod(0o755)
    env = dict(
        os.environ,
        PATH=f"{stub}:{os.environ['PATH']}",
        STUB=str(stub),
        I4H_ANNOTATOR_VLLM_HOST=host,
        I4H_ANNOTATOR_VLLM_PORT="8123",
        I4H_ANNOTATOR_VLLM_WAIT_TIMEOUT="1",
    )

    result = subprocess.run(["bash", str(VLLM_SH), mode], env=env, capture_output=True, text=True, timeout=10)

    assert result.returncode == 0, result.stdout + result.stderr
    expected = [f"http://{url_host}:8123/health"]
    if mode != "wait":
        expected.append(f"http://{url_host}:8123/v1/models")
    assert (stub / "urls").read_text().splitlines() == expected


# NVBug 7035666: the container used to run as root with the cache mounted under /root, so
# everything it created in the user's Hugging Face cache was root-owned.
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


def test_start_creates_the_cache_and_runs_as_the_caller(tmp_path) -> None:
    cache = tmp_path / ".cache" / "huggingface"

    args = _start(tmp_path)

    assert cache.is_dir()
    _assert_runs_as_caller(args, cache)
    assert _follows(args, "--group-add", "4343"), args
    assert "HF_HUB_OFFLINE=1" not in args


def test_hf_cache_override_is_created_mounted_and_drives_offline_detection(tmp_path) -> None:
    cache = tmp_path / "x"
    args = _start(tmp_path, I4H_ANNOTATOR_VLLM_HF_CACHE=str(cache))
    assert cache.is_dir()
    assert _follows(args, "-v", f"{cache}:/hf-home") and "HF_HUB_OFFLINE=1" not in args

    (tmp_path / "stub").rename(tmp_path / "stub-online")
    (cache / "hub" / "models--Qwen--Qwen3-VL-8B-Instruct").mkdir(parents=True)
    args = _start(tmp_path, I4H_ANNOTATOR_VLLM_HF_CACHE=str(cache))
    assert _follows(args, "-e", "HF_HUB_OFFLINE=1"), args
    _assert_runs_as_caller(args, cache)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write any directory")
def test_unwritable_cache_falls_back_to_the_old_invocation(tmp_path) -> None:
    cache = tmp_path / ".cache" / "huggingface"
    hub = cache / "hub"
    hub.mkdir(parents=True)
    hub.chmod(0o555)
    try:
        args, stderr = _start_with_stderr(tmp_path)
    finally:
        hub.chmod(0o755)

    _assert_old_invocation(args, cache)
    assert "not writable" in stderr
    assert "sudo chown -R 4242:4242" in stderr


def test_unrelated_foreign_model_does_not_force_root(tmp_path) -> None:
    # The stubbed uid owns nothing on disk, so every cache entry looks foreign but stays writable.
    cache = tmp_path / ".cache" / "huggingface"
    (cache / "hub" / "models--other--model").mkdir(parents=True)

    args, stderr = _start_with_stderr(tmp_path)

    _assert_runs_as_caller(args, cache)
    assert "not owned by you" in stderr


@pytest.mark.parametrize(
    "overrides",
    [
        {"STUB_UID": "0"},
        {"STUB_SECURITY": '["name=seccomp,profile=builtin","name=rootless"]'},
        {"STUB_VERSION": "podman version 5.0"},
    ],
    ids=["root-caller", "rootless-docker", "podman"],
)
def test_root_caller_and_mapping_engines_keep_the_image_user(tmp_path, overrides) -> None:
    args = _start(tmp_path, **overrides)

    _assert_old_invocation(args, tmp_path / ".cache" / "huggingface")


def test_docker_user_override(tmp_path) -> None:
    cache = tmp_path / ".cache" / "huggingface"
    _assert_old_invocation(_start(tmp_path, I4H_ANNOTATOR_VLLM_DOCKER_USER="image"), cache)

    (tmp_path / "stub").rename(tmp_path / "stub-image")
    args = _start(tmp_path, I4H_ANNOTATOR_VLLM_DOCKER_USER="1000:1000")
    _assert_runs_as_caller(args, cache, uid="1000:1000")
    assert "--group-add" not in args


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write any file")
@pytest.mark.parametrize(
    "leftover",
    ["xet/chunk-cache/abc", "hub/.locks/models--Qwen--Qwen3-VL-8B-Instruct/abc.lock"],
    ids=["xet-cache-file", "lock-file"],
)
def test_a_root_owned_file_in_writable_folders_falls_back_to_the_old_invocation(tmp_path, leftover) -> None:
    # Mixed ownership: every folder is the caller's, but an earlier root container left a file that the
    # download would have to open for writing.
    cache = tmp_path / ".cache" / "huggingface"
    path = cache / leftover
    path.parent.mkdir(parents=True)
    path.write_text("")
    path.chmod(0o444)

    args, stderr = _start_with_stderr(tmp_path)

    _assert_old_invocation(args, cache)
    assert f"{path} is not writable" in stderr


class _StandInVllm(http.server.BaseHTTPRequestHandler):
    """Answers like a ready vLLM server and records each path it is asked."""

    def do_GET(self) -> None:
        self.server.paths.append(self.path)
        body = b'{"object": "list", "data": []}' if self.path == "/v1/models" else b""
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def stand_in_vllm() -> Iterator[socketserver.ThreadingTCPServer]:
    # vLLM's default bind. A plain TCP server, unlike http.server's, binds without looking up the host's name.
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _StandInVllm)
    server.daemon_threads = True
    server.paths = []
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join(timeout=10)


@pytest.fixture
def refusing_proxy() -> Iterator[str]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))  # bound but never listening, so every connection to it is refused
        yield f"http://127.0.0.1:{sock.getsockname()[1]}"


@pytest.mark.skipif(shutil.which("curl") is None, reason="curl is not installed")
@pytest.mark.parametrize("mode", ["status", "wait", "ensure"])
@pytest.mark.parametrize("no_proxy", [None, "localhost", "127.0.0.1", "127.0.0.0/8"], ids=lambda v: f"no_proxy={v}")
@pytest.mark.parametrize("proxy_from", ["http_proxy", "all_proxy", "curlrc"])
def test_health_checks_reach_vllm_directly_whatever_the_proxy_settings(
    tmp_path, stand_in_vllm, refusing_proxy, proxy_from, no_proxy, mode
) -> None:
    # vLLM runs on this host, so the checks must not go through a proxy, whichever hosts no_proxy exempts.
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "docker").write_text('#!/bin/sh\necho "fake-container Up i4h-workflows-annotator-vllm"\n')
    (stub / "docker").chmod(0o755)
    # Built from scratch, so neither the host's proxy settings nor its ~/.curlrc reach curl.
    env = {
        "PATH": f"{stub}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "I4H_ANNOTATOR_VLLM_PORT": str(stand_in_vllm.server_address[1]),
        "I4H_ANNOTATOR_VLLM_WAIT_TIMEOUT": "2",
    }
    if proxy_from == "curlrc":
        curlrc = f'proxy = "{refusing_proxy}"\n' + (f'noproxy = "{no_proxy}"\n' if no_proxy else "")
        (tmp_path / ".curlrc").write_text(curlrc)
    else:
        env[proxy_from] = refusing_proxy
        if no_proxy is not None:
            env["no_proxy"] = no_proxy

    result = subprocess.run(
        ["bash", str(VLLM_SH), mode], env=env, capture_output=True, text=True, timeout=60, check=False
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert stand_in_vllm.paths == (["/health"] if mode == "wait" else ["/health", "/v1/models"])


# NVBug 7208602: a server run as the caller cannot write the image's root-owned flashinfer_cubin/cubins.
def test_a_server_run_as_the_caller_starts_through_the_flashinfer_guard(tmp_path) -> None:
    args = _start(tmp_path)

    _assert_runs_as_caller(args, tmp_path / ".cache" / "huggingface")
    wrapper = args.index("bash")
    assert args[wrapper + 1] == "-c"
    script = args[wrapper + 2]
    assert "i4h_pyshadow" in script and script.rstrip().endswith('exec "$@"')
    assert args[wrapper + 3 : wrapper + 6] == ["i4h-serve", "vllm", "serve"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"STUB_UID": "0"},
        {"I4H_ANNOTATOR_VLLM_DOCKER_USER": "image"},
        {"STUB_SECURITY": '["name=seccomp,profile=builtin","name=rootless"]'},
    ],
    ids=["root-caller", "image", "rootless-docker"],
)
def test_a_server_run_as_the_image_user_serves_vllm_directly(tmp_path, overrides) -> None:
    args = _start(tmp_path, **overrides)

    assert "bash" not in args and not any("i4h_pyshadow" in a for a in args)
    assert args[args.index("vllm") + 1] == "serve"
