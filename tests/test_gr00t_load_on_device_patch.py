# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVBug 7083331: GPU loading stays available explicitly, with CPU-first as default.

QA measured the automatic GPU load 2-6x slower on Station. These CPU checks
verify selection and patch migration; they do not establish platform performance.
"""

from __future__ import annotations

import os
import re
import subprocess
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY = ROOT / "third_party"
PATCHES = {
    "Isaac-GR00T-1.5": THIRD_PARTY / "gr00t_n15_load_on_device.patch",
    "Isaac-GR00T-1.6": THIRD_PARTY / "gr00t_n16_load_on_device.patch",
}
FUTURE_TOKENS = THIRD_PARTY / "gr00t_action_head_future_tokens.patch"
GIT_ENV = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


def preimage(tmp_path: Path, patch: Path) -> Path:
    """Write the lines the patch's hunks expect, padding the rest, and return the patched file."""
    text = patch.read_text()
    (section,) = text.split("diff --git ")[1:]
    relative = section.splitlines()[0].split()[0][2:]
    lines: list[str] = []
    for hunk in re.split(r"(?m)^@@ ", section)[1:]:
        header, body = hunk.split("\n", 1)
        start = int(re.match(r"-(\d+)", header)[1])
        lines.extend(["# padding\n"] * (start - 1 - len(lines)))
        lines.extend(line[1:] for line in body.splitlines(keepends=True) if line.startswith((" ", "-")))
    target = tmp_path / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(lines))
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True, env=GIT_ENV)
    subprocess.run(["git", "apply", str(patch)], cwd=tmp_path, check=True, env=GIT_ENV)
    return target


class FakeTorch:
    """The torch calls ``load_on_device`` makes, for a host with one GPU."""

    def __init__(self, *, integrated: bool, current: int = 0) -> None:
        self.cuda = SimpleNamespace(
            current_device=lambda: current,
            get_device_properties=lambda device: SimpleNamespace(is_integrated=integrated),
        )

    @staticmethod
    def device(spec, index=None):
        if isinstance(spec, SimpleNamespace):
            return spec
        if isinstance(spec, int):
            return SimpleNamespace(type="cuda", index=spec)
        kind, _, number = str(spec).partition(":")
        return SimpleNamespace(type=kind, index=int(number) if number else index)


def load_on_device(tmp_path: Path, stack: str, *, machine: str, integrated: bool, environ: dict[str, str]):
    """The patched ``load_on_device``, bound to a fake host."""
    target = preimage(tmp_path, PATCHES[stack])
    subprocess.run(
        ["git", "apply", str(THIRD_PARTY / f"gr00t_n{stack[-3:].replace('.', '')}_load_opt_in.patch")],
        cwd=tmp_path,
        check=True,
        env=GIT_ENV,
    )
    source = target.read_text()
    function = re.search(r"(?ms)^def load_on_device\(.*?(?=^\S)", source)
    assert function, f"the {stack} patch must define load_on_device"
    namespace = {
        "LOAD_ON_DEVICE_ENV": "I4H_GR00T_LOAD_ON_DEVICE",
        "os": SimpleNamespace(environ=environ),
        "platform": SimpleNamespace(machine=lambda: machine),
        "torch": FakeTorch(integrated=integrated),
    }
    exec("from __future__ import annotations\n" + textwrap.dedent(function[0]), namespace)
    return namespace["load_on_device"]


@pytest.mark.parametrize("stack", sorted(PATCHES))
@pytest.mark.parametrize(
    ("machine", "integrated", "environ", "device", "expected"),
    [
        # DGX Station keeps CPU-first loading until a faster path is measured and qualified.
        ("aarch64", False, {}, "cuda", None),
        ("aarch64", False, {}, "cuda:1", None),
        ("aarch64", False, {}, 0, None),
        # x86 and the integrated GPUs (DGX Spark, Thor) keep the stock load by default.
        ("x86_64", False, {}, "cuda", None),
        ("aarch64", True, {}, "cuda", None),
        # The override chooses either way, and a CPU run never loads on a GPU.
        ("aarch64", False, {"I4H_GR00T_LOAD_ON_DEVICE": "1"}, "cuda:1", ("cuda", 1)),
        ("x86_64", False, {"I4H_GR00T_LOAD_ON_DEVICE": "1"}, "cuda", ("cuda", 0)),
        ("aarch64", False, {"I4H_GR00T_LOAD_ON_DEVICE": " Off"}, "cuda", None),
        ("aarch64", False, {"I4H_GR00T_LOAD_ON_DEVICE": "1"}, "cpu", None),
    ],
)
def test_gpu_loading_requires_explicit_opt_in_on_every_platform(
    tmp_path, stack, machine, integrated, environ, device, expected
) -> None:
    choose = load_on_device(tmp_path, stack, machine=machine, integrated=integrated, environ=environ)

    target = choose(device)

    assert (None if target is None else (target.type, target.index)) == expected


@pytest.mark.parametrize("stack", sorted(PATCHES))
def test_a_malformed_override_is_refused(tmp_path, stack) -> None:
    choose = load_on_device(
        tmp_path, stack, machine="x86_64", integrated=False, environ={"I4H_GR00T_LOAD_ON_DEVICE": "maybe"}
    )

    with pytest.raises(ValueError, match="I4H_GR00T_LOAD_ON_DEVICE must be 1 or 0"):
        choose("cuda")


def test_the_n15_gpu_load_reads_the_shards_onto_the_gpu_and_builds_buffers_on_the_cpu(tmp_path) -> None:
    """N1.5 passes device_map alone: buffers built under torch.device(gpu) move the Trocar actions.

    The rotary inv_freq computed on the GPU differs by 2e-9 from the CPU's and
    moved the Trocar checkpoint's actions by up to 4e-3; with device_map alone
    both loads returned bitwise-identical actions on x86.
    """
    source = preimage(tmp_path, PATCHES["Isaac-GR00T-1.5"]).read_text()

    assert "with torch.device(" not in source
    assert '**({} if target is None else {"device_map": {"": target}}),' in source
    assert "torch_dtype=COMPUTE_DTYPE," in source


def test_the_n16_gpu_load_builds_the_model_on_the_gpu_in_bfloat16(tmp_path) -> None:
    """N1.6 builds under torch.device(gpu) too: without it the load is no faster than the stock one."""
    source = preimage(tmp_path, PATCHES["Isaac-GR00T-1.6"]).read_text()

    assert "with torch.device(target):" in source
    assert 'model_dir, torch_dtype=torch.bfloat16, device_map={"": target}' in source
    # The stock CPU load stays the path when load_on_device returns None.
    assert "if target is None:" in source


def test_setup_applies_both_patches_and_treats_the_n15_pair_as_one() -> None:
    setup = (THIRD_PARTY / "setup.sh").read_text()

    future = setup.index('"${THIRD_PARTY_DIR}/gr00t_action_head_future_tokens.patch"')
    n15 = setup.index('"${THIRD_PARTY_DIR}/gr00t_n15_load_on_device.patch"', future)
    assert future < n15
    assert 'apply --check -R \\\n    "${THIRD_PARTY_DIR}/gr00t_n15_load_on_device.patch"' in setup
    assert 'apply_patch_once "Isaac-GR00T N1.6 load-on-device"' in setup
    assert (ROOT / "docker" / "Dockerfile").read_text().count("third_party/*.patch") == 1


def _checkout_file(name: str, path: str) -> str:
    checkout = THIRD_PARTY / name
    if not (checkout / ".git").exists():
        pytest.skip(f"third_party/{name} is not checked out; run ./setup.sh")
    result = subprocess.run(
        ["git", "-C", str(checkout), "show", f"HEAD:{path}"], capture_output=True, text=True, env=GIT_ENV
    )
    if result.returncode:
        pytest.skip(f"cannot read the pinned {path}: {result.stderr.strip()}")
    return result.stdout


def _check(repo: Path, patch: Path, *, reverse: bool = False) -> bool:
    argv = ["git", "apply", "--check", *(["-R"] if reverse else []), str(patch)]
    return subprocess.run(argv, cwd=repo, capture_output=True, env=GIT_ENV).returncode == 0


def test_the_patches_apply_to_the_pinned_sources_and_rerun_cleanly(tmp_path) -> None:
    """Against the pinned upstream files: the N1.5 pair stacks, and once applied only its top reverses."""
    n15 = tmp_path / "n15"
    for path in (
        "gr00t/model/policy.py",
        "gr00t/model/gr00t_n1.py",
        "gr00t/model/action_head/flow_matching_action_head.py",
    ):
        (n15 / path).parent.mkdir(parents=True, exist_ok=True)
        (n15 / path).write_text(_checkout_file("Isaac-GR00T-1.5", path))
    subprocess.run(["git", "init", "-q"], cwd=n15, check=True, env=GIT_ENV)
    assert not _check(n15, PATCHES["Isaac-GR00T-1.5"])
    subprocess.run(["git", "apply", str(FUTURE_TOKENS)], cwd=n15, check=True, env=GIT_ENV)
    subprocess.run(["git", "apply", str(PATCHES["Isaac-GR00T-1.5"])], cwd=n15, check=True, env=GIT_ENV)
    # setup.sh's ordinary already-applied check would fail for the future-tokens patch now.
    assert not _check(n15, FUTURE_TOKENS, reverse=True)
    assert _check(n15, PATCHES["Isaac-GR00T-1.5"], reverse=True)

    n16 = tmp_path / "n16" / "gr00t/policy/gr00t_policy.py"
    n16.parent.mkdir(parents=True)
    n16.write_text(_checkout_file("Isaac-GR00T-1.6", "gr00t/policy/gr00t_policy.py"))
    subprocess.run(["git", "init", "-q"], cwd=tmp_path / "n16", check=True, env=GIT_ENV)
    subprocess.run(["git", "apply", str(PATCHES["Isaac-GR00T-1.6"])], cwd=tmp_path / "n16", check=True, env=GIT_ENV)
    assert _check(tmp_path / "n16", PATCHES["Isaac-GR00T-1.6"], reverse=True)


@pytest.mark.parametrize("state", ["fresh", "original", "opt_in"])
def test_setup_migrates_all_patch_states_and_is_idempotent(tmp_path, state):
    """Run the actual setup blocks against pinned source files, twice per starting state."""
    sources = {
        "Isaac-GR00T-1.5": (
            "gr00t/model/policy.py",
            "gr00t/model/gr00t_n1.py",
            "gr00t/model/action_head/flow_matching_action_head.py",
        ),
        "Isaac-GR00T-1.6": ("gr00t/policy/gr00t_policy.py",),
    }
    for stack, paths in sources.items():
        repo = tmp_path / stack
        for path in paths:
            target = repo / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(_checkout_file(stack, path))
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True, env=GIT_ENV)
        if state != "fresh":
            patches = ([FUTURE_TOKENS] if stack.endswith("1.5") else []) + [PATCHES[stack]]
            if state == "opt_in":
                patches.append(THIRD_PARTY / f"gr00t_n{stack[-3:].replace('.', '')}_load_opt_in.patch")
            for patch in patches:
                subprocess.run(["git", "apply", str(patch)], cwd=repo, check=True, env=GIT_ENV)
    # The patch files live in setup's THIRD_PARTY_DIR too.
    for patch in THIRD_PARTY.glob("*.patch"):
        (tmp_path / patch.name).symlink_to(patch)
    setup = (THIRD_PARTY / "setup.sh").read_text()
    helper = setup[setup.index("apply_patch_once() {") : setup.index("checkout_ref() {")]
    blocks = setup[
        setup.index('if [[ -d "${THIRD_PARTY_DIR}/${GR00T_15_DIR}/.git"') : setup.index(
            'if [[ -d "${THIRD_PARTY_DIR}/${RLINF_DIR}/.git"'
        )
    ]
    env = {
        **GIT_ENV,
        "THIRD_PARTY_DIR": str(tmp_path),
        "GR00T_15_DIR": "Isaac-GR00T-1.5",
        "GR00T_16_DIR": "Isaac-GR00T-1.6",
        "LOG_PREFIX": "test",
    }
    for _ in range(2):
        subprocess.run(["bash", "-euc", helper + blocks], check=True, env=env, capture_output=True)
    for stack, paths in sources.items():
        source = (tmp_path / stack / paths[0]).read_text()
        assert source.count("def load_on_device(") == 1
        assert 'if platform.machine() == "aarch64"' not in source
