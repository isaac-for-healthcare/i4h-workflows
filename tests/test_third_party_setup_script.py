# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public component sources, release checkout reuse, and physics solver compatibility checks."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
THIRD_PARTY_SETUP = ROOT / "third_party" / "setup.sh"
SOLVER_API = ("register_rod", "set_root_pose_gpu", "proximal_reaction")
PER_ENV_ANATOMY_API = ("from_trees", "from_envs", "env_segment_lengths")
COUPLED_MANAGER = (
    "physics_simulation/endoluminal/catheter-vasculature-solver/src/catheter_vasculature_solver/"
    "isaaclab_integration/coupled_manager.py"
)
BUILDER_PATCH = "i4h_physics_simulation_isaaclab3_builder.patch"
# Real Git, isolated from the developer's config so signing or hooks cannot interfere.
GIT_ENV = {
    **os.environ,
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "i4h",
    "GIT_AUTHOR_EMAIL": "i4h@example.com",
    "GIT_COMMITTER_NAME": "i4h",
    "GIT_COMMITTER_EMAIL": "i4h@example.com",
}


def _default_ref(variable: str) -> str:
    """The default commit ``setup.sh`` pins for ``variable``, so a repin edits one file."""
    match = re.search(
        rf'^{variable}="\${{{variable}:-([0-9a-f]{{40}})}}"$', THIRD_PARTY_SETUP.read_text(), re.MULTILINE
    )
    assert match, f"{variable} is not pinned to a full commit in setup.sh"
    return match.group(1)


def _run_setup(
    tmp_path: Path,
    root_origin: str,
    *,
    solver_api: tuple[str, ...] = SOLVER_API + PER_ENV_ANATOMY_API,
    target: str = "arena",
    retired: tuple[str, ...] = (),
    coupled_manager: str | None = None,
) -> tuple[subprocess.CompletedProcess[str], str]:
    workspace = tmp_path / "workspace"
    third_party = workspace / "third_party"
    third_party.mkdir(parents=True)
    shutil.copy2(THIRD_PARTY_SETUP, third_party / "setup.sh")
    (workspace / "scripts").mkdir()
    shutil.copy2(ROOT / "scripts/apply_teleop_patch.py", workspace / "scripts/apply_teleop_patch.py")
    shutil.copy2(ROOT / "third_party/isaaclab_teleop_no_record.patch", third_party / "isaaclab_teleop_no_record.patch")
    shutil.copy2(ROOT / "third_party/isaaclab_teleop_accept.patch", third_party / "isaaclab_teleop_accept.patch")
    for name in retired:
        (third_party / name).mkdir()

    # Fake Git does not populate working trees. Supply the solver source that
    # setup inspects so these tests model a compatible component checkout.
    physics = third_party / "i4h-physics-simulation" / "xpbd_rod"
    physics.mkdir(parents=True)
    (physics / "solver.py").write_text(
        "\n\n".join(f"def {name}():\n    pass\n" for name in solver_api),
        encoding="utf-8",
    )
    if coupled_manager is not None:
        manager = third_party / "i4h-physics-simulation" / COUPLED_MANAGER
        manager.parent.mkdir(parents=True)
        manager.write_text(coupled_manager, encoding="utf-8")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    git_log = tmp_path / "git.log"
    fake_git = bin_dir / "git"
    fake_git.write_text(
        "#!/usr/bin/env bash\n"
        "set -eu\n"
        'printf \'%s\\n\' "$*" >> "$GIT_TEST_LOG"\n'
        "repo=''\n"
        "if [ \"${1:-}\" = '-C' ]; then repo=$2; shift 2; fi\n"
        'if [ "${1:-}" = \'init\' ]; then mkdir -p "$repo/.git"; exit 0; fi\n'
        "if [ \"${1:-} ${2:-} ${3:-}\" = 'remote get-url origin' ]; then\n"
        '  if [ "$repo" = "$GIT_TEST_WORKSPACE" ]; then\n'
        '    if [ -n "$GIT_TEST_ROOT_ORIGIN" ]; then printf \'%s\\n\' "$GIT_TEST_ROOT_ORIGIN"; else exit 2; fi\n'
        "  else\n"
        "    printf '%s\\n' 'https://github.com/previous/origin.git'\n"
        "  fi\n"
        "  exit 0\n"
        "fi\n"
        "if [ \"${1:-}\" = 'rev-parse' ]; then\n"
        # A fresh checkout holds no pinned commits or release tags yet, so setup must fetch them.
        '  case "$*" in "rev-parse --verify --quiet "*) exit 1 ;; esac\n'
        "  printf '%s\\n' '1111111111111111111111111111111111111111'\n"
        "fi\n",
        encoding="utf-8",
    )
    fake_git.chmod(0o755)

    env = os.environ.copy()
    env.update(
        {
            "GIT_TEST_LOG": str(git_log),
            "GIT_TEST_ROOT_ORIGIN": root_origin,
            "GIT_TEST_WORKSPACE": str(workspace),
            "PATH": f"{bin_dir}{os.pathsep}{env['PATH']}",
        }
    )
    result = subprocess.run(
        [str(third_party / "setup.sh"), target],
        cwd=workspace,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return result, git_log.read_text(encoding="utf-8") if git_log.exists() else ""


@pytest.mark.parametrize(
    "root_origin",
    [
        "git@github.com:isaac-for-healthcare/i4h-workflows-internal.git",
        "https://github.com/isaac-for-healthcare/i4h-workflows-internal.git",
        "",
    ],
)
def test_components_use_declared_public_https_sources(tmp_path: Path, root_origin: str) -> None:
    # Physics (including Numerical Sim), sensor simulation and the patient twin are all public.
    result, git_log = _run_setup(tmp_path, root_origin)

    assert result.returncode == 0, result.stderr
    assert "carries the coupled-arm solver contract" in result.stdout
    assert "carries the per-environment anatomy solver contract" in result.stdout
    for repository in ("i4h-physics-simulation", "i4h-sensor-simulation", "i4h-digital-twin"):
        assert f"remote set-url origin https://github.com/isaac-for-healthcare/{repository}.git" in git_log
    assert "i4h-physics-simulation-internal" not in git_log
    assert _default_ref("I4H_PHYSICS_SIM_REF") in git_log
    assert "Isaac-GR00T-1.6 fetch" not in git_log
    assert "i4h_numerical_liver_host.patch" not in git_log
    assert "git@github.com" not in git_log


@pytest.mark.parametrize("missing_symbol", SOLVER_API)
def test_physics_checkout_missing_required_solver_api_is_rejected(tmp_path: Path, missing_symbol: str) -> None:
    result, _ = _run_setup(
        tmp_path,
        "https://github.com/isaac-for-healthcare/i4h-workflows.git",
        solver_api=tuple(symbol for symbol in SOLVER_API + PER_ENV_ANATOMY_API if symbol != missing_symbol),
    )

    assert result.returncode == 1
    assert f"coupled-arm solver contract: {missing_symbol}\n" in result.stderr
    assert "I4H_PHYSICS_SIM_REF" in result.stderr
    assert "carries the coupled-arm solver contract" not in result.stdout


@pytest.mark.parametrize("missing_symbol", PER_ENV_ANATOMY_API)
def test_physics_checkout_without_per_env_anatomy_is_rejected(tmp_path: Path, missing_symbol: str) -> None:
    result, _ = _run_setup(
        tmp_path,
        "https://github.com/isaac-for-healthcare/i4h-workflows.git",
        solver_api=SOLVER_API + tuple(symbol for symbol in PER_ENV_ANATOMY_API if symbol != missing_symbol),
    )

    assert result.returncode == 1
    assert f"per-environment anatomy solver contract: {missing_symbol}\n" in result.stderr
    assert "carries the per-environment anatomy solver contract" not in result.stdout


@pytest.mark.parametrize(
    ("coupled_manager", "patched"),
    [
        # physics v0.10.0-rc3 (4b0adf8) reads the drive-body names from the Newton Model; the patch no longer applies
        ('    labels = getattr(model, "body_label", None)\n', False),
        # older physics reads them from NewtonManager._builder, which Isaac Lab 3 no longer sets
        ("    builder = NewtonManager._builder\n", True),
    ],
    ids=["model-labels", "builder-lookup"],
)
def test_builder_lookup_patch_only_for_physics_that_reads_the_builder(
    tmp_path: Path, coupled_manager: str, patched: bool
) -> None:
    result, git_log = _run_setup(tmp_path, "", coupled_manager=coupled_manager)

    assert result.returncode == 0, result.stderr
    assert (BUILDER_PATCH in git_log) is patched
    assert ("ModelBuilder lookup patch not needed" in result.stdout) is not patched


def test_release_component_refs_are_fetched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for variable in ("I4H_PHYSICS_SIM_REF", "I4H_SENSOR_SIM_REF", "I4H_DIGITAL_TWIN_REF"):
        monkeypatch.delenv(variable, raising=False)
    result, git_log = _run_setup(tmp_path, "")
    assert result.returncode == 0, result.stderr
    for component, ref in (
        ("physics-simulation", _default_ref("I4H_PHYSICS_SIM_REF")),
        ("sensor-simulation", _default_ref("I4H_SENSOR_SIM_REF")),
        ("digital-twin", _default_ref("I4H_DIGITAL_TWIN_REF")),
    ):
        assert any(f"i4h-{component} fetch" in line and line.endswith(f"origin {ref}") for line in git_log.splitlines())


def test_isolated_n16_service_keeps_its_original_arena(tmp_path: Path) -> None:
    result, git_log = _run_setup(tmp_path, "", target="tasks/gr00t_n16")
    assert result.returncode == 0, result.stderr
    assert "IsaacLab-Arena-c7edf3a fetch" in git_log
    assert "Isaac-GR00T-1.6 fetch" in git_log
    assert "IsaacLab-Arena-67f5b19 fetch" not in git_log


def _setup_pins() -> dict[str, set[str]]:
    """Repository URL without ``.git`` -> every commit ``setup.sh`` checks out from it by default."""
    text = THIRD_PARTY_SETUP.read_text(encoding="utf-8")
    values = {}
    for name, value in re.findall(r'^(\w+)="([^"]*)"$', text, re.MULTILINE):
        default = re.fullmatch(r"\$\{\w+:-(.*)\}", value)
        values[name] = default.group(1) if default else value

    def url(token: str) -> str:
        return (values[token[2:-1]] if token.startswith("${") else token).removesuffix(".git")

    pins: dict[str, set[str]] = {}
    # "<dir>|<url>|<ref>" checkout specs, then sparse checkouts, which take the same three arguments.
    for token, ref in re.findall(r'\|(\$\{\w+\}|https://github\.com/[^|"]+)\|\$\{(\w+)\}"', text):
        pins.setdefault(url(token), set()).add(values[ref])
    sparse = r'checkout_sparse_ref \\\s+"\$\{\w+\}" \\\s+"(\$\{\w+\}|https://github\.com/[^"]+)" \\\s+"\$\{(\w+)\}"'
    for token, ref in re.findall(sparse, text):
        pins.setdefault(url(token), set()).add(values[ref])
    return pins


def test_notice_links_name_the_pinned_commits() -> None:
    # A licence link pinned to a commit must name the commit setup.sh checks out, so a pin bump
    # also updates NOTICE.txt; links to a branch such as blob/main are not compared.
    pins = _setup_pins()
    notice = (ROOT / "NOTICE.txt").read_text(encoding="utf-8")
    links: dict[str, set[str]] = {}
    for repo, sha in re.findall(r"(https://github\.com/[^/\s]+/[^/\s]+)/blob/([0-9a-f]{40})/", notice):
        links.setdefault(repo, set()).add(sha)
    assert links
    stale = [
        f"{repo}: NOTICE.txt links {sorted(shas)}, setup.sh pins {sorted(pins.get(repo, ()))}"
        for repo, shas in links.items()
        if shas != pins.get(repo)
    ]
    assert not stale, "\n".join(stale)


NOTICE = ROOT / "NOTICE.txt"
GITHUB_REPO = r"https://github\.com/[\w.-]+/[\w.-]+"
# NOTICE entries with no lockfile, apt or fetched-repo source, keyed by _norm(name): why each stays.
NOTICE_DERIVED = {
    "orbit-surgical": "the laparoscopic workflows derive from ORBIT-Surgical (docs/workflows/laparoscopic-robotics.md)",
    "third-party-setup-sh": "the local dependency setup helper ships under third_party/LICENSE.setup (PR #349)",
}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def _repos(text: str) -> set[str]:
    return {u.removesuffix(".git").lower() for u in re.findall(GITHUB_REPO, text)}


def _notice_entries() -> list[tuple[str, str]]:
    """(name, header line) of each blank-line-separated block after 'uses the following open source software:'."""
    text = NOTICE.read_text(encoding="utf-8")
    assert "open source software:" in text, "NOTICE.txt lost its 'uses the following open source software:' line"
    entries = []
    for block in re.split(r"\n\s*\n", text.split("open source software:", 1)[1].strip()):
        header = block.splitlines()[0]
        m = re.match(r"(.+?)\s*\(", header)
        assert m, f"NOTICE.txt entry header should read 'Name (url)': {header!r}"
        entries.append((m.group(1).strip(), header))
    return entries


def _lock_files() -> list[Path]:
    if (ROOT / ".git").exists():
        out = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "-z", "--", "*uv.lock"], check=True, capture_output=True, text=True
        ).stdout
        locks = [ROOT / p for p in out.split("\0") if p]
    else:  # e.g. inside the image, where .dockerignore drops .git
        locks = []
        for d, dirs, files in os.walk(ROOT):
            dirs[:] = [x for x in dirs if not x.startswith(".") and x not in {"third_party", "node_modules"}]
            locks += [Path(d) / f for f in files if f == "uv.lock"]
    locks = [p for p in locks if "third_party" not in p.relative_to(ROOT).parts]
    assert locks, "found no uv.lock files"
    return locks


def _lock_packages_and_repos() -> tuple[set[str], set[str]]:
    pkgs, repos = set(), set()
    for lock in _lock_files():
        text = lock.read_text(encoding="utf-8")
        pkgs |= {_norm(n) for n in re.findall(r'^\[\[package\]\]\nname = "([^"]+)"', text, re.M)}
        repos |= _repos(" ".join(re.findall(r'git = "([^"]+)"', text)))
    return pkgs, repos


def _docker_apt_packages() -> set[str]:
    pkgs = set()
    for dockerfile in sorted((ROOT / "docker").glob("**/Dockerfile*")):
        text = dockerfile.read_text(encoding="utf-8")
        for block in re.findall(r"apt-get install[^\n]*\\\n((?:[ \t]+[\w.+-]+ \\\n)+)", text):
            pkgs |= {_norm(t) for t in block.split() if t != "\\"}
    assert pkgs, "found no 'apt-get install ... \\' package list under docker/; did the Dockerfile format change?"
    return pkgs


def _setup_repos() -> set[str]:
    return _repos(THIRD_PARTY_SETUP.read_text(encoding="utf-8")) | {u.lower() for u in _setup_pins()}


def test_notice_lists_only_components_the_release_uses() -> None:
    pkgs, lock_repos = _lock_packages_and_repos()
    names, repos = pkgs | _docker_apt_packages(), _setup_repos() | lock_repos
    unused = []
    for name, header in _notice_entries():
        slugs = {_norm(name), *(_norm(p) for p in re.findall(r"pypi\.org/project/([^/)\s]+)", header))}
        if slugs & names or _repos(header) & repos or _norm(name) in NOTICE_DERIVED:
            continue
        unused.append(name)
    assert not unused, (
        f"NOTICE.txt entries that no tracked uv.lock package, docker/ apt package or third_party/setup.sh "
        f"repo provides: {unused}. Remove them from NOTICE.txt, or, if the release ships them another way, "
        f"add the reason to NOTICE_DERIVED in tests/test_third_party_setup_script.py."
    )


def test_notice_lists_each_component_once() -> None:
    keys = []
    for name, header in _notice_entries():
        keys.append(re.sub(r"[^a-z0-9]", "", name.lower()))
        keys += [f"pypi:{_norm(p)}" for p in re.findall(r"pypi\.org/project/([^/)\s]+)", header)]
    dupes = sorted({k for k in keys if keys.count(k) > 1})
    assert not dupes, f"NOTICE.txt lists these components more than once: {dupes}"
    # Repo URLs are deliberately not keys: the GR00T 1.5/1.6/1.7 and both Arena entries share a repo.


def test_notice_covers_every_repo_setup_fetches() -> None:
    listed = set().union(*(_repos(header) for _, header in _notice_entries()))
    missing = sorted(_setup_repos() - listed)  # exact set match: isaaclab must not match isaaclab-arena
    assert not missing, f"third_party/setup.sh fetches repos with no NOTICE.txt entry: {missing}"


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, env=GIT_ENV, capture_output=True, text=True, check=True
    ).stdout.strip()


def _checkout_ref(third_party: Path, url: str, ref: str) -> subprocess.CompletedProcess[str]:
    source = THIRD_PARTY_SETUP.read_text(encoding="utf-8")
    functions = ""
    for name in ("ensure_origin_url", "checkout_ref"):
        match = re.search(rf"^{name}\(\) {{\n.*?^}}\n", source, re.MULTILINE | re.DOTALL)
        assert match, f"{name} is missing from {THIRD_PARTY_SETUP}"
        functions += match.group(0)
    script = f'set -euo pipefail\nTHIRD_PARTY_DIR="$1"\nLOG_PREFIX=test\n{functions}checkout_ref physics "$2" "$3"\n'
    return subprocess.run(
        ["bash", "-c", script, "checkout_ref", str(third_party), url, ref],
        env=GIT_ENV,
        capture_output=True,
        text=True,
        check=False,
    )


def test_annotated_release_tag_rerun_keeps_local_edits(tmp_path: Path) -> None:
    # The fake Git reports one object ID for every rev-parse, so it cannot tell an annotated
    # tag from the commit it names. Run the real checkout functions against a real tag.
    remote = tmp_path / "remote"
    remote.mkdir()
    _git("init", "-q", cwd=remote)
    (remote / "solver.py").write_text("release = 1\n", encoding="utf-8")
    _git("add", "solver.py", cwd=remote)
    _git("commit", "-q", "-m", "release", cwd=remote)
    _git("tag", "-a", "-m", "release", "v0.9-rc1", cwd=remote)
    release_commit = _git("rev-parse", "HEAD", cwd=remote)
    third_party = tmp_path / "third_party"
    checkout = third_party / "physics"

    first = _checkout_ref(third_party, remote.as_uri(), "v0.9-rc1")
    assert first.returncode == 0, first.stderr
    assert _git("rev-parse", "HEAD", cwd=checkout) == release_commit

    (checkout / "solver.py").write_text("release = 1  # local solver edit\n", encoding="utf-8")
    rerun = _checkout_ref(third_party, remote.as_uri(), "v0.9-rc1")
    assert rerun.returncode == 0, rerun.stderr
    assert "is now" not in rerun.stdout
    assert (checkout / "solver.py").read_text(encoding="utf-8") == "release = 1  # local solver edit\n"


def _commit(remote: Path, text: str) -> str:
    (remote / "solver.py").write_text(text, encoding="utf-8")
    _git("add", "solver.py", cwd=remote)
    _git("commit", "-q", "-m", text, cwd=remote)
    return _git("rev-parse", "HEAD", cwd=remote)


@pytest.mark.parametrize("kind", ["annotated", "lightweight", "commit"])
def test_release_ref_rerun_does_not_contact_origin(tmp_path: Path, kind: str) -> None:
    # The Docker image fetches the components at build time, and each container's first
    # start runs setup again. With the origin gone, a fetch fails, so a rerun that reuses the
    # build's checkouts must not fetch. The release defaults are full commits; a release
    # tag stays a supported *_REF override.
    remote = tmp_path / "remote"
    remote.mkdir()
    _git("init", "-q", cwd=remote)
    release_commit = _commit(remote, "release = 1\n")
    ref = release_commit if kind == "commit" else "v0.9.0-rc2"
    if kind != "commit":
        _git("tag", *(("-a", "-m", "release") if kind == "annotated" else ()), ref, cwd=remote)
    third_party = tmp_path / "third_party"

    first = _checkout_ref(third_party, remote.as_uri(), ref)
    assert first.returncode == 0, first.stderr
    shutil.rmtree(remote)

    rerun = _checkout_ref(third_party, remote.as_uri(), ref)
    assert rerun.returncode == 0, rerun.stderr
    assert "is now" not in rerun.stdout
    assert _git("rev-parse", "HEAD", cwd=third_party / "physics") == release_commit


def test_branch_rerun_follows_origin(tmp_path: Path) -> None:
    remote = tmp_path / "remote"
    remote.mkdir()
    _git("init", "-q", "-b", "main", cwd=remote)
    _commit(remote, "release = 1\n")
    third_party = tmp_path / "third_party"
    checkout = third_party / "physics"

    first = _checkout_ref(third_party, remote.as_uri(), "main")
    assert first.returncode == 0, first.stderr
    newer_commit = _commit(remote, "release = 2\n")

    rerun = _checkout_ref(third_party, remote.as_uri(), "main")
    assert rerun.returncode == 0, rerun.stderr
    assert _git("rev-parse", "HEAD", cwd=checkout) == newer_commit
    assert _git("tag", "--list", cwd=checkout) == ""


def _checked_out(git_log: str) -> set[str]:
    """Third-party directories setup initialized a repository in."""
    return {
        Path(line.split()[1]).name
        for line in git_log.splitlines()
        if line.startswith("-C ") and line.split()[2:3] == ["init"]
    }


@pytest.mark.parametrize(
    "target, directory",
    [("patient-twin", "i4h-digital-twin"), ("sensor-simulation", "i4h-sensor-simulation")],
)
def test_single_component_targets_check_out_exactly_their_repository(
    tmp_path: Path, target: str, directory: str
) -> None:
    result, git_log = _run_setup(tmp_path, "", target=target)
    assert result.returncode == 0, result.stderr
    assert _checked_out(git_log) == {directory}


def test_retired_internal_checkouts_are_named_for_removal(tmp_path: Path) -> None:
    retired = ("i4h-physics-simulation-internal", "i4h-sensor-simulation-internal", "i4h-digital-twin-internal")
    result, _ = _run_setup(tmp_path, "", retired=retired)
    assert result.returncode == 0, result.stderr
    for name in retired:
        assert f"third_party/{name} is no longer used" in result.stderr
        assert f"rm -rf third_party/{name}" in result.stderr


def test_readme_removes_every_retired_checkout() -> None:
    # README's upgrade command must remove every *-internal copy setup.sh reports as no longer used.
    loop = re.search(r"^for retired in (.+); do$", THIRD_PARTY_SETUP.read_text(encoding="utf-8"), re.MULTILINE)
    assert loop, f"no retired-checkout loop in {THIRD_PARTY_SETUP}"
    command = next(
        (
            line
            for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
            if line.startswith("rm -rf third_party/") and "-internal" in line
        ),
        None,
    )
    assert command, "README.md has no command that removes the retired *-internal checkouts"
    removed = sorted(word for word in command.split() if word.startswith("third_party/"))
    assert removed == sorted(f"third_party/{name}" for name in loop.group(1).split())
