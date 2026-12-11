#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Centralized pinned checkouts for workflow third-party source trees.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
THIRD_PARTY_DIR="${SCRIPT_DIR}"

LOG_PREFIX="i4h-workflows third_party setup"
TARGET="${1:-all}"
[ "$#" -le 1 ] || { echo "usage: third_party/setup.sh [all|arena|patient-twin|sensor-simulation|tasks/<policy>]" >&2; exit 2; }

# Isaac Lab release/3.0.0: v3.0.0 GA plus its backported fixes. Like GA, it requires Isaac Sim
# 6.2.0.0 (arena/pyproject.toml). The qualified i4h override uses Warp 1.19.0.
ISAACLAB_REV="0e073af84d22439a71dcbb5078d37e354673c058"
ISAACLAB_DIR="IsaacLab-0e073af"
LEISAAC_REV="cd61a20c75f7b72c347538089602201349af6dc8"
LEISAAC_DIR="leisaac-cd61a20"
# Arena main qualification pin. Arena itself pins the v3.0.0 GA submodule; i4h runs it on the
# release/3.0.0 branch above with Isaac Sim 6.2.
ISAACLAB_ARENA_REV="67f5b19fd604859fecbe1aa91a6361b815e80f5c"
ISAACLAB_ARENA_DIR="IsaacLab-Arena-67f5b19"
# The isolated GR00T N1.6 service retains its original Arena package and joint configs.
POLICY_ARENA_REV="c7edf3a9d5d8276565208f72422f8f8a0806d6cf"
POLICY_ARENA_DIR="IsaacLab-Arena-c7edf3a"
ISAACSIM_SKILLS_REV="74a9356b20250dd60337d90b4b4d913c9454d32b"
ISAACSIM_SKILLS_DIR="IsaacSim-74a9356"
# Physics integrates patient-fixed routing, explicit coupling ownership and settled-reset
# continuation on Newton 1.9.0 / Warp 1.19 / MuJoCo Core-Warp 4.1.
# The sensor simulation and patient twin pins keep the matching vessel territory sidecar
# contract; the twin includes the --allow-disconnected-centerline build opt-out (twin #51,
# NVBug 7198901). Override *_REF for qualification;
# release defaults always name an immutable physics commit.
I4H_PHYSICS_SIM_REF="${I4H_PHYSICS_SIM_REF:-b1c55434f67ed192cd1ead11f037eff84c1dd6c3}"
I4H_PHYSICS_SIM_DIR="i4h-physics-simulation"
I4H_SENSOR_SIM_REF="${I4H_SENSOR_SIM_REF:-25ed548696dd1a69b51eba63fe34be8c48ce6635}"
I4H_SENSOR_SIM_DIR="i4h-sensor-simulation"
I4H_SENSOR_SIM_URL="${I4H_SENSOR_SIM_URL:-https://github.com/isaac-for-healthcare/i4h-sensor-simulation.git}"
I4H_DIGITAL_TWIN_REF="${I4H_DIGITAL_TWIN_REF:-a01431d9f3de77f8a0fbffbf70444f57bdfa88cc}"
I4H_DIGITAL_TWIN_DIR="i4h-digital-twin"
I4H_DIGITAL_TWIN_URL="${I4H_DIGITAL_TWIN_URL:-https://github.com/isaac-for-healthcare/i4h-digital-twin.git}"

GR00T_15_REV="17a77ebf646cf13460cdbc8f49f9ec7d0d63bcb1"
GR00T_15_DIR="Isaac-GR00T-1.5"
GR00T_16_REV="e8e625f4f21898c506a1d8f7d20a289c97a52acf"
GR00T_16_DIR="Isaac-GR00T-1.6"
GR00T_17_REV="4b1dca9d88d2a0b9ea5a65aa61c82ff89f5c4f0e"
GR00T_17_DIR="Isaac-GR00T-1.7"
# tasks/gr00t_n17_tactile: a second checkout of the same N1.7 revision that carries the
# tactile patch series, so the vanilla stack is never touched, plus the public sources of
# its frozen encoders and hand kinematics. Neither encoder repository is installed: the Sharpa
# one ships no pyproject and T-Rex's pins a full VLA stack (Python 3.10, torch 2.6), so both
# are imported by path; the task puts them on PYTHONPATH.
GR00T_17_TACTILE_DIR="Isaac-GR00T-1.7-tactile"
SHARPA_DEFORM_ENCODER_REV="7a30b37b93e53e8a5836a07808e13767ad8aca8b"
SHARPA_DEFORM_ENCODER_DIR="sharpawave-deform-encoder"
SHARPA_URDF_REV="0d19cac602f46456b819e4b6a2c09a74982c9a3e"
SHARPA_URDF_DIR="sharpa-urdf-usd-xml"
TREX_REV="ba4047ce3e9f3d2013d60de600e136897e90ccb8"
TREX_DIR="T-Rex"
# tasks/gr00t_n17_tactile deployment client: the teleop/ package of the isaac-for-healthcare fork of
# Unitree's xr_teleoperate, whose i4h/h2-sharpa branch carries the H2 + SharpaWave deployment changes
# as two commits on upstream's H2 branch (ebe257f0), and the Python SDK with its networkConfig patch.
# XR_TELEOPERATE_URL stays overridable for a developer's own fork of that repository.
XR_TELEOPERATE_URL="${XR_TELEOPERATE_URL:-https://github.com/isaac-for-healthcare/xr_teleoperate.git}"
XR_TELEOPERATE_REV="1cb9c7fb21af24e8191db59e4894a7a71150497f"
XR_TELEOPERATE_DIR="xr_teleoperate"
UNITREE_SDK2PY_REV="794fb2b3fd9165fd245a7b568698d9e97d8ac0a0"
UNITREE_SDK2PY_DIR="unitree_sdk2_python"

OPENPI_REV="581e07d73af36d336cef1ec9d7172553b2332193"
OPENPI_DIR_NAME="openpi-581e07d"
LEROBOT_REV="6674e368249472c91382eb54bb8501c94c7f0c56"
LEROBOT_DIR="lerobot-6674e36"
RLINF_REV="a4b6abe205d7942f45cf3e8843c3e72ce818729d"
RLINF_DIR="RLinf-a4b6abe"

command -v git >/dev/null 2>&1 || { echo "git is required" >&2; exit 1; }
export GIT_LFS_SKIP_SMUDGE=1

mkdir -p "${THIRD_PARTY_DIR}"

ensure_origin_url() {
  local repo_dir="$1"
  local url="$2"
  local current_url

  current_url="$(git -C "${repo_dir}" remote get-url origin 2>/dev/null || true)"
  if [[ -z "${current_url}" ]]; then
    git -C "${repo_dir}" remote add origin "${url}"
  elif [[ "${current_url}" != "${url}" ]]; then
    git -C "${repo_dir}" remote set-url origin "${url}"
  fi
}

apply_patch_once() {
  local label="$1"
  local repo_dir="$2"
  local patch_file="$3"

  if git -C "${repo_dir}" apply --check -R "${patch_file}" >/dev/null 2>&1; then
    echo "[${LOG_PREFIX}] ${label} patch already applied"
    return
  fi
  echo "[${LOG_PREFIX}] applying ${label} patch"
  git -C "${repo_dir}" apply "${patch_file}"
}

checkout_ref() {
  local name="$1"
  local url="$2"
  local ref="$3"
  local repo_dir="${THIRD_PARTY_DIR}/${name}"
  local current_commit target_commit

  if [[ ! -d "${repo_dir}/.git" ]]; then
    echo "[${LOG_PREFIX}] initializing ${name} @ ${ref}"
    mkdir -p "${repo_dir}"
    git -C "${repo_dir}" init
  fi
  ensure_origin_url "${repo_dir}" "${url}"
  if [[ "${ref}" =~ ^[0-9a-f]{40}$ ]]; then
    # A commit never moves, so fetch it once and reuse it on every later run.
    if ! git -C "${repo_dir}" rev-parse --verify --quiet "${ref}^{commit}" >/dev/null; then
      git -C "${repo_dir}" fetch --depth=1 --no-tags --filter=blob:none origin "${ref}" || return 1
    fi
    target_commit="$(git -C "${repo_dir}" rev-parse "${ref}^{commit}")"
  elif git -C "${repo_dir}" rev-parse --verify --quiet "refs/tags/${ref}^{commit}" >/dev/null; then
    # A release tag does not move either. Its first fetch recorded it below, so later runs
    # resolve it offline. That includes a container's first start, which reuses the
    # checkouts that the image build fetched.
    target_commit="$(git -C "${repo_dir}" rev-parse "refs/tags/${ref}^{commit}")"
  else
    # A branch moves, so fetch it on every run and resolve through FETCH_HEAD. `fetch origin
    # main` writes no local ref, and once any commit of that name existed a name lookup would
    # freeze the checkout at whatever main was the day the machine was first set up. Peel to
    # the commit: for an annotated release tag FETCH_HEAD names the tag object, which never
    # equals HEAD, so every rerun would force a checkout over local edits.
    git -C "${repo_dir}" fetch --depth=1 --no-tags --filter=blob:none origin "${ref}" || return 1
    target_commit="$(git -C "${repo_dir}" rev-parse "FETCH_HEAD^{commit}")"
    # FETCH_HEAD records whether the remote resolved the name as a tag or a branch. Keep a tag
    # so the branch above finds it next time; a branch gets no local ref and is fetched again.
    if grep -qsF $'\t'"tag '${ref}' of " "$(git -C "${repo_dir}" rev-parse --absolute-git-dir)/FETCH_HEAD"; then
      git -C "${repo_dir}" update-ref "refs/tags/${ref}" "${target_commit}"
    fi
  fi
  current_commit="$(git -C "${repo_dir}" rev-parse --verify HEAD 2>/dev/null || true)"
  if [[ "${current_commit}" != "${target_commit}" ]]; then
    git -C "${repo_dir}" checkout -f "${target_commit}" || return 1
    echo "[${LOG_PREFIX}] ${name} @ ${ref} is now ${target_commit}"
  fi
}

checkout_sparse_ref() {
  local name="$1"
  local url="$2"
  local ref="$3"
  local sparse_path="$4"
  local repo_dir="${THIRD_PARTY_DIR}/${name}"
  local current_commit target_commit

  if [[ ! -d "${repo_dir}/.git" ]]; then
    echo "[${LOG_PREFIX}] initializing ${name} @ ${ref} (${sparse_path} only)"
    mkdir -p "${repo_dir}"
    git -C "${repo_dir}" init
  fi
  ensure_origin_url "${repo_dir}" "${url}"
  git -C "${repo_dir}" sparse-checkout init --cone
  git -C "${repo_dir}" sparse-checkout set "${sparse_path}"
  if ! git -C "${repo_dir}" rev-parse --verify --quiet "${ref}^{commit}" >/dev/null; then
    git -C "${repo_dir}" fetch --depth=1 --no-tags --filter=blob:none origin "${ref}" || return 1
  fi
  target_commit="$(git -C "${repo_dir}" rev-parse "${ref}^{commit}")"
  current_commit="$(git -C "${repo_dir}" rev-parse --verify HEAD 2>/dev/null || true)"
  if [[ "${current_commit}" != "${target_commit}" ]]; then
    git -C "${repo_dir}" checkout -f "${ref}"
  fi
}

# Checkouts that single targets select are named, so reordering the lists below cannot
# silently point a target at the wrong repository.
ISAACLAB_ARENA_CHECKOUT="${ISAACLAB_ARENA_DIR}|https://github.com/isaac-sim/IsaacLab-Arena.git|${ISAACLAB_ARENA_REV}"
SENSOR_SIM_CHECKOUT="${I4H_SENSOR_SIM_DIR}|${I4H_SENSOR_SIM_URL}|${I4H_SENSOR_SIM_REF}"
DIGITAL_TWIN_CHECKOUT="${I4H_DIGITAL_TWIN_DIR}|${I4H_DIGITAL_TWIN_URL}|${I4H_DIGITAL_TWIN_REF}"

arena_checkouts=(
  "${ISAACLAB_DIR}|https://github.com/isaac-sim/IsaacLab.git|${ISAACLAB_REV}"
  "${LEISAAC_DIR}|https://github.com/LightwheelAI/leisaac.git|${LEISAAC_REV}"
  "${ISAACLAB_ARENA_CHECKOUT}"
  # Arena installs its client from the immutable Git source in arena/pyproject.toml.
  # The local GR00T N1.6 checkout below belongs only to the isolated policy service.
  "${I4H_PHYSICS_SIM_DIR}|https://github.com/isaac-for-healthcare/i4h-physics-simulation.git|${I4H_PHYSICS_SIM_REF}"
  "${SENSOR_SIM_CHECKOUT}"
  # tools/patient_twin, not arena, consumes this one. It rides along with the arena target so
  # that a scoped `I4H_THIRD_PARTY_TARGET=arena` still produces a runnable twin pipeline.
  "${DIGITAL_TWIN_CHECKOUT}"
)
policy_checkouts=(
  "${GR00T_15_DIR}|https://github.com/NVIDIA/Isaac-GR00T.git|${GR00T_15_REV}"
  "${GR00T_16_DIR}|https://github.com/NVIDIA/Isaac-GR00T.git|${GR00T_16_REV}"
  "${GR00T_17_DIR}|https://github.com/NVIDIA/Isaac-GR00T.git|${GR00T_17_REV}"
  "${OPENPI_DIR_NAME}|https://github.com/Physical-Intelligence/openpi.git|${OPENPI_REV}"
  "${LEROBOT_DIR}|https://github.com/huggingface/lerobot.git|${LEROBOT_REV}"
  "${RLINF_DIR}|https://github.com/RLinf/RLinf.git|${RLINF_REV}"
  "${POLICY_ARENA_DIR}|https://github.com/isaac-sim/IsaacLab-Arena.git|${POLICY_ARENA_REV}"
)

tactile_checkouts=(
  "${GR00T_17_TACTILE_DIR}|https://github.com/NVIDIA/Isaac-GR00T.git|${GR00T_17_REV}"
  "${SHARPA_DEFORM_ENCODER_DIR}|https://github.com/sharpa-robotics/sharpawave-deform-encoder.git|${SHARPA_DEFORM_ENCODER_REV}"
  "${UNITREE_SDK2PY_DIR}|https://github.com/unitreerobotics/unitree_sdk2_python.git|${UNITREE_SDK2PY_REV}"
)

# The T-Rex repository holds a full VLA; only its tactile_vqvae package is imported. The
# URDF repository holds every SharpaWave variant; wave_01 is the hand on the H2. The
# teleoperation repository holds XR tooling and assets; only its teleop package is imported.
checkout_tactile_sparse() {
  checkout_sparse_ref \
    "${TREX_DIR}" \
    "https://github.com/ZhuoyangLiu2005/T-Rex.git" \
    "${TREX_REV}" \
    "tactile_vqvae"
  checkout_sparse_ref \
    "${SHARPA_URDF_DIR}" \
    "https://github.com/sharpa-robotics/sharpa-urdf-usd-xml.git" \
    "${SHARPA_URDF_REV}" \
    "wave_01"
  checkout_sparse_ref \
    "${XR_TELEOPERATE_DIR}" \
    "${XR_TELEOPERATE_URL}" \
    "${XR_TELEOPERATE_REV}" \
    "teleop"
}

checkouts=()
case "$TARGET" in
  all)
    checkouts=("${arena_checkouts[@]}" "${policy_checkouts[@]}" "${tactile_checkouts[@]}")
    checkout_sparse_ref \
      "${ISAACSIM_SKILLS_DIR}" \
      "https://github.com/isaac-sim/IsaacSim.git" \
      "${ISAACSIM_SKILLS_REV}" \
      "skills"
    checkout_tactile_sparse
    ;;
  arena)
    checkouts=("${arena_checkouts[@]}")
    checkout_sparse_ref \
      "${ISAACSIM_SKILLS_DIR}" \
      "https://github.com/isaac-sim/IsaacSim.git" \
      "${ISAACSIM_SKILLS_REV}" \
      "skills"
    ;;
  patient-twin)
    checkouts=("${DIGITAL_TWIN_CHECKOUT}")
    ;;
  sensor-simulation)
    checkouts=("${SENSOR_SIM_CHECKOUT}")
    ;;
  tasks/gr00t_n15)
    checkouts=("${policy_checkouts[0]}")
    ;;
  tasks/gr00t_n16)
    # N1.6 imports reusable configuration from IsaacLab-Arena.
    checkouts=("${policy_checkouts[6]}" "${policy_checkouts[1]}")
    ;;
  tasks/gr00t_n17)
    checkouts=("${policy_checkouts[2]}")
    ;;
  tasks/gr00t_n17_tactile)
    checkouts=("${tactile_checkouts[@]}")
    checkout_tactile_sparse
    ;;
  tasks/openpi_pi0)
    checkouts=("${policy_checkouts[3]}" "${policy_checkouts[4]}")
    ;;
  *)
    echo "unsupported third-party target: $TARGET" >&2
    exit 2
    ;;
esac

for spec in "${checkouts[@]}"; do
  IFS="|" read -r name url ref <<<"${spec}"
  if ! checkout_ref "${name}" "${url}" "${ref}"; then
    echo "[${LOG_PREFIX}] checkout failed: ${url} @ ${ref}. Verify repository access and Git authentication." >&2
    exit 1
  fi
done

# Sensor simulation and the patient twin used to be checked out under *-internal names. The
# projects no longer read those directories; say so rather than leave a stale copy to be
# mistaken for the pinned one.
for retired in i4h-physics-simulation-internal i4h-sensor-simulation-internal i4h-digital-twin-internal; do
  if [[ -d "${THIRD_PARTY_DIR}/${retired}" ]]; then
    echo "[${LOG_PREFIX}] third_party/${retired} is no longer used (now ${retired%-internal});" \
      "remove it with: rm -rf third_party/${retired}" >&2
  fi
done

# A ref that resolves cleanly can still be the wrong solver. The catheter scenes need a
# coupled-arm contract that i4h-physics-simulation has carried only since v0.9.0,
# so an older pin or a bisect ref can land a tree without it, and then setup succeeds and
# the run fails much later as a missing attribute during solver initialization -- which
# reads like a scene bug. Fail here instead, while the ref that produced the tree is still
# in hand and before Isaac Sim or RLinf has started.
#
# A presence check on the source rather than a signature check: these are Warp solver methods
# whose call sites are built at runtime, so there is nothing importable to introspect without
# standing up the solver, and `proximal_reaction` may be a property rather than a def. A ref
# that lacks the contract does not mention the names at all, which is the case worth catching.
if [[ -d "${THIRD_PARTY_DIR}/${I4H_PHYSICS_SIM_DIR}/.git" ]]; then
  missing_solver_api=()
  for symbol in register_rod set_root_pose_gpu proximal_reaction; do
    grep -rqw --include='*.py' "${symbol}" "${THIRD_PARTY_DIR}/${I4H_PHYSICS_SIM_DIR}" \
      || missing_solver_api+=("${symbol}")
  done
  if [[ "${#missing_solver_api[@]}" -gt 0 ]]; then
    echo "[${LOG_PREFIX}] i4h-physics-simulation @ ${I4H_PHYSICS_SIM_REF} does not carry the" >&2
    echo "[${LOG_PREFIX}] coupled-arm solver contract: ${missing_solver_api[*]}" >&2
    echo "[${LOG_PREFIX}] The catheter arm scenes need physics simulation v0.9.0 or later. Unset" >&2
    echo "[${LOG_PREFIX}] I4H_PHYSICS_SIM_REF to use the release default, or set it to a commit that" >&2
    echo "[${LOG_PREFIX}] carries the contract." >&2
    exit 1
  fi
  echo "[${LOG_PREFIX}] i4h-physics-simulation carries the coupled-arm solver contract"

  # Same reasoning for --patient-twin given once per environment, which needs the solver's
  # per-env anatomy batch: one vessel tree, route and catheter length per environment.
  missing_solver_api=()
  for symbol in from_trees from_envs env_segment_lengths; do
    grep -rqw --include='*.py' "${symbol}" "${THIRD_PARTY_DIR}/${I4H_PHYSICS_SIM_DIR}" \
      || missing_solver_api+=("${symbol}")
  done
  if [[ "${#missing_solver_api[@]}" -gt 0 ]]; then
    echo "[${LOG_PREFIX}] i4h-physics-simulation @ ${I4H_PHYSICS_SIM_REF} does not carry the" >&2
    echo "[${LOG_PREFIX}] per-environment anatomy solver contract: ${missing_solver_api[*]}" >&2
    echo "[${LOG_PREFIX}] Unset I4H_PHYSICS_SIM_REF to use the pinned default, or set it to a commit" >&2
    echo "[${LOG_PREFIX}] that carries the contract." >&2
    exit 1
  fi
  echo "[${LOG_PREFIX}] i4h-physics-simulation carries the per-environment anatomy solver contract"
  # The pinned physics revision reads Model.body_label and accepts E+1 masks;
  # the previous host-side ModelBuilder lookup patch is no longer needed.
fi

if [[ -d "${THIRD_PARTY_DIR}/${ISAACLAB_DIR}/.git" ]]; then
  apply_patch_once "Isaac Lab Newton 1.9 VBD optional default" \
    "${THIRD_PARTY_DIR}/${ISAACLAB_DIR}" \
    "${THIRD_PARTY_DIR}/isaaclab_newton19_vbd.patch"

  apply_patch_once "Isaac Lab Newton 1.9 automatic deformable groups" \
    "${THIRD_PARTY_DIR}/${ISAACLAB_DIR}" \
    "${THIRD_PARTY_DIR}/isaaclab_newton19_deformables.patch"

  apply_patch_once "Isaac Lab Newton 1.9 actuator base class" \
    "${THIRD_PARTY_DIR}/${ISAACLAB_DIR}" \
    "${THIRD_PARTY_DIR}/isaaclab_newton19_actuators.patch"

  apply_patch_once "Isaac Lab Newton 1.9 metadata and cloner" \
    "${THIRD_PARTY_DIR}/${ISAACLAB_DIR}" \
    "${THIRD_PARTY_DIR}/isaaclab_newton19_metadata.patch"

  # Upgrade the previous contact patch before checking the corrected full patch.
  if git -C "${THIRD_PARTY_DIR}/${ISAACLAB_DIR}" apply --check \
    "${THIRD_PARTY_DIR}/isaaclab_newton19_optional_observables.patch" >/dev/null 2>&1; then
    apply_patch_once "Isaac Lab Newton 1.9 optional solver observables" \
      "${THIRD_PARTY_DIR}/${ISAACLAB_DIR}" \
      "${THIRD_PARTY_DIR}/isaaclab_newton19_optional_observables.patch"
  fi
  apply_patch_once "Isaac Lab Newton 1.9 contact observables" \
    "${THIRD_PARTY_DIR}/${ISAACLAB_DIR}" \
    "${THIRD_PARTY_DIR}/isaaclab_newton19_contact_observables.patch"

  # Isaac Lab 3.0 resolves the Pink IK mesh_path as a single file, but Pinocchio takes a mesh
  # package directory; the H2 + Sharpa URDF needs one for its relative mesh paths.
  apply_patch_once "Isaac Lab Pink IK local mesh directory" \
    "${THIRD_PARTY_DIR}/${ISAACLAB_DIR}" \
    "${THIRD_PARTY_DIR}/isaaclab_pink_ik_local_mesh_dir.patch"
  # A hard sim.reset() (record_demos.py, first reset) dispatched the Newton rebind before the asset's
  # view exists again; NVBug 7216433.
  apply_patch_once "Isaac Lab Newton rigid object and articulation rebind after a hard reset" \
    "${THIRD_PARTY_DIR}/${ISAACLAB_DIR}" \
    "${THIRD_PARTY_DIR}/isaaclab_newton_rebind_after_reset.patch"
  # Recognizes fresh, previous and current isaaclab_teleop_no_record.patch installations, also
  # under the accept and solver-reset patches below, which it lifts while checking and puts back.
  python3 "${SCRIPT_DIR}/../scripts/apply_teleop_patch.py" "${THIRD_PARTY_DIR}/${ISAACLAB_DIR}"
  # Scenes without a success term (tablecloth) save a demonstration only when the operator presses [A].
  apply_patch_once "Isaac Lab teleop accept control" \
    "${THIRD_PARTY_DIR}/${ISAACLAB_DIR}" \
    "${THIRD_PARTY_DIR}/isaaclab_teleop_accept.patch"
  apply_patch_once "Isaac Lab teleop solver reset boundary" \
    "${THIRD_PARTY_DIR}/${ISAACLAB_DIR}" \
    "${THIRD_PARTY_DIR}/isaaclab_teleop_solver_reset.patch"
  apply_patch_once "Isaac Lab native teleop accept control" \
    "${THIRD_PARTY_DIR}/${ISAACLAB_DIR}" \
    "${THIRD_PARTY_DIR}/isaaclab_teleop_native_accept.patch"
  # Isaac Lab 3.0's replay_demos.py builds a keyboard for pause/resume unconditionally, which
  # fails without a Kit window; headless replays need it skipped.
  # The keyboard window check then replaces that patch's try/except with a check made before the keyboard is
  # built: the caught constructor still left a half-built keyboard, whose __del__ printed a Traceback (NVBug
  # 7220934). It edits the first patch's lines, so once it is in, the first patch no longer reverse-applies;
  # skip the first patch then instead of applying it a second time.
  if ! git -C "${THIRD_PARTY_DIR}/${ISAACLAB_DIR}" apply --check -R \
    "${THIRD_PARTY_DIR}/isaaclab_replay_demos_keyboard_window.patch" >/dev/null 2>&1; then
    apply_patch_once "Isaac Lab headless replay_demos" \
      "${THIRD_PARTY_DIR}/${ISAACLAB_DIR}" \
      "${THIRD_PARTY_DIR}/isaaclab_replay_demos_headless.patch"
  fi
  apply_patch_once "Isaac Lab replay_demos keyboard window check" \
    "${THIRD_PARTY_DIR}/${ISAACLAB_DIR}" \
    "${THIRD_PARTY_DIR}/isaaclab_replay_demos_keyboard_window.patch"
  # EpisodeData retains a singleton env dimension in recorded states. Compare the selected
  # states with matching shapes, and report non-finite values as mismatches.
  apply_patch_once "Isaac Lab replay state validation" \
    "${THIRD_PARTY_DIR}/${ISAACLAB_DIR}" \
    "${THIRD_PARTY_DIR}/isaaclab_replay_state_validation.patch"
fi

if [[ -d "${THIRD_PARTY_DIR}/${LEISAAC_DIR}/.git" ]]; then
  apply_patch_once "leisaac HDF5/CUDA" \
    "${THIRD_PARTY_DIR}/${LEISAAC_DIR}" \
    "${THIRD_PARTY_DIR}/leisaac_hdf5_cuda_fix.patch"

  apply_patch_once "LeIsaac Isaac Lab 3 ActionTermCfg export" \
    "${THIRD_PARTY_DIR}/${LEISAAC_DIR}" \
    "${THIRD_PARTY_DIR}/leisaac_isaaclab3_action_term_cfg.patch"
fi

if [[ -d "${THIRD_PARTY_DIR}/${ISAACLAB_ARENA_DIR}/.git" ]]; then
  apply_patch_once "IsaacLab-Arena G1 WBC default_base_height cfg" \
    "${THIRD_PARTY_DIR}/${ISAACLAB_ARENA_DIR}" \
    "${THIRD_PARTY_DIR}/isaaclab_arena_wbc_default_base_height.patch"

  # The G1 whole-body controller's ONNX sessions take I4H_ORT_INTRA_OP_THREADS, which run.sh
  # sets on aarch64: a thread per core slowed every step on a 72-core DGX Station (NVBug 7198525).
  apply_patch_once "IsaacLab-Arena G1 WBC ONNX thread cap" \
    "${THIRD_PARTY_DIR}/${ISAACLAB_ARENA_DIR}" \
    "${THIRD_PARTY_DIR}/isaaclab_arena_wbc_onnx_threads.patch"

  # Numerical components own construction/reset and must use their custom host in every runner.
  apply_patch_once "IsaacLab-Arena custom numerical host entry point" \
    "${THIRD_PARTY_DIR}/${ISAACLAB_ARENA_DIR}" \
    "${THIRD_PARTY_DIR}/isaaclab_arena_custom_env.patch"

  # Slice-reset, modality-image and legacy-Franka fixes are upstream in this pin.
  apply_patch_once "IsaacLab-Arena policy runner ends when its window closes" \
    "${THIRD_PARTY_DIR}/${ISAACLAB_ARENA_DIR}" \
    "${THIRD_PARTY_DIR}/isaaclab_arena_policy_runner_window_close.patch"

  apply_patch_once "IsaacLab-Arena native Isaac Lab 3 viewport recording" \
    "${THIRD_PARTY_DIR}/${ISAACLAB_ARENA_DIR}" \
    "${THIRD_PARTY_DIR}/isaaclab_arena_native_viewport_video.patch"

  # NVBug 6953999: a scene that opts in gets a new PhysX scene before every episode after the first.
  apply_patch_once "IsaacLab-Arena fresh physics scene per episode hook" \
    "${THIRD_PARTY_DIR}/${ISAACLAB_ARENA_DIR}" \
    "${THIRD_PARTY_DIR}/isaaclab_arena_fresh_physics_per_episode.patch"
fi

if [[ -d "${THIRD_PARTY_DIR}/${LEROBOT_DIR}/.git" ]]; then
  apply_patch_once "LeRobot datasets>=4 + pyav VideoReader compat" \
    "${THIRD_PARTY_DIR}/${LEROBOT_DIR}" \
    "${THIRD_PARTY_DIR}/lerobot_datasets_v4_compat.patch"
fi

if [[ -d "${THIRD_PARTY_DIR}/${GR00T_15_DIR}/.git" ]]; then
  # The load patch edits the model loading the future-tokens patch added, so once both are
  # applied only the load patch reverses cleanly; it stands for the pair.
  if git -C "${THIRD_PARTY_DIR}/${GR00T_15_DIR}" apply --check -R \
    "${THIRD_PARTY_DIR}/gr00t_n15_load_on_device.patch" >/dev/null 2>&1; then
    echo "[${LOG_PREFIX}] Isaac-GR00T N1.5 action-head future tokens and load-on-device patches already applied"
  else
    apply_patch_once "Isaac-GR00T N1.5 action-head future tokens" \
      "${THIRD_PARTY_DIR}/${GR00T_15_DIR}" \
      "${THIRD_PARTY_DIR}/gr00t_action_head_future_tokens.patch"
    apply_patch_once "Isaac-GR00T N1.5 load-on-device" \
      "${THIRD_PARTY_DIR}/${GR00T_15_DIR}" \
      "${THIRD_PARTY_DIR}/gr00t_n15_load_on_device.patch"
  fi
fi

if [[ -d "${THIRD_PARTY_DIR}/${GR00T_16_DIR}/.git" ]]; then
  apply_patch_once "Isaac-GR00T N1.6 load-on-device" \
    "${THIRD_PARTY_DIR}/${GR00T_16_DIR}" \
    "${THIRD_PARTY_DIR}/gr00t_n16_load_on_device.patch"
fi

if [[ -d "${THIRD_PARTY_DIR}/${GR00T_17_TACTILE_DIR}/.git" ]]; then
  apply_patch_once "Isaac-GR00T N1.7 tactile" \
    "${THIRD_PARTY_DIR}/${GR00T_17_TACTILE_DIR}" \
    "${THIRD_PARTY_DIR}/gr00t_n17_tactile.patch"
fi

if [[ -d "${THIRD_PARTY_DIR}/${UNITREE_SDK2PY_DIR}/.git" ]]; then
  apply_patch_once "unitree_sdk2_python CycloneDDS networkConfig" \
    "${THIRD_PARTY_DIR}/${UNITREE_SDK2PY_DIR}" \
    "${THIRD_PARTY_DIR}/unitree_sdk2_network_config.patch"
fi

if [[ -d "${THIRD_PARTY_DIR}/${RLINF_DIR}/.git" ]]; then
  apply_patch_once "RLinf video encoding and collective error propagation" \
    "${THIRD_PARTY_DIR}/${RLINF_DIR}" \
    "${THIRD_PARTY_DIR}/rlinf_training_failures.patch"

  apply_patch_once "RLinf GR00T N1.7 patch embedding and optimizer progress" \
    "${THIRD_PARTY_DIR}/${RLINF_DIR}" \
    "${THIRD_PARTY_DIR}/rlinf_gr00t_training.patch"

  apply_patch_once "RLinf channel failure propagation" \
    "${THIRD_PARTY_DIR}/${RLINF_DIR}" \
    "${THIRD_PARTY_DIR}/rlinf_channel_failures.patch"
fi

if [[ -d "${THIRD_PARTY_DIR}/${GR00T_17_DIR}/.git" ]]; then
  # NVBug 7203814: lets nvidia/GR00T-H-N1.7 load as a fine-tune base. Training, serving and
  # RLinf all import this one checkout. The model and image-transform hunks are Apache 2.0 code
  # ported from https://github.com/NVIDIA-Medtech/GR00T-H at d8369db7c85ae0ae9f2cbd08b5ec2ca52d69af55.
  apply_patch_once "Isaac-GR00T N1.7 GR00T-H checkpoint support" \
    "${THIRD_PARTY_DIR}/${GR00T_17_DIR}" \
    "${THIRD_PARTY_DIR}/gr00t_n17_gr00t_h_base.patch"
fi

OPENPI_DIR="${THIRD_PARTY_DIR}/${OPENPI_DIR_NAME}"
OPENPI_PYPROJECT="${OPENPI_DIR}/pyproject.toml"
OPENPI_UTILS="${OPENPI_DIR}/src/openpi/training/utils.py"
OPENPI_LEROBOT_SOURCE="lerobot = { path = \"../${LEROBOT_DIR}\", editable = true }"

if [[ -d "${OPENPI_DIR}/.git" ]] && grep -q "opt_state: optax\.OptState" "${OPENPI_UTILS}"; then
  echo "[${LOG_PREFIX}] patching ${OPENPI_UTILS}"
  sed -i -e 's/opt_state: optax\.OptState/opt_state: Any/' "${OPENPI_UTILS}"
fi
if [[ -d "${OPENPI_DIR}/.git" ]] && grep -q '"jax\[cuda12\]==0\.5\.0"' "${OPENPI_PYPROJECT}"; then
  echo "[${LOG_PREFIX}] patching ${OPENPI_PYPROJECT} (jax 0.5.0 -> 0.5.3)"
  sed -i -e 's/"jax\[cuda12\]==0\.5\.0"/"jax[cuda12]==0.5.3"/' "${OPENPI_PYPROJECT}"
fi

LEROBOT_PYPROJECT="${THIRD_PARTY_DIR}/${LEROBOT_DIR}/pyproject.toml"
if [[ -f "${LEROBOT_PYPROJECT}" ]] && grep -q -E '(^|")pyav' "${LEROBOT_PYPROJECT}"; then
  echo "[${LOG_PREFIX}] patching lerobot pyproject pyav -> av"
  sed -i -E -e 's/^pyav([[:space:]]*=)/av\1/g' -e 's/"pyav/"av/g' "${LEROBOT_PYPROJECT}"
fi

if [[ -f "${OPENPI_PYPROJECT}" ]] && ! grep -Fxq "${OPENPI_LEROBOT_SOURCE}" "${OPENPI_PYPROJECT}"; then
  echo "[${LOG_PREFIX}] rewriting openpi's lerobot source to local path"
  sed -i -E -e "s#^lerobot = \\{ (git|path) = .*#${OPENPI_LEROBOT_SOURCE}#" "${OPENPI_PYPROJECT}"
fi

if [[ ! -f "${OPENPI_DIR}/src/openpi/train.py" && -f "${OPENPI_DIR}/scripts/train.py" ]]; then
  cp "${OPENPI_DIR}/scripts/train.py" "${OPENPI_DIR}/src/openpi/train.py"
fi
if [[ ! -f "${OPENPI_DIR}/src/openpi/compute_norm_stats.py" && -f "${OPENPI_DIR}/scripts/compute_norm_stats.py" ]]; then
  cp "${OPENPI_DIR}/scripts/compute_norm_stats.py" "${OPENPI_DIR}/src/openpi/compute_norm_stats.py"
fi
