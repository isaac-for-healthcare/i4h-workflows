#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Serve Cosmos 3 for transfer-control video-to-video.
#
# The prebuilt cosmos3-generator NIM does not expose transfer controls — only
# text-to-video and image-to-video — so restyling a recorded camera stream goes
# through the vLLM-Omni build instead.
#
# The server downloads gated Hugging Face repositories while it starts (the
# Cosmos 3 weights and the nvidia/Cosmos-1.0-Guardrail guardrail), so export an
# HF_TOKEN whose account has been granted access to them before running it;
# serve.sh passes the token into the container when it is set.
#
#   ./tools/cosmos/scripts/serve.sh              # foreground, port 8000
#   COSMOS3_PORT=8010 ./tools/cosmos/scripts/serve.sh
#
# GPU memory: vLLM-Omni's Cosmos3-Super recipe lists 2x H200 or B300 (about
# 61.5 GiB per GPU) as its minimum. This script serves one GPU with layerwise
# offload; whether a transfer request fits there has not been measured. On one
# GPU, COSMOS3_MODEL=nvidia/Cosmos3-Nano is the smaller model with the same
# transfer controls.
#
# Transfer request (the upstream recipe's; not yet run end to end against
# i4h recordings). For a clip that `i4h-cosmos export` wrote, run from
# COSMOS3_WORKDIR (default: the directory serve.sh was started in), with N the
# clip's frame count, which import requires to equal the demo's action count
# (`ffprobe -v error -count_frames -select_streams v:0 -show_entries
# stream=nb_read_frames -of csv=p=0 out/demo_0__room.mp4` prints it):
#
#   mkdir -p augmented resized
#   curl -sS -X POST "http://localhost:${COSMOS3_PORT:-8000}/v1/videos/sync" \
#     -H 'Accept: video/mp4' \
#     --form-string "model=${COSMOS3_MODEL:-nvidia/Cosmos3-Super}" \
#     --form-string 'prompt=<the restyled scene, e.g. an operating room under warm light>' \
#     -F input_reference=@out/demo_0__room.mp4 \
#     --form-string num_frames=N \
#     --form-string 'extra_params={"edge": true, "max_frames": N, "resolution": "480"}' \
#     -o augmented/demo_0__room.mp4
#
# - Controls: "edge" and "blur" are computed from input_reference. A
#   precomputed depth or segmentation video goes in as
#   {"depth": {"control_path": "/workspace/<path relative to COSMOS3_WORKDIR>"}}
#   (COSMOS3_WORKDIR, default the directory serve.sh was started in, is
#   mounted at /workspace and --allowed-local-media-path / admits it),
#   or is uploaded with -F control_reference=@<file>.
# - Frame count: `i4h-cosmos import` refuses a clip whose frame count differs
#   from the demo's actions. Transfer runs in chunks of
#   num_video_frames_per_chunk (default 93) and, per vLLM-Omni's code, decodes
#   and returns min(max_frames, num_frames) frames, so set both to N.
# - Size: transfer returns fixed size buckets, not the camera's size (a
#   640x480 camera comes back at 736x544 with "resolution": "480", 1104x832
#   at 720). Import stores whatever size it is given, so resize the clip back
#   to the camera's size before importing it:
#     ffmpeg -i augmented/demo_0__room.mp4 -vf scale=640:480 -frames:v N \
#       resized/demo_0__room.mp4
#   Keep the {demo}__{camera}.mp4 names, then run `i4h-cosmos import`.
#
# References, at the revisions this was written against:
#   https://github.com/vllm-project/vllm-omni/blob/0c6a372f/recipes/cosmos3/Cosmos3-Super.md
#   https://github.com/vllm-project/vllm-omni/blob/0c6a372f/recipes/cosmos3/Cosmos3-Nano.md
#     ("Transfer controls" and the transfer examples under "Verification")
#   https://github.com/nvidia/cosmos/blob/404b9bf2/cookbooks/cosmos3/generator/transfer/run_video_transfer_with_vllm_omni.ipynb
set -euo pipefail

IMAGE="${COSMOS3_IMAGE:-vllm/vllm-omni:cosmos3}"
MODEL="${COSMOS3_MODEL:-nvidia/Cosmos3-Super}"
PORT="${COSMOS3_PORT:-8000}"
TP="${COSMOS3_TENSOR_PARALLEL:-1}"
HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
WORKDIR="${COSMOS3_WORKDIR:-$PWD}"

command -v docker >/dev/null 2>&1 || { echo "docker is required" >&2; exit 1; }
mkdir -p "$HF_HOME"

token_args=()
[ -z "${HF_TOKEN:-}" ] || token_args=(-e HF_TOKEN)

exec docker run --runtime nvidia --gpus all --rm --ipc=host \
  "${token_args[@]}" \
  -v "${HF_HOME}:/root/.cache/huggingface" \
  -v "${WORKDIR}:/workspace" \
  -p "${PORT}:8000" \
  -w /workspace \
  "$IMAGE" \
  vllm serve "$MODEL" \
    --omni \
    --model-class-name Cosmos3OmniDiffusersPipeline \
    --allowed-local-media-path / \
    --tensor-parallel-size "$TP" \
    --enable-layerwise-offload \
    --port 8000 \
    --init-timeout 1800
