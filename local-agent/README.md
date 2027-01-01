# Local i4h Agent

Run this repository's root-level i4h workflow skills with a local SGLang model server and OpenCode.

## Requirements

- NVIDIA GPU with Docker GPU support, or the `nvidia-hosted` profile below, which needs no local GPU.
- Default local profile `nemotron-3.5-lightning` (Nemotron 3.5 Lightning 30B-A3B BF16):
  - Needs one Blackwell GPU with 96 GB or more.
  - SGLang runs on GPU 1 when the host has one, otherwise on GPU 0, and reserves 85% of that GPU for the weights and a 256K-token cache, but at most 82 GiB (`I4H_AGENT_GPU_MEM_CAP_GIB`), what 85% of a 96 GB GPU is. A larger GPU keeps the rest for the skills. An `I4H_AGENT_GPU_UTIL` you set is used as is.
  - On a single-GPU workstation, Isaac Sim cannot share that GPU at the defaults. Use the `nvidia-hosted` profile, or lower `I4H_AGENT_GPU_UTIL` and the context (`I4H_AGENT_MAX_MODEL_LEN`).
- DGX Spark (GB10) is detected and uses `nemotron-3.5-lightning-dgx-spark-bf16`. `nemotron-3.5-lightning-nvfp4` has the smaller weights there. Both reserve 68% of the memory the model shares with Isaac Sim, about 82 GiB, which leaves about 35 GB for the simulator. If Isaac Sim still cannot create its GPU device, lower `I4H_AGENT_GPU_UTIL` and the context (`I4H_AGENT_MAX_MODEL_LEN`).
- DGX Station (GB300) is not detected separately and gets the default profile, which picks GPU index 1 if a second GPU is present. Set `I4H_AGENT_GPU` to the GB300's index. On a Station whose only GPU is the GB300, the server and the skills share it, and the cap leaves the skills about 170 GB.
- The profiles on this page are the tested local models.

Install the host tools once:

```bash
sudo apt update
sudo apt install npm tmux xclip -y
sudo npm install -g opencode-ai
```

The agent config sets OpenCode's `limit.input` and `compaction.reserved`; tested with OpenCode 1.19.3–1.19.6.

## Usage

```bash
./local-agent/run.sh start
./local-agent/run.sh agent
```

This starts the accuracy-first [Nemotron 3.5 Lightning BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) model and opens an interactive agent. DGX Spark settings and GPU selection are automatic.

To run a single prompt:

```bash
./local-agent/run.sh agent "run i4h-workflow-setup"
```

[Nemotron 3.5 Lightning NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4) has smaller, quantized weights and is an option for DGX Spark:

```bash
I4H_AGENT_PROFILE=nemotron-3.5-lightning-nvfp4 ./local-agent/run.sh start
```

Run `./local-agent/run.sh` without arguments to see server-management commands.

The model server listens on `127.0.0.1:8001` (`I4H_AGENT_PORT`) and takes no API key. `I4H_AGENT_HOST=0.0.0.0` serves the model and SGLang's admin endpoints to every host that can reach the port; if you bind one specific address, set `I4H_AGENT_BASE_URL` to match. A server that is already running, or that Docker restarts, keeps its old address until `./local-agent/run.sh stop` and `./local-agent/run.sh start`.

Agent shell commands share one tmux-backed session, so working-directory changes and exported variables remain available to later commands in the same agent workflow. The session starts with only `PATH`, `REPO_ROOT`, the `I4H_*` agent and vision settings (the vision key only as `I4H_AGENT_VL_API_KEY_FILE`, the path of a file that holds it), `CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_ORDER`, `DISPLAY` and `XAUTHORITY` from the agent's environment; the coding-model key and any other variable (for example `HF_TOKEN`) are not passed, so export what a command needs inside the agent workflow.

The shell adapter (`tmux-shell.sh`) refuses some commands before they run: git commands that discard uncommitted changes, stopping processes by name (`pkill`, `killall`, `kill $(pgrep ...)`; stop with `./local-agent/bridge.sh stop <scene>`, `./stop.sh <workflow>` or `kill <pid>`), and, while a live scene session from `bridge.sh start` is open, the bake steps `live_scene_edit.py export-scene` and `authoring_info.py snapshot` until `./local-agent/bridge.sh bake <scene> "<request>"` has recorded a quote of the user asking to bake, save or persist. One record covers one bake: a successful snapshot step uses it up, so baking edits made after it needs a new request, and a failed export or snapshot leaves it for the retry.
Under the Local Agent, `authoring_info.py snapshot` refuses an export older than the last live edit, so a snapshot of an earlier bake's `live_scene.json` after a refused export fails too.
While a recorded bake has no snapshot, the first `bridge.sh stop` under the Local Agent is refused and names the two missing commands; a repeated stop runs and says that the live edits were discarded, if the user asked to stop.
A stop that would lose unsaved edits is refused until the user's message asks for it ("Stop the bridge."); so is a second stop on one request while newer edits are unsaved.
`user_request.py` reads the user's message for the bridge and the OpenCode plugin alike. Only a plain instruction counts: "Save the scene.", "Bake all changes and stop.", "Stop the bridge.", "Add a rule-based task to my_workflow." A question, a remark, a robot told to stop or a file to save allows nothing; the agent then reports the live result and the user can give the instruction.
`bridge.sh start` and `stop` clear the record, and `bake` keeps a copy in the run directory as `bake_request.txt`.

The agent config loads `opencode-plugin/skill-gate.js`. A session must load a repository skill before file or shell tools run. Until one is loaded, each request to the model carries a line that says so. A first load of the general `i4h-workflow` skill is answered once with the routing table, so a request with a row of its own loads that row's skill; the repeated call runs. General `i4h-workflow` orientation permits inspection but does not satisfy operation prerequisites: scene tools and owning source edits require `i4h-workflow-scene-edit`; the pipeline requires `i4h-workflow-e2e`. Multiple skills coexist. Completed loads survive resume; compaction requires reloading. Children inherit completed parent loads rather than receiving an unconditional exemption.
The exact `Stop all` request retains its stop exception. `I4H_AGENT_SKILL_GATE=0` disables skill prerequisites, while execution authorization and evidence guards remain active.

The execution guard refuses unrequested privileged commands, ungranted e2e skips, recursive deletion, run relocation and file-tool rewriting of run artifacts. It does not infer permission from task keywords. A user can send `I4H authorization: {"privileged_command":"<exact shell command>"}` for one privileged command or `I4H authorization: {"skip_stages":["mimic","visualize"]}` to select omitted stages. Only actual, nonsynthetic user ingress grants permission. Never have the model manufacture a grant. Stage grants persist across resume and compaction; privileged grants are consumed once and not inherited by children.

The maintained e2e driver additionally checks Local Agent skip flags against the plugin's grant set, requires a fresh run directory and writes `execution.json` with stage statuses, process exit status and recorded validation counts. Missing, malformed or incomplete validation cannot pass. Once pipeline facts exist, the final pipeline reply is rendered from those facts instead of the model's completion claim. A direct human CLI invocation of skip flags remains an explicit caller selection.

The shell bake quote is still a separate, model-written receipt; it is not proof of what the user asked. The model writes the quote and the shell cannot see the user's messages: `bridge.sh bake` only checks that the quote contains bake, save or persist with no negation such as "don't" just before it. Source edits are subject to the plugin prerequisites. These omission guards are not an OS sandbox against arbitrary interpreters or code running with the same user permissions.

The plugin also refuses a direct write to an existing scene's class, manifest or `assets/<scene>.py` when the user's message asks only for a live edit, whether or not a live session is open. It decides that from the words of the message (bake, save, source, offline and similar), so it can refuse a source change that was meant: ask for the source change explicitly.

Under the Local Agent, `live_scene_edit.py export-scene` also needs a capture in the run directory that `capture-camera` or `capture-viewport` checked with `--check "<rubric>"`, which runs `vlcheck.py` and records its verdict or that the check was deferred. `vlcheck.py` allows 2048 reply tokens, reasoning included, and asks again with twice as many when the model reaches the limit before its answer.

The capture helper records the image digest and the check it performed. Export and bake verification reject records the helper did not write, records whose image or contents changed, and checks from another run; the execution guard refuses file-tool and ordinary shell writes to those records. If every fresh check is deferred, export runs the latest check again; if the vision model is still unavailable, report visual validation as deferred. A deferred check cannot establish a verified bake.

## Long sessions and the context window

`run.sh agent --continue` and `--session` chains share one OpenCode session. OpenCode compacts (summarises) it once a request reaches about `I4H_AGENT_MAX_MODEL_LEN - I4H_AGENT_OUTPUT_LIMIT - I4H_AGENT_COMPACTION_RESERVED` tokens: 208896 for the Nemotron profiles and 153600 for `nvidia-hosted`.

`Requested token count exceeds the model's maximum context length` means one step added more than that margin. Raise `I4H_AGENT_COMPACTION_RESERVED` (up to half of context − output), or start a new session instead of `--continue`. `opencode run` exits 1 on that error even if OpenCode then compacts and carries on.

Compaction is off if `OPENCODE_DISABLE_AUTOCOMPACT` is set or your own OpenCode config sets `compaction.auto: false`; either one brings the overflow back.

## Remote (NVIDIA-hosted) models

Use `nvidia-hosted` to run the coding and vision models on NVIDIA's hosted inference APIs instead of local SGLang. Model IDs are kept in the launch command because they differ between the public and internal endpoints.

Internal NVIDIA Inference keys from <https://inference.nvidia.com/> use:

```bash
export I4H_AGENT_API_KEY=sk-...
I4H_AGENT_PROFILE=nvidia-hosted \
I4H_AGENT_BASE_URL=https://inference-api.nvidia.com \
I4H_AGENT_MODEL=switchyard/openai/gpt-5.6-sol \
I4H_AGENT_VL_BASE_URL=https://inference-api.nvidia.com \
I4H_AGENT_VL_MODEL=nvidia/nvidia/nemotron-nano-12b-v2-vl \
./local-agent/run.sh agent
```

Public NVIDIA Build keys from <https://build.nvidia.com/> use [Nemotron 3 Ultra](https://build.nvidia.com/nvidia/nemotron-3-ultra-550b-a55b). The public endpoint retired Nemotron Nano 12B v2 VL on 2026-08-26, so serve the same vision model locally with vLLM first (about 30 GB of GPU memory; the rest stays free for Isaac Sim):

```bash
export I4H_AGENT_API_KEY=nvapi-...
mkdir -p ~/.cache/huggingface
VLLM_API_KEY="$I4H_AGENT_API_KEY" \
docker run -d --name i4h_vl --gpus device=0 --ipc=host -p 8002:8000 -e VLLM_API_KEY \
  --user "$(id -u):$(id -g)" -e "USER=${USER:-i4h}" -e "LOGNAME=${USER:-i4h}" -e HOME=/tmp -e HF_HOME=/hf-home \
  -v ~/.cache/huggingface:/hf-home \
  nvcr.io/nvidia/vllm:26.03.post1-py3 \
  python3 -m vllm.entrypoints.openai.api_server \
    --model nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-BF16 --trust-remote-code \
    --max-model-len 16384 --gpu-memory-utilization 0.35
```

`--user` keeps the cache yours, and `-e USER` / `-e LOGNAME` give vLLM a user name for an account the image does not list (without them Python's `getpass.getuser()` fails with `KeyError: 'getpwuid(): uid not found'` and the container exits); with rootless Docker, leave out `--user`, `-e USER`, `-e LOGNAME`, `-e HOME` and `-e HF_HOME` and mount at `/root/.cache/huggingface`. Repair a cache an earlier root container left with `sudo chown -R "$(id -u):$(id -g)" ~/.cache/huggingface`. `./local-agent/run.sh start` does the same for its own server: `I4H_AGENT_DOCKER_USER=auto` (the default) runs it as you, `image` as the image's default user (root), and `uid[:gid]` as that user; a custom `I4H_AGENT_PRELAUNCH` that installs packages into the image needs `image`.

The server accepts only your key (`VLLM_API_KEY`). Wait until `curl -s -H "Authorization: Bearer $I4H_AGENT_API_KEY" http://localhost:8002/v1/models` lists the model, then, in the same shell:

```bash
I4H_AGENT_PROFILE=nvidia-hosted \
I4H_AGENT_BASE_URL=https://integrate.api.nvidia.com \
I4H_AGENT_MODEL=nvidia/nemotron-3-ultra-550b-a55b \
I4H_AGENT_VL_BASE_URL=http://localhost:8002 \
I4H_AGENT_VL_MODEL=nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-BF16 \
./local-agent/run.sh agent
```

Stop the vision server with `docker rm -f i4h_vl`.

Keep API keys out of git. Under `./local-agent/run.sh`, the vision endpoint reuses `I4H_AGENT_API_KEY` unless `I4H_AGENT_VL_API_KEY` is set separately (`config.env`). Under `run.sh agent`, commands see only `I4H_AGENT_VL_API_KEY_FILE`, a private file under `$XDG_RUNTIME_DIR` (else /tmp) that lasts as long as the run; vlcheck.py and the annotator read it. A key file you export as `I4H_AGENT_VL_API_KEY_FILE` yourself is passed on unchanged, and `run.sh agent` stops if it cannot read it. Run on its own, `local-agent/vlcheck.py` reads `I4H_AGENT_VL_API_KEY`, or the file `I4H_AGENT_VL_API_KEY_FILE` names when that is unset, so export one of them first, for example `export I4H_AGENT_VL_API_KEY="$I4H_AGENT_API_KEY"`.

Under the Local Agent, capture and `verify-bake` operations require `--check`. A bake is verified only when bounds agree and every required camera has a fresh MATCH verdict. A deferred VLM, missing capture or MISMATCH remains unverified and the bake comparison exits nonzero.
