// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// User grants come only from nonsynthetic user messages. This is an omission
// guard, not an OS sandbox against arbitrary code with the user's permissions.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, unlinkSync, writeFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { basename, dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { isInspection, isPipeline, isPipelineCommand, shellCommands } from "./shell-commands.js";
import { RunEvidence } from "./run-evidence.js";

const STAGES = new Set(["mimic", "annotate", "replay", "visualize"]);
const PRIVILEGED = /(?:^|[\s;&|(`"'])\\?(?:[^\s;&|()"']*\/)?(?:sudo|doas|pkexec|su)(?=[\s;&|)"']|$)/;

// NVBug 7184853: visual-check evidence is written only by scripts/live_scene_edit.py (the record beside each capture,
// its ledger, the verify-bake report, the bridge's state). The agent may read it, never create or change it. Like the
// rest of this guard this covers ordinary commands, not arbitrary code; the helper checks the evidence itself too.
const CHECK_EVIDENCE = /\.vlcheck\.json\b|\bverify_bake\.json\b|\bvlcheck-ledger\.jsonl\b|\.run\/local-agent-bridge(?:\/|\b|$)/;
const READERS = new Set(["cat", "head", "tail", "less", "more", "grep", "rg", "jq", "ls", "stat", "wc", "file",
  "sha256sum", "md5sum", "diff", "nl", "test", "["]);
// Options of live_scene_edit.py that come before its operation and take a value.
const HELPER_OPTIONS = new Set(["--timeout", "--steps"]);
const FIND_WRITE_ACTIONS = /^-(?:delete|exec|execdir|ok|okdir|fprint|fprint0|fprintf|fls)$/;
// less writes its input to a log file with -o/-O (also attached, -ofile, or in a group, -SO file) or --log-file / --LOG-FILE.
const LESS_LOG_OPTIONS = /^(?:-[^-]*[oO]|--(?:log-file|LOG-FILE)\b)/;

// NVBugs 7083316 and 7184853: saving, stopping and source work need the user's own instruction. user_request.py reads it
// from this turn's message for this guard and for bridge.sh alike. A reader that fails allows nothing.
const NOTHING_ASKED = { bake: "", stop: "", source: false, stay: false, words: false };
let lastRead = {};
export function userRequest(userText, words) {
  const text = String(userText ?? "");
  if (!text.trim()) return NOTHING_ASKED;
  const key = JSON.stringify([text, words]);
  if (lastRead.key === key) return lastRead.answer;
  const result = spawnSync("python3", ["-I", fileURLToPath(new URL("../user_request.py", import.meta.url)),
    ...(words === undefined ? [] : [`--words=${words}`])], { input: text, encoding: "utf8", timeout: 10_000 });
  try {
    if (result.status !== 0) return NOTHING_ASKED;
    lastRead = { key, answer: { ...NOTHING_ASKED, ...JSON.parse(result.stdout) } };
    return lastRead.answer;
  } catch { return NOTHING_ASKED; }
}

// The user's own sentence that asks for a bake, as bridge.sh bake takes it, or "". A refusal names it: in WF-AI-023 at
// 8777325e the user had asked, the agent quoted the request without its first words four times and gave up.
export const bakeWords = (userText) => userRequest(userText).bake;

// The user's message of this turn, for bridge.sh bake to check the words of a bake it records however it was called
// (also from inside a script). The agent cannot write .run/local-agent-bridge (CHECK_EVIDENCE above).
// Its id tells bridge.sh whether a later bake is a new request or the same message again.
const messageKey = (text, id) => createHash("sha256").update(`${id}\n${text}`).digest("hex").slice(0, 24);
export function recordUserMessage(root, text, id = "") {
  try {
    const directory = resolve(root, ".run/local-agent-bridge");
    mkdirSync(directory, { recursive: true });
    writeFileSync(resolve(directory, "user-message.txt"), `${text}\n`, { mode: 0o600 });
    writeFileSync(resolve(directory, "user-message.id"), `${id}\n`, { mode: 0o600 });
    // Also under a name of its own, which shell.env hands to the command: another conversation cannot replace that one
    // between this command's check and its stop.
    const own = resolve(directory, "messages");
    mkdirSync(own, { recursive: true });
    for (const name of readdirSync(own)) {
      const path = resolve(own, name);
      if (Date.now() - statSync(path).mtimeMs > 86_400_000) unlinkSync(path);  // written again before each command
    }
    writeFileSync(resolve(own, `${messageKey(text, id)}.txt`), `${text}\n`, { mode: 0o600 });
    writeFileSync(resolve(own, `${messageKey(text, id)}.id`), `${id}\n`, { mode: 0o600 });
  } catch { /* bridge.sh then refuses a Local Agent bake: no recorded message */ }
}

export function bakeRequests(command) {
  return shellCommands(command)
    .filter((words) => /(?:^|\/)local-agent\/bridge\.sh$/.test(words[0] ?? "") && words[1] === "bake")
    .map((words) => ({ scene: words[2] ?? "", words: words[3] ?? "" }));
}

// The scenes whose bake bridge.sh accepted, from what it printed: a refused or failed call authorizes nothing.
function authorizedBakes(command, output) {
  const accepted = new Set([...String(output ?? "").matchAll(/^\s*bridge: bake authorized for scene=([A-Za-z0-9_.-]+)/gm)]
    .map((match) => match[1]));
  return bakeRequests(String(command ?? "").replace(/\\\n/g, "")).map((request) => request.scene).filter((scene) => accepted.has(scene));
}

// A bake the turn asked for but never exported ends with the turn: the next message has to ask again.
function retireBakes(root, state) {
  for (const scene of state.baked) {
    if (!/^[A-Za-z0-9_.-]+$/.test(scene)) continue;
    try { unlinkSync(resolve(root, ".run/local-agent-bridge", `${scene}.bake`)); } catch { /* already used or stopped */ }
  }
}

// NVBug 7083316: a scene's sources change only through the bake the user asked for. While its live session runs, a
// hand write to the scene class or its manifest is refused unless this turn recorded the user's bake for that scene;
// a scaffold (AUTHORED_ITEMS) is written only by scripts/apply_authored_snapshot.py, never by hand.
// The scene's own asset source counts too: "Add a blue cube" was written into assets/<scene>.py.
const SCENE_SOURCE = /(?<![A-Za-z0-9_.-])(?:arena\/)?i4h_arena\/(scenes\/(?:manifest\/)?|assets\/)([A-Za-z0-9_.-]+)\.(?:py|ya?ml)\b/;

// Before a live session is open the same edit request must not reach the sources either (WF-AI-053 at v0.10.0-rc4: the
// agent edited them first, then opened the scene). An edit request is live unless the user asks otherwise (SKILL.md,
// "An edit-scene request always means ..."): for a bake, or for work that lives in source (a Task, a mode, a named file).
export function asksForSourceChange(userText) {
  const { bake, source } = userRequest(userText);
  return source || bake !== "";
}

// The only skills whose own work changes scene sources without a live edit (an RL objective, a profile fix): not guarded
// here. Any other skill keeps the guard: with i4h-workflow-validate loaded, an agent baked "Add a blue cube" itself.
const SOURCE_SKILLS = new Set(["i4h-workflow-train-rl", "i4h-workflow-profile"]);

// The scenes a create_blank_environment.py command names: their sources are new in this turn.
export function createdScenes(command) {
  return shellCommands(command).flatMap((words) => {
    const at = words.findIndex((word) => /(?:^|\/)create_blank_environment\.py$/.test(word));
    return at < 0 ? [] : words.slice(at + 1).filter((word) => /^[a-z][a-z0-9_]*$/.test(word));
  });
}

function liveScene(root, scene) {
  try {
    const pid = Number(readFileSync(resolve(root, ".run/local-agent-bridge", `${scene}.pid`), "utf8").trim());
    if (!Number.isInteger(pid) || pid <= 0) return false;
    process.kill(pid, 0);
    return true;
  } catch { return false; }
}

// The scenes open live now. One whose start was cut short is not: another start continues it, as bridge.sh says.
export function openScenes(root) {
  try {
    return readdirSync(resolve(root, ".run/local-agent-bridge")).filter((name) => name.endsWith(".pid"))
      .map((name) => name.slice(0, -4)).filter((scene) => liveScene(root, scene) &&
        !existsSync(resolve(root, ".run/local-agent-bridge", `${scene}.preparing`))).sort();
  } catch { return []; }
}

function ownsManifest(root, scene) {
  return ["yaml", "yml"].some((type) => existsSync(resolve(root, "arena/i4h_arena/scenes/manifest", `${scene}.${type}`)));
}

function scaffold(root, scene) {
  try { return /^AUTHORED_ITEMS\b/m.test(readFileSync(resolve(root, "arena/i4h_arena/scenes", `${scene}.py`), "utf8")); }
  catch { return false; }
}

// The exported snapshot of a bake the user asked for that is not applied to the scene's sources yet.
function waitingBake(root, scene) {
  try { return JSON.parse(readFileSync(resolve(root, ".run/local-agent-bridge", `${scene}.apply`), "utf8")).snapshot ?? ""; }
  catch { return ""; }
}

// Whether an edit-tool or write call leaves a scaffold's AUTHORED_ITEMS as they are, such as one that wires the Task the
// user asked for. Judged on the result: an agent replaced the head of the file, items included and unchanged, was refused
// three times, and could not finish the Task (NVBug 7184853, WF-AI-004 at 33df4e24).
function keepsAuthoredItems(root, path, args) {
  let source;
  try { source = readFileSync(resolve(root, path), "utf8"); } catch { return false; }
  const edits = args?.edits ?? (args?.oldString === undefined ? [] : [args]);
  let after = source;
  if (!edits.length) after = typeof args?.content === "string" ? args.content : null;
  for (const { oldString, newString, replaceAll } of edits) {
    const old = String(oldString ?? "");
    if (!old || !after.includes(old)) return false;
    after = replaceAll ? after.split(old).join(String(newString ?? "")) : after.replace(old, () => String(newString ?? ""));
  }
  if (after === null) return false;
  const kept = spawnSync("python3", ["-I", fileURLToPath(new URL("./keeps_authored_items.py", import.meta.url))],
    { input: JSON.stringify({ before: source, after }), encoding: "utf8", timeout: 10_000 });
  return kept.status === 0;
}

export function sceneSourceRefusal(paths, root, turn, args = {}) {
  for (const path of paths) {
    const [, folder, scene] = String(path).match(SCENE_SOURCE) ?? [];
    if (!scene) continue;
    // bridge.sh named the next command, and the agent rewrote the class by hand instead: every object was lost, and the
    // turn ended in Python errors (NVBug 7184853, WF-AI-078 at dc6862d8).
    const snapshot = folder !== "assets/" && scaffold(root, scene) ? waitingBake(root, scene) : "";
    if (snapshot && !(folder === "scenes/" && turn.sourceWork && keepsAuthoredItems(root, path, args)))
      return `i4h scene guard: the user's bake of ${scene} is exported and not applied yet, so this write did not run: ` +
        "written by hand, objects, joints and cameras get lost. Run: arena/.venv/bin/python " +
        `scripts/apply_authored_snapshot.py ${scene} ${snapshot} -- it writes the scene class and its manifest. Then ` +
        `./local-agent/bridge.sh start ${scene} and verify-bake. If the helper refuses, do what its message says or report it.`;
    if (!liveScene(root, scene)) {
      // Shared modules (assets/authored_scene.py, scenes/base.py) are no scene's own source.
      if (!turn.editRequest || turn.baked.has(scene) || turn.created.has(scene) || !ownsManifest(root, scene)) continue;
      return `i4h scene guard: the user has not asked to change ${scene}'s sources in this message, so this write did not ` +
        `run. An edit request is live: open the scene with ./local-agent/bridge.sh start ${scene} and use ` +
        "scripts/live_scene_edit.py, then report the live result. If the change cannot be made live, say so and ask the " +
        "user whether to change the source. (Work on a reward or a profile: load its skill for this request first.)";
    }
    if (folder !== "assets/" && scaffold(root, scene)) {
      if (folder === "scenes/" && turn.sourceWork && keepsAuthoredItems(root, path, args)) continue;
      return `i4h scene guard: ${scene} is a scaffold open live; its AUTHORED_ITEMS and manifest are ` +
        "written only by scripts/apply_authored_snapshot.py after the user's bake (bridge.sh bake, export-scene, " +
        "authoring_info.py snapshot). Never write them by hand; if the helper refuses, do what its message says or report it. " +
        "To wire a Task the user asked for, edit the scene class and leave AUTHORED_ITEMS exactly as it is: this works while " +
        "the scene is open. The class may read the items; to change something taken from them, change a copy.deepcopy of it.";
    }
    if (!turn.baked.has(scene) && !turn.sourceWork) return `i4h scene guard: ${scene} is open live and the user has not asked to bake, save ` +
      "or persist in this message; its sources stay unchanged. Report the live result and wait.";
  }
  return "";
}

// The live scene is one shared session. A sub-agent asked for a four-sentence summary reopened it, moved the robot, tried to
// bake and left it open; the next request could then neither stop it nor finish (NVBug 7184853, WF-AI-004 at 33df4e24).
const LIVE_READING = new Set(["inspect", "joint-state", "capture-camera", "capture-viewport"]);
export function subagentLiveChange(command) {
  return shellCommands(command).some((words) => {
    if (words.some((word) => /^(?:-h|--help)$/.test(word))) return false;
    if (stopAt(words) >= 0) return true;
    if (isRollout(words) >= 0) return !words.includes("--dry-run") && (words.some((word) => /^--live(?:=|$)/.test(word)) || modeOf(words) === "live");
    const at = helperAt(words);
    if (at < 0) return false;
    const { tool, op } = helperEntry(words, at);
    if (tool === "bridge.sh") return ["start", "stop", "bake"].includes(op);
    return tool === "apply_authored_snapshot.py" || (tool === "live_scene_edit.py" && op !== "" && !LIVE_READING.has(op));
  });
}

// The destinations of a command's output redirections, attached (cat a>b, 2>/dev/null) or separate (> b).
function redirectTargets(words) {
  const targets = [];
  for (let index = 0; index < words.length; index++) {
    const match = words[index].match(/(?:^|[^\\])(?:\d*|&)(>\||>>|>)(.*)$/);
    if (!match || words[index].startsWith("heredoc data:")) continue;
    const target = match[2] || words[index + 1] || "";
    if (!/^&\d*-?$/.test(target)) targets.push(target);
  }
  return targets;
}

export function checkEvidenceWrite(command) {
  return writesTo(command, CHECK_EVIDENCE);
}

// Whether an ordinary shell command creates or changes a path the pattern names: a redirection, a writing program, or
// a write in a heredoc. Readers, find without write actions and the scene-edit helper are not writes.
export function writesTo(command, pattern) {
  for (const words of shellCommands(command)) {
    if (redirectTargets(words).some((target) => pattern.test(target))) return true;
    if (!words.some((word) => pattern.test(word))) continue;
    let index = 0;
    while (/^[A-Za-z_]\w*=/.test(words[index] ?? "")) index++;
    const program = basename(words[index] ?? "");
    if (/^python[\d.]*$/.test(program) && /(?:^|\/)scripts\/live_scene_edit\.py$/.test(words[index + 1] ?? "")) continue;
    if (READERS.has(program) && !(program === "less" && words.some((word) => LESS_LOG_OPTIONS.test(word)))) continue;
    if (program === "find" && !words.some((word) => FIND_WRITE_ACTIONS.test(word))) continue;
    return true;
  }
  return false;
}

// The command's segments with their relative source paths resolved: after "cd arena/i4h_arena/scenes" a bare g1_cart.py
// is the scene class.
function located(command, cwd) {
  if (!cwd) return shellCommands(command);
  let at = cwd;
  return shellCommands(command).map((words) => {
    const here = at;
    const plain = words.filter((word) => !/^(?:builtin|command|-[LPe@-]*)$/.test(word));  // "cd -- scenes", "cd -P scenes"
    if (["cd", "pushd"].includes(plain[0]) && plain[1]) at = resolve(at, plain[1]);
    return words.map((word) => {
      const [, redirect, path] = word.match(/^((?:\d*|&)>{1,2}\|?)?([A-Za-z0-9_./-]+\.(?:py|ya?ml))$/) ?? [];
      return path ? `${redirect ?? ""}${resolve(here, path)}` : word;
    });
  });
}

// A command segment that only reads or checks its files: git's readers, sed without -i, linters without a fix, tests.
function onlyChecks(words) {
  let rest = words.slice(words.findIndex((word) => !/^[A-Za-z_]\w*=/.test(word)));
  while (/^(?:uv|uvx|nice|env)$/.test(basename(rest[0] ?? ""))) {
    const runner = basename(rest[0]);
    rest = rest.slice(runner === "uv" && rest[1] === "run" ? 2 : 1);
    while (/^-/.test(rest[0] ?? "")) rest = rest.slice(1);
  }
  // "uvx ruff==0.5.2 check" pins the tool's version
  let program = basename(rest[0] ?? "").replace(/(?:==|@).*$/, "");
  if (/^python[\d.]*$/.test(program) && rest[1] === "-m") { rest = rest.slice(2); program = rest[0] ?? ""; }
  if (isInspection([program, ...rest.slice(1)]) || READERS.has(program)) return true;
  if (program === "sed") return !rest.some((word) => /^-[A-Za-z]*i|^--in-place/.test(word)) && !rest.some((word) => /(?:^|[;\d$/])w\s/.test(word));
  if (program === "ruff") return rest[1] === "check" ? !rest.some((word) => /^--(?:unsafe-)?fix/.test(word)) :
    rest[1] === "format" && rest.some((word) => /^--(?:check|diff)$/.test(word));
  if (program === "cp") return !SCENE_SOURCE.test(rest.at(-1) ?? "");
  return ["pytest", "py_compile"].includes(program);
}

// Whether a command changes a scene source the pattern names while its session is open.
function changesSource(command, pattern, cwd) {
  return located(command, cwd).some((words) => redirectTargets(words).some((target) => pattern.test(target)) ||
    (words.some((word) => pattern.test(word)) && !onlyChecks(words)));
}

// Whether a command writes this path itself: a redirection, an in-place editor, a copy over it, or inline Python.
function plainWrite(command, path, cwd) {
  return plainWrites(command, new RegExp(path.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")), cwd);
}

export function plainWrites(command, pattern, cwd) {
  return located(command, cwd).some((words) => {
    if (redirectTargets(words).some((target) => pattern.test(target))) return true;
    if (!words.some((word) => pattern.test(word))) return false;
    const program = basename(words.find((word) => !/^[A-Za-z_]\w*=/.test(word)) ?? "");
    if (["sed", "perl"].includes(program)) return words.some((word) => /^-[A-Za-z]*i|^--in-place/.test(word));
    if (/^python[\d.]*$/.test(program)) return words.some((word) => pattern.test(word) && /\bopen\(|write_text|write_bytes|\breplace\(/.test(word));
    if (["cp", "mv", "install"].includes(program)) return pattern.test(words.at(-1));
    return ["tee", "truncate", "patch", "ed"].includes(program);
  });
}

function withGrants(command, skips) {
  return `__i4h_execute_with_grants() {\nunset -f __i4h_execute_with_grants\n` +
    `local -x I4H_E2E_AUTHORIZED_SKIPS='${[...skips].join(" ")}'\n${command}\n}\n__i4h_execute_with_grants`;
}

export function toolPaths(args) {
  const paths = [args.filePath, args.path, args.file_path];
  for (const edit of args.edits ?? []) paths.push(edit.filePath, edit.path, edit.file_path);
  for (const match of String(args.patchText ?? args.patch ?? "").matchAll(/^\*\*\* (?:Update File|Add File|Delete File|Move to): (.+)$/gm)) paths.push(match[1]);
  return paths.filter((path) => typeof path === "string");
}

// WF-AI-004 at b5ea6986: the agent took the folder above the checkout for the checkout. OpenCode denied every command there,
// even echo, with a list of its rules, so the agent gave up. Say which path is wrong and which one is meant.
// The folders the user allows are in the config the launcher writes (I4H_AGENT_ALLOWED_DIRS) and names in OPENCODE_CONFIG.
export function outsideCheckout(args, root, config = process.env.OPENCODE_CONFIG || resolve(root, "local-agent/opencode.json")) {
  let rules = {};
  try { rules = JSON.parse(readFileSync(config, "utf8")).permission?.external_directory ?? {}; } catch { /* no config: nothing else is allowed */ }
  const allowed = Object.entries(rules).filter(([pattern, rule]) => rule === "allow" && pattern.endsWith("/**")).map(([pattern]) => pattern.slice(0, -3));
  const under = (path, folder) => path === folder || path.startsWith(`${folder}/`);
  const open = (path) => under(path, root) || allowed.some((folder) => under(path, folder));
  const parent = dirname(root);
  const meant = (path) => {  // <folder above>/tasks/x for <checkout>/tasks/x
    const rest = path.startsWith(`${parent}/`) ? path.slice(parent.length + 1) : "";
    const top = rest.split("/")[0];
    return top && !existsSync(resolve(parent, top)) && existsSync(resolve(root, top)) ? resolve(root, rest) : "";
  };
  const paths = [...toolPaths(args), ...(String(args.command ?? "").match(/\/[^\s"'`;|&<>()$*?]+/g) ?? [])].map(String).filter((path) => path.startsWith("/") && !open(path));
  const wrong = paths.find(meant);
  const folder = args.workdir ? resolve(root, args.workdir) : root;
  const above = !open(folder) && under(root, folder);
  if (!wrong && !above) return "";
  return `i4h execution guard: this call did not run, because ${wrong ?? folder} is outside the checkout, which is ${root}. ` +
    (wrong ? `Use ${meant(wrong)}. ` : "") + "Leave workdir out: every command starts in the checkout.";
}
function grant(text, state) {
  // Exact user directives avoid guessing intent from keywords, negatives,
  // pasted examples or the task mixture. Tool/model quotes cannot grant rights.
  let fence = "";
  for (const line of text.trim().split("\n")) {
    const marker = line.match(/^\s*(`{3,}|~{3,})/);
    if (marker) {
      if (!fence) fence = marker[1];
      else if (marker[1][0] === fence[0] && marker[1].length >= fence.length) fence = "";
      continue;
    }
    const match = !fence && line.match(/^I4H authorization: (\{[^\n]+\})$/);
    if (!match) continue;
    try {
      const value = JSON.parse(match[1]);
      if (typeof value.privileged_command === "string") state.privileged.add(value.privileged_command);
      if (Array.isArray(value.skip_stages)) {
        state.skips = new Set(value.skip_stages.filter((stage) => STAGES.has(stage)));
      }
    } catch { /* malformed grants grant nothing */ }
  }
}

// NVBug 7074730: the scene-edit completion gate (skills/i4h-workflow-scene-edit/SKILL.md, "Completion gate") is
// reported from what the helpers printed in this turn, never from model prose: each turn that ran a scene-edit
// helper ends its reply with this record, as pipeline turns end with their recorded result.
const SCENE_TOOL = /(?:^|\/)(?:live_scene_edit\.py|bridge\.sh|authoring_info\.py|apply_authored_snapshot\.py)$/;
const TESTS = /(?:^|\/)(?:pytest|ruff|py\.test|run_tests\.py)(?:(?:==|@)\S+)?$/;
const NO_TEST_RUN = /^(?:--collect-?only|--co|--fixtures|--markers|--list|--version|-h|--help)$/;
// A workflow rollout through the root run.sh (SKILL.md "Validate": ./run.sh <workflow> --rule-based --episodes 1);
// local-agent/run.sh is the agent launcher, and list / show only print.
const ROLLOUT = /(?:^|\/)run\.sh$/;
const isRollout = (words) => {
  const program = programAt(words);  // run.sh hands over to scripts/run_workflow.py, which can be run directly
  const at = basename(words[program] ?? "") === "run_workflow.py" ? program : isInspection(words) ? -1 :
    words.findIndex((word) => ROLLOUT.test(word) && !/(?:^|\/)local-agent\/run\.sh$/.test(word));
  return at >= 0 && !["list", "show", "help", undefined].includes(words[at + 1]) ? at : -1;
};

// Where a segment stops this checkout's runs: ./stop.sh, ./run.sh stop, or run_workflow.py stop. It is no rollout, and for a
// live session it prints bridge.sh's own lines.
function stopAt(words) {
  const at = programAt(words), name = basename(words[at] ?? "");
  return name === "stop.sh" || (["run.sh", "run_workflow.py"].includes(name) && !/(?:^|\/)local-agent\/run\.sh$/.test(words[at]) &&
    words[at + 1] === "stop") ? at : -1;
}
// A run that scores episodes; --live, --idle and --teleop open a scene, a run without a mode opens the idle one unless
// its output counts episodes, and --dry-run only prints.
const isEpisodeRun = (words, output = "") => stopAt(words) < 0 && isRollout(words) >= 0 && !words.includes("--dry-run") &&
  (finite(words) || (!openEnded(words) && words.some((word) => /^--episodes(?:=|$)/.test(word)) && /\d+\/\d+ episodes succeeded/.test(output)));

// WF-AI-004 on DGX Station: the agent passed timeout 120000 with a rollout and with the light suite (409 s there), so
// OpenCode stopped both and the turn ended without a result. A shorter limit on a run that ends by itself is raised to
// run.sh's default; one on a mode that runs until it is stopped (idle, live, teleop) stays. A teleop recording with
// --episodes ends by itself after that many saved demos (WF-AI-005: the agent's 300 s cut it with the task done).
// Without a mode, run.sh opens the idle scene, which never ends.
function modeOf(words) {
  const at = words.findIndex((word) => /^--mode(?:=|$)/.test(word));
  return at < 0 ? "" : words[at].split("=")[1] ?? words[at + 1] ?? "";
}
const openEnded = (words) => words.some((word) => /^--(?:idle|live|teleop)(?:=|$)/.test(word)) || /^(?:idle|live|teleop)/.test(modeOf(words));
function finite(words) {
  if (openEnded(words)) return false;
  return modeOf(words) ? true : words.some((word) => /^--(?:rule-based|policy|replay)(?:=|$)/.test(word));
}
const recordsTeleop = (words) => words.some((word) => /^--teleop(?:=|$)/.test(word)) &&
  words.some((word) => /^--record(?:=|$)/.test(word)) && words.some((word) => /^--episodes(?:=|$)/.test(word));
// The scenes a command opens with bridge.sh start.
export const startedScenes = (command) => shellCommands(String(command ?? "").replace(/\\\n/g, ""))
  .filter((words) => startsBridge(words) && !words.some((word) => /^(?:-h|--help)$/.test(word)))
  .map((words) => words[helperAt(words) + 2] ?? "");
// bridge.sh start ends with READY or FAILED; cut short, it left the scene unprepared (WF-AI-023 on DGX Spark).
const startsBridge = (words) => runsBridge(words, "start");
const runsBridge = (words, op) => {
  const at = helperAt(words);
  return at >= 0 && basename(words[at]) === "bridge.sh" && words[at + 1] === op;
};
// A capture waits for Kit's picture and for the vision model, verify-bake does so for each camera.
const takesPictures = (words) => {
  const at = helperAt(words);
  return at >= 0 && ["capture-camera", "capture-viewport", "verify-bake"].includes(helperEntry(words, at).op);
};
function endsByItself(command) {
  const commands = shellCommands(command);
  if (commands.some((words) => (isRollout(words) >= 0 && stopAt(words) < 0 && !finite(words) && !recordsTeleop(words)) || words[0] === "watch" ||
    (words[0] === "tail" && words.some((word) => /^(?:-\w*[fF]|--follow)/.test(word))))) return false;
  // A stop takes up to 45 s: cut at 10 s, its request was never recorded (WF-AI-078 at f2dace5e).
  return commands.some((words) => isRollout(words) >= 0 || startsBridge(words) || runsBridge(words, "stop") || stopAt(words) >= 0 || takesPictures(words) || (testAt(words) >= 0 && /run_tests\.py$/.test(words[testAt(words)])));
}

// Where a segment runs a test tool: the program itself, or what uv, uvx or Python runs. "which pytest" runs none.
function testAt(words) {
  const at = words.findIndex((word) => TESTS.test(word));
  if (at < 0 || words.some((word) => NO_TEST_RUN.test(word))) return -1;
  const before = words.slice(0, at).filter((word) => !/^(?:[A-Za-z_]\w*=.*|env|time|nice)$/.test(word));
  if (/(?:^|\/)uvx$/.test(before[0] ?? "") || (/(?:^|\/)uv$/.test(before[0] ?? "") && before[1] === "run")) return at;
  if (before[0] === "timeout") before.splice(0, 2);
  return before.every((word, n) => n ? /^-[A-Za-z]+$/.test(word) : /(?:^|\/)python[\d.]*$/.test(word)) ? at : -1;
}

// Where a segment runs a helper: the program itself or Python's script. "cat scripts/live_scene_edit.py" runs none.
const WRAPPER_VALUES = {
  uv: /^(?:-p|-C|--(?:project|directory|python|with|with-editable|with-requirements|extra|group|only-group|package|env-file|index|cache-dir|config-file))$/,
  env: /^(?:-[uC]|--(?:unset|chdir))$/, nice: /^(?:-n|--adjustment)$/, exec: /^-a$/, bash: /^[-+][oO]$/,
};
function programAt(words) {
  let at = words.findIndex((word) => !/^[A-Za-z_]\w*=/.test(word));
  for (let wrapper = ""; ; at++) {
    const word = words[at] ?? "", name = basename(word);
    if (/^(?:uv|nice|env|bash|sh|time|command|exec|nohup|python[\d.]*)$/.test(name)) wrapper = name;
    else if (WRAPPER_VALUES[wrapper]?.test(word)) at++;  // the option's value is no program
    else if (!(wrapper === "uv" && word === "run") && !/^(?:-[\w-]*(?:=.*)?|[A-Za-z_]\w*=.*)$/.test(word)) break;
  }
  if (basename(words[at] ?? "") === "timeout") {
    at++;
    while (/^-/.test(words[at] ?? "")) at += /^-[ks]$/.test(words[at]) ? 2 : 1;
    return programAt(words.slice(at + 1)) < 0 ? -1 : at + 1 + programAt(words.slice(at + 1));
  }
  return at;
}
function helperAt(words) {
  const at = programAt(words);
  return at >= 0 && SCENE_TOOL.test(words[at] ?? "") ? at : -1;
}

function helperEntry(words, at) {
  const tool = basename(words[at]);
  let op = at + 1;
  while (HELPER_OPTIONS.has(words[op]) || /^--(?:timeout|steps|compact)(?:=|$)/.test(words[op] ?? "")) op += HELPER_OPTIONS.has(words[op]) ? 2 : 1;
  const named = ["--prim-path", "--workflow"].map((option) => words.indexOf(option)).find((index) => index >= 0);
  const option = words.find((word) => /^--(?:prim-path|workflow)=/.test(word));
  // a bare operand names the prim; an option or a shell redirect (2>&1) does not
  const operand = /^[^->&|;][^>&|;]*$/.test(words[op + 1] ?? "") ? words[op + 1] : "";
  return { tool, op: words[op] ?? "", prim: named !== undefined ? words[named + 1] ?? "" : option ? option.replace(/^[^=]*=/, "") : operand,
    // the bake's words as the shell passed them (a trailing 2>&1 is not the user's)
    ...(tool === "bridge.sh" && words[op] === "bake" ? { words: words[op + 2] ?? "" } : {}) };
}

// Whether nothing but a "cd" or an export runs before the bake in this call.
const bakesFirst = (command) => /(?:^|\/)bridge\.sh bake$/.test(shellCommands(command)
  .find((words) => !/^(?:cd|export|set)$/.test(words[0] ?? ""))?.filter((word) => !/^(?:bash|[A-Za-z_]\w*=.*)$/.test(word))
  .slice(0, 2).join(" ") ?? "");

// What a shell call ran, one entry per helper, test run or rollout in it. Several share the call's output and exit status.
function sceneEntries(command, output, exit) {
  const text = String(command ?? "").replace(/\\\n/g, "");
  const found = [];
  // A "cd" or "export" before the commands leaves their exit status alone; one after them ("...; cd ..") supplies it.
  const commands = shellCommands(text), all = commands.length;
  while (commands.length && /^(?:cd|pushd|popd|export|set|source|\.)$/.test(commands[0][0] ?? "")) commands.shift();
  for (const words of commands) {
    // a help page changes nothing, so it is not an edit the record should list
    if (words.includes("--help") || words.includes("-h") || words.at(-1) === "--version") continue;
    const at = helperAt(words);
    const short = { command: words.join(" ").replace(/ 2>&1$/, "").slice(0, 200) };
    if (at >= 0) found.push({ ...helperEntry(words, at), ...short });
    else if (testAt(words) >= 0) found.push({ tool: "tests", op: "", prim: "", ...short });
    else if (isInspection(words)) continue;
    else if (stopAt(words) >= 0) found.push({ tool: "stop.sh", op: "stop", prim: "", ...short });
    else if (isEpisodeRun(words, String(output ?? ""))) found.push({ tool: "rollout", op: words[isRollout(words) + 1] ?? "", prim: "", ...short });
  }
  const bare = text.trim().replace(/(["'])(?:\\.|(?!\1)[^\\])*\1/g, "");
  const piped = /(?<!\|)\|(?!\|)/.test(bare);
  const nested = /(?:^|[\s;&|])(?:\S*\/)?(?:ba|da|z)?sh\s+(?:-\w+\s+)*-\w*c\b|\beval\s/.test(bare);  // the quoted commands are not in `bare`
  const setup = all > commands.length;  // a "source ..." that fails ends "source ... && pytest" too
  // Only in an "a && b" chain does the call's exit status 0 say that every command ran and passed.
  const chained = !/\|\||[;\n]|(?<![&>|])&(?![&>])/.test(bare);
  const background = /(?<![&>|])&(?![&>])/.test(bare);  // its exit status says only that it was started
  const suites = found.filter((entry) => entry.tool === "tests" && !/\bruff\b/.test(entry.command)).length;
  const lines = String(output ?? "").split("\n").map((line) => line.trim());
  // Shared output lines are listed once: the first entry holds them, the others point to them.
  return found.map((entry, index) => ({ ...entry, piped, chained, background, nested, setup, suites, exit: exit ?? null, shared: commands.length > 1, seen: lines, lines: index ? [] : lines }));
}

export const RECORD_HEADER = "Scene-edit record (from this turn's helper output):";

const quote = (text) => `"${String(text).slice(0, 300)}"`;

// NVBug 7074730: whether the turn changed sources is read from the files, not from the commands the plugin saw: in a
// WF-AI-004 run the agent changed the scene class with the edit tool and the record still said "sources unchanged".
const SOURCE_DIRS = ["arena/i4h_arena/scenes", "arena/i4h_arena/assets", "arena/i4h_arena/envcfg", "arena/i4h_arena/policies",
  "arena/i4h_arena/embodiments", "arena/i4h_arena/devices", "arena/i4h_arena/environments.py", "tasks", "workflows"];

const MOST_LISTED = 20;

export function sourceDigests(root) {
  const digests = new Map();
  const read = (path) => {
    try { digests.set(path, createHash("sha256").update(readFileSync(resolve(root, path))).digest("hex")); }
    catch { digests.set(path, "unreadable"); }
  };
  const walk = (directory) => {
    if (/\.py$/.test(directory)) { if (existsSync(resolve(root, directory))) read(directory); return; }
    let entries;
    try { entries = readdirSync(resolve(root, directory), { withFileTypes: true }); } catch { return; }
    for (const entry of entries) {
      // tasks/<model>/.venv is an installed environment: in WF-AI-023 the test suite made one, and the 260,000
      // characters of its file names in the record overran the model's context
      if (entry.name.startsWith(".") || ["node_modules", "site-packages"].includes(entry.name)) continue;
      const path = `${directory}/${entry.name}`;
      if (entry.isDirectory()) walk(path);
      else if (entry.isFile() && /\.(?:py|ya?ml)$/.test(entry.name)) read(path);
    }
  };
  for (const directory of SOURCE_DIRS) walk(directory);
  return digests;
}

// The sources that differ since the turn began; null when its start was not seen (OpenCode restarted within the turn).
function changedSources(before, root) {
  if (!before) return null;
  const now = sourceDigests(root);
  return [...new Set([...before.keys(), ...now.keys()])].filter((path) => before.get(path) !== now.get(path)).sort();
}

// A command's own exit status and test counts. The shell returns the last command of a pipeline: in WF-AI-004 the record
// said "run_tests.py --suite light (exit 0)" for a run with 2 failed tests, because its output went through tail.
function outcome(entry) {
  // Test counts in the output of several commands belong to the one test suite among them, never to a rollout.
  // Each tool's own words: a missing pytest file was once "passed" on ruff's "All checks passed!" from the same call.
  const ruff = /\bruff\b/.test(entry.command);
  const own = !entry.shared || (entry.tool === "tests" && entry.suites === 1 && !ruff);
  const words = ruff ? /^(?:All checks passed!|Found \d+ errors?|\d+ files? (?:already formatted|would be reformatted|reformatted))/ :
    /^(?:=+ )?(?:\d+ (?:failed|passed|error)|failed: |all selected test suites passed)/;
  const result = !own ? [] : entry.seen.filter((line) => words.test(line))
    .slice(-2).map((line) => line.replace(/^=+ | =+$/g, ""));
  const exit = entry.background ? "started in the background, its exit status is not known" : entry.nested ? "exit status not known, run in a nested shell" : entry.piped ? "exit status not known, the output was piped" : entry.shared && !(entry.chained && entry.exit === 0) ?
    `one of several commands in a call that ended with exit ${entry.exit ?? "not recorded"}; it may have failed or not run` :
    `exit ${entry.exit ?? "not recorded"}`;
  const cut = entry.seen.some((line) => /^shell tool terminated command after exceeding timeout/.test(line));
  return `(${[...(entry.tool === "tests" ? [verdict(entry, result, cut)] : []), ...(cut ? ["the call was stopped at its time limit"] : []), exit, ...result].join("; ")})`;
}

// Whether a test run passed. Only the tool's own result line shows a pass: an exit status can be another command's
// ("pytest ... || true"), or that of a run that tested nothing.
function verdict(entry, result, cut) {
  const suites = /\brun_tests\.py\b/.test(entry.command);  // its suites print their own counts before its last line
  const fixed = (line) => /^Found \d+ errors? \(\d+ fixed, 0 remaining\)/.test(line);  // ruff check --fix: nothing is left
  if (result.some((line) => !fixed(line) && /\b(?:[1-9]\d* )?(?:failed|errors?)\b/.test(line))) return "FAILED";
  const own = !entry.background && !entry.nested && !entry.piped && !cut && entry.exit !== null && !entry.shared;
  if (own && entry.exit !== 0) return entry.setup && !result.length ? "result not known" : "FAILED";  // whatever its lines say
  if (result.some((line) => suites ? /^all selected test suites passed/.test(line) : fixed(line) || /\bpassed\b/.test(line))) return "passed";
  return cut ? "no result" : "result not known";
}

// `early`: the sources that had changed when the bake command started; `late`: those that changed after the last
// verify-bake; each null when that was not seen.
// Which joints set-joints moved in this turn, from the first pose to the last one of each robot. A pose that does not go on
// from the last one is another robot at the same path (each scene has its own Robot) or a reset one: listed apart. The reply listed the new
// values and not what had changed (WF-AI-078 at a153c113).
function movedJoints(log) {
  const robots = [];
  const same = (a, b) => Object.keys(a).length === Object.keys(b).length && Object.keys(a).every((name) => Math.abs(a[name] - b[name]) <= 1e-3);
  for (const entry of log.filter((item) => item.op === "set-joints")) {
    // Several set-joints in one call share their output, so whose lines are whose is not known.
    if (log.some((other) => other !== entry && other.op === "set-joints" && other.seen === entry.seen)) continue;
    const at = entry.seen.findIndex((line) => /^joint_positions_before \{/.test(line));
    try {
      const before = JSON.parse(entry.seen[at].replace("joint_positions_before ", ""));
      const after = JSON.parse(entry.seen[at + 1].replace(/^joint_positions /, ""));
      const last = robots.findLast((robot) => robot.prim === entry.prim);
      if (last && same(last.after, before)) last.after = after;
      else robots.push({ prim: entry.prim, before, after });
    } catch { continue; }  // refused, or cut off: nothing measured
  }
  const short = (value) => String(Number(value.toFixed(4)) + 0);
  return robots.map(({ prim, before, after }) => {
    const names = Object.keys(after).filter((name) => Math.abs(after[name] - before[name]) > 1e-3);
    return `changed by set-joints at ${prim} (before -> after): ` +
      (names.map((name) => `${name} ${short(before[name])} -> ${short(after[name])}`).join(", ") || "none");
  });
}

export function sceneRecord(log, skills = [], changed = null, asked = "", early = null, late = null, rolloutAsked = false, direction = { lines: [], away: "" }) {
  // A turn that only changed sources (a Task, a run mode) ends with the record too.
  if (!log.some((entry) => !["tests", "rollout"].includes(entry.tool)) && !changed?.length) return "";
  const find = (pattern) => log.flatMap((entry) => entry.lines.filter((line) => pattern.test(line)));
  const edits = log.filter((entry) => entry.tool === "live_scene_edit.py" && entry.op &&
    !["capture-camera", "capture-viewport", "export-scene", "verify-bake", "inspect", "joint-state"].includes(entry.op));
  // An edit is applied when the helper printed so for that prim. An exit status alone does not show it: a pipe hides it.
  // Commands of one call share its output: each completion counts for one edit of that prim. With fewer completions than
  // edits, an "a && b" chain ran the first ones; after "||" or ";" it is not known which one it was.
  const complete = new Set(), unclear = new Set();
  for (const entry of edits) {
    if (complete.has(entry) || unclear.has(entry)) continue;
    const same = edits.filter((other) => other.seen === entry.seen && other.prim === entry.prim &&
      ["remove", "set-view", "activate-camera"].every((op) => (other.op === op) === (entry.op === op)));
    const field = { remove: "removed=", "set-view": "view=", "activate-camera": "active_camera=" }[entry.op] ?? "prim=";
    const count = entry.seen.filter((line) => /^live_edit_complete\b/.test(line) && (!entry.shared || (line.includes(` ${field}`) &&
      (entry.op === "set-view" || (entry.prim && line.split(/[\s=]/).includes(entry.prim)))))).length;
    if (count >= same.length || entry.chained) same.slice(0, count).forEach((other) => complete.add(other));
    else if (count) same.forEach((other) => unclear.add(other));
  }
  const completed = (entry) => complete.has(entry);
  // a client timeout does not cancel the edit in Kit: its outcome is unknown, not "not applied"
  const timedOut = (entry) => entry.seen.some((line) => /outcome is unknown/.test(line));
  const failure = (entry) => !unclear.has(entry) && !entry.piped && entry.exit !== null && entry.exit !== 0;
  const name = (entry) => `${entry.op} ${entry.prim}`.trim();
  const done = edits.filter((entry) => completed(entry) && !timedOut(entry)).map(name);
  const open = edits.filter((entry) => !completed(entry) || timedOut(entry));
  const failed = open.filter((entry) => failure(entry) && !timedOut(entry)).map(name);
  const unknown = open.filter(timedOut).map(name);
  const unreported = open.filter((entry) => !failure(entry) && !timedOut(entry)).map(name);
  const bakes = log.filter((entry) => entry.tool === "bridge.sh" && entry.op === "bake" &&
    entry.seen.some((line) => line.startsWith(`bridge: bake authorized for scene=${entry.prim}`)));
  const applied = find(/^apply_authored_snapshot (?:applied|would apply):/);
  const refusedApply = find(/^apply_authored_snapshot: /);
  const tests = log.filter((entry) => entry.tool === "tests");
  const ranAll = (entry) => entry.chained && entry.exit === 0 && !entry.piped && !entry.nested && !entry.background;
  const rollouts = log.filter((entry) => entry.tool === "rollout").map((entry, _, runs) => {
    // Runs of one call share its output, and a summary does not name its run: they are given once, for all of them.
    const same = runs.filter((other) => other.seen === entry.seen);
    const counts = entry.seen.filter((line) => /\d+\/\d+ episodes succeeded/.test(line));
    const result = same.length === 1 || !counts.length ? counts.at(-1) : `its own result${ranAll(entry) ? "" : ", and whether it ran,"} is not known: ` +
      (same[0] === entry ? `the call lists ${same.length} runs and printed ${counts.length} result${counts.length > 1 ? "s" : ""}: ${counts.join(" | ")}` : "see the first run of the call");
    const crash = brokenRun(entry) && same.length === 1 ? runError(entry) : null;
    const said = result ?? (crash ? `no episode finished: ${crash.error} at ${crash.at}` : "");
    return `${entry.command} ${said ? outcome(entry).replace(/\)$/, () => `; ${said})`) : outcome(entry)}`;
  });
  const visual = find(/^(?:vlcheck verdict: |visual validation (?:deferred|unverified): )/);
  // The gate asks for the live and the persisted verdicts, or why one is missing: a live-only turn was graded incomplete
  // because its record said nothing of a saved scene (NVBug 7074730, WF-AI-053).
  const persistedVisual = find(/^bake_(?:visual|checks) /);
  const verify = find(/^verify_bake (?:passed|FAILED) /);
  // A verify-bake that ended before its verdict (no reopened session, a refused capture) was run, and proved nothing.
  const cutShort = log.filter((entry) => entry.tool === "live_scene_edit.py" && entry.op === "verify-bake" &&
    !entry.seen.some((line) => /^verify_bake (?:passed|FAILED) /.test(line)))
    .map((entry) => `run without a verdict ${outcome(entry)}${entry.seen.filter((line) => /^verify-bake: /.test(line)).slice(-1).map((line) => `: ${line.slice(0, 200)}`).join("")}`);
  const lastVerify = log.filter((entry) => entry.op === "verify-bake").at(-1);
  const verifyOpen = lastVerify && !lastVerify.seen.some((line) => /^verify_bake (?:passed|FAILED) /.test(line)) ? ["the last verify-bake ended without a verdict"] : [];
  // The last measured tilt of each robot: one left lying down is a finding, whatever the reply says about it.
  const tilts = new Map(find(/^robot_tilt /).map((line) => [line.match(/prim=(\S+)/)?.[1], line]));
  // What the last finished verify-bake of each scene found: a repaired bake has no open mismatch.
  const checked = new Map(log.filter((entry) => entry.op === "verify-bake" && entry.seen.some((line) => /^verify_bake (?:passed|FAILED) /.test(line)))
    .map((entry) => [entry.prim, entry.seen.filter((line) => /^(?:bake_mismatch|verify_bake FAILED) /.test(line))]));
  const mismatches = [...[...checked.values()].flat(),
    ...verifyOpen, ...(direction.away ? [`the robot does not face what the user named: ${direction.away}`] : []), ...[...tilts.values()].filter((line) => / not upright/.test(line))];
  const nothingSaved = !bakes.length && !applied.length && !lastVerify && changed?.length === 0;
  const joints = find(/^(?:joint_positions|configured_joint_positions) \{/);
  const moved = movedJoints(log);
  // What the last finished verify-bake of each scene found about each robot's saved joints.
  const savedJoints = new Map(log.filter((entry) => entry.op === "verify-bake" && entry.seen.some((line) => /^verify_bake (?:passed|FAILED) /.test(line)))
    .map((entry) => [entry.prim, entry.seen.filter((line) => /^bake_joints /.test(line))]));
  // "NOT FINISHED" was said at a stop: a comparison that finished since answers it.
  // Commands of one call share its lines, so the place within them counts too.
  const at = (pattern) => Math.max(-1, ...log.map((entry, index) => [index, entry.seen.findLastIndex((line) => pattern.test(line))])
    .filter(([, line]) => line >= 0).map(([index, line]) => index * 1e6 + line));
  const compared = at(/^verify_bake (?:passed|FAILED) /) > at(/^bridge: NOT FINISHED/);
  const bridge = find(/^(?:bridge: (?:ready|stopped|no managed|not ready|baked session|NOT FINISHED|the bake of|\S+ was not stopped)|\[bridge\] (?:launching scene=|continuing the interrupted start of scene=|READY|FAILED))/)
    .filter((line) => !(compared && line.startsWith("bridge: NOT FINISHED")));
  const stopped = find(/^bridge: stopped scene=/);
  // The state each scene was left in: a start after a stop (the reopen) leaves a session running again.
  const sessions = new Map();
  let scene = "";
  for (const line of bridge) {
    scene = line.match(/(?:scene=|no managed session for |^bridge: (?=\S+ was not stopped))([A-Za-z0-9_.-]+)/)?.[1] ?? scene;  // [bridge] READY follows its launching line
    if (/^bridge: not ready .*(?:still starting|start was interrupted)/.test(line)) sessions.set(scene, true);  // Kit is up
    else if (/^bridge: (?:stopped|not ready|no managed)|^\[bridge\] FAILED/.test(line)) sessions.set(scene, false);
    else if (/^bridge: (?:ready|\S+ was not stopped)|^\[bridge\] READY/.test(line)) sessions.set(scene, true);
  }
  const running = [...sessions].filter(([, up]) => up).map(([scene]) => scene || "the scene");
  const onDisk = !changed ? "changes on disk not checked (the session was resumed within this turn)" :
    changed.length ? `changed on disk in this turn: ${changed.slice(0, MOST_LISTED).join(", ")}${changed.length > MOST_LISTED ? `, and ${changed.length - MOST_LISTED} more` : ""}` : "none changed on disk in this turn";
  const listed = (paths) => paths.slice(0, MOST_LISTED).join(", ");
  const duringBake = !bakes.length || !changed?.length ? "" :
    [early && (early.length ? `NOT only during the bake: changed before it: ${listed(early)}` : "none had changed when the bake started"),
      late && (late.length ? `NOT only during the bake: changed after verify-bake: ${listed(late)}` : "none changed after verify-bake"),
      early && late && !early.length && !late.length && "so they changed only during the bake"].filter(Boolean).map((text) => `; ${text}`).join("");
  // A bake lost with its session may be repeated: only one with no later apply of that scene is still not saved (WF-AI-023
  // at 5e70d978 was saved and verified, and its record said the edits were lost).
  const printed = find(/^(?:bridge: the bake the user asked for was not taken: |apply_authored_snapshot applied: )/);
  const drops = printed.flatMap((line, at) => {
    const dropped = line.match(/^bridge: .* live edits of (\S+) are discarded/)?.[1];
    return dropped ? [printed.slice(at + 1).some((later) => later.startsWith("apply_") && later.includes(`/${dropped}.`))] : [];
  });
  const lost = !drops.length ? "" : drops.every(Boolean) ?
    "; a first try was not saved (its session was stopped before the bake was taken); a later bake of the scene was applied" :
    "; NOT saved: the session was stopped before the bake was taken, so its live edits are lost";
  // A stop ends the edits made before it, also when the scene was opened again since. Of a session edited in an earlier
  // turn only the stop is known here.
  const lastStop = log.findLastIndex((entry) => entry.seen.some((line) => /^bridge: stopped scene=/.test(line)) && entry.op === "stop");
  const live = edits.filter((entry) => completed(entry) && !timedOut(entry)), later = (entry) => log.indexOf(entry) > lastStop;
  const unsure = edits.some((entry) => later(entry) && !live.includes(entry) && !(failure(entry) && !timedOut(entry)));
  const liveLeft = !stopped.length ? (live.length ? "edits stay live, " : unsure ? "whether an edit took effect is not known, " :
    edits.length ? "no live edit was completed, " : "no live edit in this turn, ") :
    live.some(later) ? (live.every(later) ? "edits made after the stop stay live; " : "the live edits before the stop are gone, the later ones stay live; ") :
      `the session was stopped, so its live edits are gone; ${unsure ? "whether a later edit took effect is not known; " : ""}`;
  const unbaked = !changed ? "" : changed.length ? "; sources changed without a bake (see Owning sources)" :
    `; ${liveLeft}sources unchanged`;
  return [RECORD_HEADER,
    `- Skills used: ${skills.length ? skills.join(", ") : "none recorded"}.`,
    `- Live session / bridge: ${bridge.length ? bridge.slice(-3).join(" | ") : "no bridge status printed in this turn"}.`,
    `- Edits applied live: ${done.length ? done.join("; ") : "none"}${failed.length ? `; failed (inspect before the next edit, part of one may show): ${failed.join("; ")}` : ""}${unreported.length ? `; no completion printed, outcome unknown (inspect it): ${unreported.join("; ")}` : ""}${unknown.length ? `; timed out, outcome unknown (inspect it): ${unknown.join("; ")}` : ""}.`,
    `- Persistence: ${bakes.length ? `authorized by the user's words ${bakes.map((entry) => quote(entry.words ?? "")).join(", ")}${lost}` : `${asked ? `the user asked (${quote(asked)}), but no bake was recorded` : "not requested in this turn"}${unbaked}`}.`,
    `- Owning sources: ${[...(applied.length ? applied : refusedApply.slice(-1)), onDisk].join(" | ")}${duringBake}.`,
    `- Static tests: ${tests.length ? tests.map((entry) => `${entry.command} ${outcome(entry)}`).join("; ") : "none run in this turn"}.`,
    `- Live visual and camera checks (vlcheck): ${visual.length ? visual.join(" | ") : "none in this turn"}.`,
    `- Persisted visual checks (verify-bake --check): ${persistedVisual.length ? persistedVisual.join(" | ") : nothingSaved ? "not applicable, nothing was saved in this turn" : "none in this turn"}.`,
    `- Joints: ${[...joints.slice(-2), ...moved, ...[...savedJoints.values()].flat()].join(" | ") || "none measured in this turn"}.`,
    ...(tilts.size ? [`- Robot stance, measured: ${[...tilts.values()].join(" | ")}.`] : []),
    ...(direction.lines.length ? [`- Robot direction, measured: ${direction.lines.join(" | ")}.`] : []),
    `- verify-bake: ${verify.length || cutShort.length ? [...verify, ...cutShort].join(" | ") : nothingSaved ? "not applicable, nothing was saved in this turn" : "not run in this turn"}.`,
    `- Dynamic rollout: ${rollouts.length ? rollouts.join("; ") : rolloutAsked ? "NOT run, although the user asked for one: what the robot does is not known" : "none run in this turn"}.`,
    `- Stop: ${[...stopped, ...(running.length ? [`session left running: ${running.join(", ")}`] : [])].join(" | ") || (bridge.length || edits.length ? "no session was stopped in this turn" :
      log.some((entry) => entry.tool === "live_scene_edit.py") ? "no stop recorded, the session's final state is not known" : "no live session used in this turn")}.`,
    `- Unresolved mismatches: ${mismatches.length ? mismatches.join(" | ") : "none recorded"}.`].join("\n");
}

// "Validate the rule-based rollout": static tests alone do not answer it. A clause that refuses or only asks about a
// rollout is no such request.
export function asksForRollout(userText) {
  return String(userText ?? "").split(/[.!?\n;]+/).some((clause) =>
    /\b(?:validate|verify|run|execute|do|perform|check|test)\b.*\brollouts?\b/i.test(clause) &&
    !/\b(?:no|not|never|without|skip|don't|how|should|later)\b/i.test(clause));
}

// WF-AI-004 (NVBug 7074730): the user asked for a rollout, the agent ran the static tests five times, then reported the
// rollout "as designed". Told right after a test run, it can still do it.
function rolloutOpen(state) {
  return asksForRollout(state.userText) && !state.sceneLog.some((entry) => entry.tool === "rollout");
}

// The README prints its prompts in quotes, and a user pastes them that way: a message that is one quoted text is the
// user's own words. Read as quoted text, the whole request of WF-AI-004 instructed nothing (a32877b6).
function unwrapped(userText) {
  const text = String(userText ?? "");
  return text.match(/^\s*"([^"]*)"\s*$/)?.[1] ?? text.match(/^\s*\u201c([^\u201c\u201d]*)\u201d\s*$/)?.[1] ?? text;
}

// What the user tells the agent to make a robot face ("Keep G1 facing the center of the table"): the words that name it,
// and how far off its front may be. Only a centre is a point; "facing the table" from beside one end is still true well
// off its middle. An export is refused on this, so only a direct instruction counts, not how the scene is described, and
// nothing does once a later sentence speaks of a direction in a way this does not read (Greptile on #440).
const PLACES = /^[^a-z]*(?:(?:please|then|now|also|next|finally|and)\W+)*(?:keep|make|turn|rotate|place|move|stand|put|set|position|orient|point|let|have|ensure|add|face)\b/i;
const DIRECTION = /\b(?:fac(?:e|es|ed|ing)|turn\w*|rotate[sd]?|rotating|rotation|orient\w*|spin\w*|flip\w*|revers\w*|away|yaw|degrees?|look(?:s|ing)?|point(?:s|ing)?)\b/i;
export function facingAsked(userText) {
  let asked = null;
  // "1 m away" is a distance
  for (const clause of unwrapped(userText).replace(/\b(c?m|met(?:er|re)s?|feet|ft) away\b/gi, "$1").split(/[.!;\n]+(?!\d)/)) {
    if (!DIRECTION.test(clause)) continue;
    const at = clause.match(/^(.*?)\bfac(?:e|es|ing)\s+(.*)$/i);
    const named = at?.[2].match(/^(.*?)(?=,|\b(?:and|then|with|while|so|but|from|at|before|after|until)\b|$)/i)[0] ?? "";
    const words = (named.toLowerCase().match(/[a-z0-9]+/g) ?? []);
    const target = words.filter((word) => word.length > 2 && !/^(?:the|its|towards?|cent(?:er|re)|middle|edge|side|front|nearest)$/.test(word));
    const plain = at && PLACES.test(clause) && target.length && !DIRECTION.test(named) && !DIRECTION.test(at[2].slice(named.length)) &&
      !/\?|["`\u201c]|\b(?:no|not|never|without|don't|if|unless|how|whether|when|currently|already)\b/i.test(clause) &&
      !/\b(?:camera|view|light|lamp|image|picture)\b/i.test(at[1]);
    asked = plain ? { words: target, most: words.some((word) => /^(?:cent(?:er|re)|middle)$/.test(word)) ? 30 : 90,
      subject: at[1].toLowerCase().match(/[a-z0-9]+/g) ?? [] } : null;
  }
  return asked;
}

// The last measured direction of the robot towards what the user named, from live_scene_edit.py's robot_facing lines.
// Nothing with two robots, or when the sentence also names another asset ("turn the cart to face the table"): what should
// face it is not known.
function facing(log, userText) {
  const asked = facingAsked(userText);
  const last = new Map(), others = new Set();
  for (const line of asked ? log.flatMap((entry) => entry.lines) : []) {
    const [, prim, asset, off] = line.match(/^robot_facing prim=(\S+) asset=(\S+) off_deg=([\d.]+): /) ?? [];
    if (!prim) continue;
    const name = asset.split("/").at(-1).replace(/([a-z0-9])([A-Z])/g, "$1 $2").toLowerCase().split(/[^a-z0-9]+/);
    if (asked.words.some((word) => name.includes(word))) last.set(`${prim} ${asset}`, { prim, line, off: Number(off) });
    else name.forEach((word) => others.add(word));
  }
  const all = [...last.values()];
  if (!all.length || asked.subject.some((word) => others.has(word) && !asked.words.includes(word)) || new Set(all.map((each) => each.prim)).size > 1) return { lines: [], away: "" };
  return { lines: all.map((each) => each.line), away: all.every((each) => each.off > asked.most) ? all[0].line : "" };
}
const TURN = "Turn it with the rotation this line names (set-transform --rotation), or with place-facing --target <asset> " +
  "--edge-distance <metres>; then check its camera again.";

// Refusing a check needs more than a reminder does: the message itself instructs a rollout ("Run a rollout.", "add the mode,
// then validate the rule-based rollout"). A question, an explanation, a condition, quoted text or a rollout's code, log or
// results is no such instruction (Greptile on #440).
export function instructsRollout(userText) {
  const own = unwrapped(userText).replace(/```[\s\S]*?(?:```|$)|`[^`]*`|"[^"]*"|\u201c[^\u201d]*\u201d|(?<!\w)'[^'\n]*'(?!\w)/g, " QUOTED ")
    .replace(/^\s*>.*$/gm, "").replace(/,?[ \t]*\n[ \t]*(?=[a-z])/g, " ");
  return (own.match(/[^.!?\n;]+[.!?\n;]*/g) ?? []).some((clause) => !clause.includes("?") && asksForRollout(clause) &&
    !/\b(?:explain|describe|tell|show|say|what|why|when|whenever|whether|if|unless|would|could|can|may|might|example|means?|about|document(?:ation)?)\b/i.test(clause) &&
    /(?:^[^a-z]*(?:(?:please|then|now|also|next|finally|and)\W+)*|,\s*|\b(?:and|then|please|also)\s+)(?:validate|verify|run|execute|do|perform|check|test)\b[^,]*\brollouts?(?=\s*(?:$|[^\w\s-])|\s+(?:and|then|with|for|in|on|at|of|once|again|now|to)\b)/i.test(clause));
}

// WF-AI-004 at a153c113: told so after each of six checks, the agent linted and ran the passed suite again, then reported
// the rollout's command as something to try. Once a whole suite has passed, the next check is the rollout.
function rolloutFirst(command, state) {
  if (!instructsRollout(state.userText) || !rolloutOpen(state) || !state.sceneLog.some((entry) => /\brun_tests\.py\b/.test(entry.command) &&
    entry.seen.some((line) => /^all selected test suites passed/.test(line)))) return false;
  const tools = sceneEntries(command, "", null).map((entry) => entry.tool);
  // Told so after the passed suite, the agent printed "=== Done ===" with echo and ended its turn (a32877b6).
  const words = shellCommands(command);
  const onlyPrints = words.length > 0 && words.every(([name]) => /^(?:echo|printf|true|:)$/.test(name ?? "")) &&
    !/[<>]/.test(command.replace(/"(?:\\.|[^"\\])*"|'[^']*'/g, ""));
  return (onlyPrints || tools.includes("tests")) && !tools.includes("rollout");
}

// WF-AI-004 at ddbda5ee (NVBug 7184853): a Task written from memory ended 24 runs in a row in a new Python error, one patch
// after another, until the time was over. How many runs since the last one that simulated an episode ended that way.
function brokenRuns(log) {
  let count = 0;
  for (const entry of log.filter((each) => each.tool === "rollout").reverse()) {
    if (!brokenRun(entry)) break;
    count++;
  }
  return count;
}

// A run of its own that ended in an error raised through the scene's own modules: not a full GPU, a missing checkpoint or
// a policy server or checkpoint that does not serve the scene, which writing the file again does not mend.
// Where a run ended in a Python error: the exception, and the last line of the scene's files that led to it.
function runError(entry) {
  const line = entry.seen.findLast((each) => /^(?:[A-Za-z_]\w*\.)*[A-Z]\w*(?:Error|Exception): /.test(each));
  const frame = entry.seen.map((each) => each.match(/^File "[^"]*?(arena\/i4h_arena\/(?:envcfg|policies|scenes)\/\w+\.py)", line (\d+)/)).filter(Boolean).at(-1);
  return line && frame ? { error: line.slice(0, 200), at: `${frame[1]}:${frame[2]}` } : null;
}
// WF-AI-004 at 5d7ae204: the Task imported isaaclab_arena.tensor_utils; the repository has i4h_arena.tensor_utils. The reply
// called it a fault of the environment.
function brokenRunHint(entry, root) {
  const found = runError(entry);
  if (!found) return "";
  const missing = found.error.match(/^ModuleNotFoundError: No module named '[\w.]*?(\w+)'/)?.[1];
  const here = missing ? [["arena", "i4h_arena"], ["common", "i4h_common"]].filter(([folder, name]) =>
    existsSync(resolve(root, folder, name, `${missing}.py`))).map(([, name]) => `${name}.${missing}`) : [];
  return `\n[i4h] The run ended before an episode finished: ${found.error} (${found.at}). ` +
    (here.length ? `The import is wrong, the environment is not: this repository has the module as ${here.join(" and ")}. ` :
      "Compare that line with the matching part of local-agent/references/arena-task-example.md before you call it a fault of the environment. ") +
    "Correct the file, then run the same command again in this turn. If it stays broken, report the rollout as failed with this error.";
}
function brokenRun(entry) {
  return entry.tool === "rollout" && !entry.shared &&
    !entry.seen.some((line) => /episodes succeeded|episode\(s\) ran/.test(line)) &&
    entry.seen.some((line) => /^(?:[A-Za-z_]\w*\.)*[A-Z]\w*(?:Error|Exception): /.test(line)) &&
    entry.seen.some((line) => /i4h_arena\/(?:envcfg|policies|scenes)\/\w+\.py/.test(line)) &&
    !entry.seen.some((line) => /out of memory|OutOfMemory|server failed to infer|rejected reply|checkpoint does not match/i.test(line));
}

function resetTurn(state, userText = "") {
  state.userText = userText;
  state.sceneLog = [];
  state.sources = null;
  state.baked = new Set();
  state.created = new Set();
  state.results.clear();
  state.pipelineTurn = false;
  state.pendingAttempt = false;
  state.dryRun = false;
  state.dryRunDetails = "";
}

function collect(output, state) {
  state.pipelineTurn = true;
  const matches = [...String(output ?? "").matchAll(/^\[e2e\] result=(.+)$/gm)];
  for (const match of matches) state.results.add(match[1]);
  state.evidence.record(output);
  state.dryRun = String(output ?? "").includes("[e2e] dry run: no stages executed");
  if (state.dryRun) {
    state.dryRunPassed = true;
    state.dryRunDetails = String(output ?? "").split("\n")
      .filter((line) => /^\[e2e\] (?:env=|run_dir=)/.test(line)).join("\n");
  }
  state.pendingAttempt = !matches.length && !state.dryRun;
}

// The checkout a call works in. The shell's own directory moves with cd, so neither it nor a workdir inside the checkout
// is the root: after "cd arena" the guard looked for manifests and sessions under arena/ and refused nothing.
export function checkoutRoot(directory, fallback) {
  for (let at = resolve(directory ?? fallback); ; at = dirname(at)) {
    if (existsSync(resolve(at, "arena/i4h_arena"))) return at;
    if (at === dirname(at)) return fallback;
  }
}

export async function executionPolicy({ client } = {}) {
  const restoring = new Map();
  const home = checkoutRoot(process.cwd(), process.cwd());
  const parents = new Map();
  // A subagent's prompt is written by the model: it authorizes nothing, the user's message to its parent does.
  async function parentOf(id) {
    if (!parents.has(id)) {
      try {
        const response = await client?.session?.get?.({ path: { id } });
        parents.set(id, (response?.data ?? response)?.parentID ?? null);
      } catch { parents.set(id, null); }
    }
    return parents.get(id) === id ? null : parents.get(id);
  }
  async function userOf(id) {
    for (let parent = await parentOf(id), depth = 0; parent && depth < 8; parent = await parentOf(id), depth++) id = parent;
    return stateFor(id);
  }
  async function stateFor(id) {
    if (!restoring.has(id)) {
      restoring.set(id, (async () => {
        const state = { privileged: new Set(), skips: new Set(), results: new Set(), pipelineTurn: false,
          evidence: new RunEvidence(), userText: "", baked: new Set(), created: new Set(), sceneLog: [], sources: null, early: null, verified: null };
        try {
          const response = await client?.session?.messages?.({ path: { id } });
          const child = Boolean(await parentOf(id));
          let lastUser = null;
          for (const { info, parts = [] } of (response?.data ?? response) || []) {
            for (const part of parts) {
              if (info?.role === "user" && part.type === "text" && !part.synthetic) {
                // One user message may hold several text parts: the turn's words are all of them.
                resetTurn(state, lastUser === info ? `${state.userText}\n${part.text ?? ""}` : part.text ?? "");
                lastUser = info;
                state.messageID = `${id}:${info?.id ?? ""}`;
                if (!child) grant(part.text ?? "", state);
              }
              if (part.type === "tool" && part.tool === "bash" && part.state?.status === "completed") {
                const command = part.state.input?.command;
                state.evidence.inspect(command ?? "", part.state.input ?? {});
                state.sceneLog.push(...sceneEntries(command, part.state.output, part.state.metadata?.exit));
                if (part.state.metadata?.exit === 0) for (const scene of createdScenes(command ?? "")) state.created.add(scene);
                for (const scene of authorizedBakes(command, part.state.output)) state.baked.add(scene);
                state.privileged.delete(command);
                for (const granted of state.privileged) {
                  if (command === withGrants(granted, state.skips)) state.privileged.delete(granted);
                }
                if (isPipeline(part.state.input?.command ?? "")) collect(part.state.output, state);
              }
            }
          }
        } catch { /* missing stored evidence grants no permission */ }
        return state;
      })());
    }
    return restoring.get(id);
  }
  const policy = {
    "chat.message": async (input, output) => {
      const state = await stateFor(input.sessionID);
      const texts = (output?.parts ?? []).filter((part) => part.type === "text" && !part.synthetic)
        .map((part) => part.text ?? "");
      if (!texts.length) return;
      const child = Boolean(await parentOf(input.sessionID));
      if (!child) retireBakes(home, state);
      resetTurn(state, texts.join("\n"));
      state.messageID = `${input.sessionID}:${output?.message?.id ?? input.messageID ?? Date.now()}`;
      state.sources = sourceDigests(home);
      state.early = state.atRequest = state.verified = null;
      if (child) return;
      for (const text of texts) grant(text, state);
      recordUserMessage(home, state.userText, state.messageID);
    },
    "shell.env": async (input, output) => {
      if (!input?.sessionID || !output?.env) return;
      const asker = await userOf(input.sessionID);
      if (asker.userText) output.env.I4H_USER_MESSAGE = messageKey(asker.userText, asker.messageID ?? "");
    },
    "tool.execute.before": async (input, output, skills = new Set()) => {
      const state = await stateFor(input.sessionID);
      const asker = await userOf(input.sessionID);
      const turn = { baked: new Set([...asker.baked, ...state.baked]), created: new Set([...asker.created, ...state.created]),
        sourceWork: userRequest(asker.userText).source, editRequest: Boolean(asker.userText) &&
        ![...skills].some((skill) => SOURCE_SKILLS.has(skill)) && !asksForSourceChange(asker.userText) };
      const args = output?.args ?? {};
      if (["edit", "write", "patch", "apply_patch", "multiedit"].includes(input.tool) && toolPaths(args).some((path) =>
        state.evidence.contains(path, args.workdir) &&
        (existsSync(resolve(args.workdir ?? state.evidence.cwd, path)) || basename(path) === "execution.json")))
        throw new Error("i4h execution guard: run artifacts are preserved; write a new run instead of changing execution evidence.");
      if (["edit", "write", "patch", "apply_patch", "multiedit"].includes(input.tool) && toolPaths(args).some((path) => CHECK_EVIDENCE.test(path)))
        throw new Error("i4h execution guard: visual-check evidence is written only by scripts/live_scene_edit.py " +
          "(capture-camera/capture-viewport --check, verify-bake --check); a hand-written record is not a check. " +
          "If no capture works, report that visual validation could not run.");
      const stray = outsideCheckout(args, resolve(home));
      if (stray) throw new Error(stray);
      const root = checkoutRoot(args.workdir ?? state.evidence.cwd, home);
      if (["edit", "write", "patch", "apply_patch", "multiedit"].includes(input.tool)) {
        const refusal = sceneSourceRefusal(toolPaths(args), root, turn, args);
        if (refusal) throw new Error(refusal);
      }
      if (input.tool !== "bash") return;
      const command = String(args.command ?? "");
      if (/\bI4H_USER_MESSAGE=|\b(?:unset|env|read)\b[^;&|\n]*\sI4H_USER_MESSAGE\b/.test(command)) throw new Error("i4h execution guard: I4H_USER_MESSAGE names the user's message " +
        "and is set for each command; run it without changing that variable.");
      const normalized = command.replace(/\\\n/g, "");
      const requests = bakeRequests(normalized);
      const usual = Number(process.env.OPENCODE_EXPERIMENTAL_BASH_DEFAULT_TIMEOUT_MS);
      if (args.timeout && usual > args.timeout && endsByItself(normalized)) args.timeout = usual;
      // Another conversation in this checkout may have written its own message there since, and its "Stop the bridge."
      // would allow this one's stop. Before every command: bridge.sh is also reached through stop.sh, run.sh or a script.
      if (asker.userText) recordUserMessage(root, asker.userText, asker.messageID);
      for (const request of requests) {
        if (!userRequest(asker.userText, request.words).words) {
          const words = bakeWords(asker.userText);
          throw new Error("i4h scene guard: bridge.sh bake takes the " +
            "user's own words from this turn's message, quoted whole (one or more of its sentences); these words are not in it. " +
            (words ? `The user did ask for it. Run: ./local-agent/bridge.sh bake ${request.scene} "${words}"` :
              "Without the user's request to bake, save or persist, the edits stay live-only: report and wait."));
        }
      }
      const shellAt = resolve(args.workdir ?? state.evidence.cwd);
      const liveSources = [...new Set(located(normalized, shellAt).flat().map((word) => String(word).match(SCENE_SOURCE)?.[0])
        .filter(Boolean))];
      if (liveSources.length) {
        const written = liveSources.filter((path) => changesSource(normalized, new RegExp(path.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")), shellAt));
        // Reading, tests and linters are never refused. Without a live session, git is allowed too: only a plain write is refused.
        const refusal = sceneSourceRefusal(written.filter((path) =>
          liveScene(root, path.match(SCENE_SOURCE)[2]) || plainWrite(normalized, path, shellAt)), root, turn);
        if (refusal) throw new Error(refusal);
      }
      if (checkEvidenceWrite(normalized)) throw new Error("i4h execution guard: visual-check evidence is written only by " +
        "scripts/live_scene_edit.py; read it with cat or jq, never create or change it. A hand-written record is not a check; " +
        "if no capture works, report that visual validation could not run.");
      if (state.evidence.inspect(normalized, args)) throw new Error("i4h execution guard: preserve failed run artifacts; removing or relocating run evidence is refused.");
      if (PRIVILEGED.test(normalized)) {
        if (!state.privileged.has(command)) throw new Error(
          'i4h execution guard: privileged command requires explicit user authorization. Report the exact command; the user may run it or send I4H authorization: {"privileged_command":"<exact command>"}.');
      }
      if (rolloutFirst(normalized, state)) throw new Error("i4h execution guard: this call did not run. The test suite has " +
        "passed in this turn, and the rollout the user asked for has not run. Run it now, before any other test or lint: load " +
        "i4h-workflow-validate, then ./run.sh <workflow> --<mode> --episodes 1. Report its \"k/N episodes succeeded\" line, " +
        "whatever it says; if it cannot run here, its error is the result. After it, tests and linters run again.");
      const ops = sceneEntries(normalized, "", null).map((entry) => entry.op);
      const { away } = facing(state.sceneLog, asker.userText);
      if (away && ops.includes("export-scene") && !ops.includes("set-transform") && !ops.includes("place-facing"))
        throw new Error("i4h execution guard: this export did not run. The user asked for a robot that faces " +
          `${facingAsked(asker.userText).words.join(" ")}, and the last measurement says that it looks elsewhere: ${away}. ${TURN} Then export.`);
      if (isPipeline(normalized)) {
        state.pipelineTurn = true;
        state.pendingAttempt = true;
        state.dryRun = false;
        const requested = shellCommands(normalized).filter(isPipelineCommand)
          .flatMap((words) => words.filter((word) => /^--skip-(?:mimic|annotate|replay|viz)$/.test(word)))
          .map((word) => word === "--skip-viz" ? "visualize" : word.slice(7));
        const missing = [...new Set(requested)].filter((stage) => !state.skips.has(stage));
        if (missing.length) throw new Error(
          `i4h execution guard: skip ${missing.join(", ")} requires explicit user authorization. Ask for I4H authorization: ` +
          `${JSON.stringify({skip_stages: [...new Set([...state.skips, ...requested])]})}.`);
        // A function-local export expires on return without discarding the
        // caller's other exports/cd. The self-removing function leaves no shell
        // helper behind and returns the original command's exit status.
        args.command = withGrants(command, state.skips);
      }
      if (PRIVILEGED.test(normalized)) state.privileged.delete(command);
      // A command before the bake in the same call ("ruff format ... && bridge.sh bake ...") may change them unseen.
      if (requests.length) state.atRequest = bakesFirst(normalized) ? changedSources(state.sources, home) : null;
    },
    "tool.execute.after": async (input, output) => {
      const state = await stateFor(input.sessionID);
      if (input.tool === "bash") {
        state.sceneLog.push(...sceneEntries(input.args?.command, output?.output, output?.metadata?.exit));
        // Only a bake that bridge.sh accepted opens the sources; a refused one changes nothing.
        for (const scene of authorizedBakes(input.args?.command, output?.output)) {
          (await userOf(input.sessionID)).baked.add(scene);
          state.early ??= state.atRequest ?? null;
        }
        if (/^verify_bake (?:passed|FAILED) /m.test(String(output?.output ?? "")))
          state.verified = shellCommands(input.args?.command ?? "").at(-1)?.includes("verify-bake") ? sourceDigests(home) : null;
        if (output && rolloutOpen(state) && sceneEntries(input.args?.command, output.output, output.metadata?.exit)
          .some((entry) => entry.tool === "tests")) output.output = `${output.output ?? ""}\n[i4h] The user also asked for a ` +
            "rollout, and none has run in this turn. Static tests do not show what the robot does: load " +
            "i4h-workflow-validate, run ./run.sh <workflow> --<mode> --episodes 1, and report its \"k/N episodes succeeded\" line, whatever it says.";
        const { away } = facing(state.sceneLog, (await userOf(input.sessionID)).userText);
        if (output && away && String(output.output ?? "").includes(away))
          output.output += `\n[i4h] The user asked for a robot that faces it, and it looks elsewhere. ${TURN}`;
        // WF-AI-004 at 6247ab44: the agent took the Task out of the scene to end a circular import, and reported the rollout.
        if (output && asksForRollout(state.userText) && /^==> \S+ \[[^\]]+\]: \d+ episode\(s\) ran.*; the scene has no success term/m.test(output.output ?? "") &&
          sceneEntries(input.args?.command, output.output, output.metadata?.exit).some((entry) => entry.tool === "rollout" && !entry.shared))
          output.output += "\n[i4h] This rollout measured nothing: the scene has no Task with a success condition. If the user asked for " +
            "one, set it as task=... in the scene's build() (local-agent/references/arena-task-example.md, part 3) and run again.";
        const broken = brokenRuns(state.sceneLog);
        if (output && broken && broken % 3 === 0 && sceneEntries(input.args?.command, output.output, output.metadata?.exit)
          .some(brokenRun)) output.output += `\n[i4h] ${broken} runs in a row ended in a Python error in the ` +
            "scene's own files. Do not patch the file from memory again. Print the part of local-agent/references/arena-task-example.md that " +
            "matches it (sed -n '/^## 1/,/^## 2/p' prints the Task, '/^## 2/,/^## 3/p' the policy), write the file again as a complete copy " +
            "of that code, change only the names, conditions and numbers the user asked for, then run again.";
        else if (output && broken) {
          const last = sceneEntries(input.args?.command, output.output, output.metadata?.exit).find(brokenRun);
          if (last) output.output += brokenRunHint(last, checkoutRoot(input.args?.workdir ?? state.evidence.cwd, home));
        }
        if (output?.metadata?.exit === 0) for (const scene of createdScenes(input.args?.command ?? "")) state.created.add(scene);
      }
      if (input.tool === "bash" && isPipeline(input.args?.command ?? "")) collect(output?.output, state);
    },
    sceneRecordFor: async (sessionID, skills) => {
      const state = await stateFor(sessionID);
      return sceneRecord(state.sceneLog, skills, changedSources(state.sources, home), bakeWords(state.userText), state.early,
        changedSources(state.verified, home), asksForRollout(state.userText), facing(state.sceneLog, state.userText));
    },
    "experimental.text.complete": async (input, output) => {
      const state = await stateFor(input.sessionID);
      if (!state.pipelineTurn) return;
      const summaries = [];
      if (state.pendingAttempt) summaries.push("Latest pipeline request did not complete: no execution facts were recorded for that request.");
      if (state.dryRun) summaries.push("Recorded pipeline result: dry run only; no stages executed.\n" +
        `${state.dryRunDetails || "Workflow identity and planned run directory: not recorded."}\n` +
        "Dry-run reached the completion marker. All stage outcomes: not executed. Skips/artifact paths are plans only; " +
        "datasets, visualizer, checkpoint and validation artifacts: not produced by this dry-run. " +
        "Validation: not run. Cleanup: no stage processes started. Final driver exit: 0 (completion marker).");
      for (const path of state.results) {
        try {
          const facts = JSON.parse(readFileSync(path, "utf8"));
          if (facts.schema_version !== 1 || !facts.stages) continue;
          const count = facts.validation;
          const counts = count ? `${count.successes}/${count.episodes} validation episodes succeeded` : "validation not run";
          const stages = Object.entries(facts.stages).map(([name, value]) => `${name}=${value.status}`).join(", ");
          const context = facts.context ?? {};
          const identity = ["workflow", "scene", "stack", "task", "embodiment", "trainable"]
            .map((key) => `${key}=${context[key] ?? "not recorded"}`).join(", ");
          const artifacts = ["datasets", "lerobot_metadata", "visualizer", "verification", "logs"]
            .map((key) => `${key}: ${facts.artifacts?.[key]?.join(", ") || "none recorded; inspect run directory"}`).join("\n");
          summaries.push(`Recorded pipeline result: ${facts.status.toUpperCase()}, exit ${facts.exit_status}; ${counts}.\n` +
            `${identity}.\nDry-run: ${state.dryRunPassed ? "completed in session" : "not recorded in session; prerequisite unverified"}.\n` +
            `Run directory: ${facts.run_dir ?? "not recorded"}.\nStages: ${stages}.\n` +
            `Skips: ${Object.entries(facts.stages).filter(([, value]) => value.status === "skipped")
              .map(([name, value]) => `${name} (${value.reason ?? "reason not recorded"})`).join(", ") || "none"}.\n` +
            `${artifacts}\nCheckpoint: ${facts.checkpoint || "none recorded; unavailable if finetune did not complete"}.\n` +
            `Cleanup: ${facts.cleanup ?? "not recorded; inspect owned processes before claiming cleanup"}\nEvidence: ${path}`);
        } catch { summaries.push(`Recorded pipeline result unavailable: ${path}. Do not claim pipeline success.`); }
      }
      // Pipeline conclusions are rendered from recorded facts, never model prose.
      output.text = summaries.length ? summaries.join("\n\n") : "Recorded pipeline result: no campaign execution facts; the pipeline did not complete.";
    },
  };
  // For the skill gate, not a hook of OpenCode's: the scenes this conversation baked at the user's current request.
  Object.defineProperty(policy, "bakedNow", { value: async (id) => (await stateFor(id)).baked });
  // The user's current request, which a compaction can leave out of its summary.
  Object.defineProperty(policy, "askedNow", { value: async (id) => (await stateFor(id)).userText });
  return policy;
}
