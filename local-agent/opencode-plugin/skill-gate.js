// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Operation prerequisites for the Local Agent (NVBug 7184853). Orientation permits
// inspection; an operation's owning skill must be loaded before that operation.
// This does not classify natural-language requests. Multiple skills can coexist.
// Completed loads are restored across processes; compaction requires reloading.
// Children inherit completed parent loads, never a blanket tool exemption.

import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";

import { RECORD_HEADER, checkoutRoot, executionPolicy, openScenes, plainWrites, startedScenes, subagentLiveChange, toolPaths, userRequest } from "./execution-policy.js";
import { profileApproval } from "./profile-approval.js";
import { shellCommands, isInspection } from "./shell-commands.js";

// Tools that read, change or run something in the checkout, or start a subagent.
const GATED_TOOLS = new Set([
  "bash",
  "read",
  "edit",
  "write",
  "patch",
  "apply_patch",
  "multiedit",
  "grep",
  "glob",
  "list",
  "task",
]);

const FALLBACK_SKILL = "i4h-workflow";
const FIRST_CALL_ID = "prt_i4h_first_call";
const FIRST_CALL = "[i4h] No repository skill is loaded in this session. If this request needs a tool, the first call is the " +
  "skill tool, with the skill the routing table names for the request (a scene edit: i4h-workflow-scene-edit). Do not look " +
  "for files first: every other tool is refused until a skill is loaded, and the skill says where things are.";
const STAY_ID = "prt_i4h_stay";
const STAY = "[i4h] This request asks to leave the live session running. When its work is done, reply with the report. Do not " +
  "run bridge.sh stop or stop.sh: a session that is still running is the wanted result, not something to clean up.";
// WF-AI-004 at a32877b6 (NVBug 7074730): OpenCode summarised the conversation within a turn and went on with its own
// "Continue if you have next steps". The summary named only earlier requests, so the rollout just asked for was not run.
const ASKED_ID = "prt_i4h_asked";
const askedNow = (text) => "[i4h] The conversation was summarised. The user's current request, word for word, is between the lines; " +
  `finish all of it, whatever the summary says.\n---\n${text.slice(0, 8000)}\n---`;
const OPEN_ID = "prt_i4h_open";
const openNow = (scenes) => `[i4h] Open live now: ${scenes.join(", ")}. A live edit goes on in that session: do not start it again while it is open.`;
// `opencode run` hands the prompt over in double quotes ("Stop all"), so allow quotes around it.
const STOP_ALL = /^\s*["'`]?\s*stop all[\s.!]*["'`]?\s*$/i;

// The rows of agent-guidance.md's "Load the matching skill first" table, as [request, skill].
function routingTable() {
  try {
    const guidance = readFileSync(new URL("../agent-guidance.md", import.meta.url), "utf8");
    return guidance
      .split("\n")
      .map((line) => line.match(/^\|\s*([^|]+?)\s*\|\s*`([a-z0-9-]+)`\s*\|$/))
      .filter(Boolean)
      .map((match) => [match[1], match[2]]);
  } catch {
    return [];
  }
}

function refusal(tool, table, other) {
  return [
    `i4h skill gate: no repository skill is loaded in this session, so this ${tool} call did not run.`,
    ...(other ? [`The skill "${other}" is not one of this repository's skills and does not count.`] : []),
    "Call the skill tool first with the skill that matches the user's request:",
    ...table.map(([request, skill]) => `- ${request}: ${skill}`),
    `If no row matches, load ${FALLBACK_SKILL}. Then follow that skill and repeat this call.`,
  ].join("\n");
}

// The model's first call was often the general skill for a request that has a row of its own; that skill permits
// inspection, so the turn went on without the task's procedure (NVBug 7184853).
function routingCheck(table) {
  return [
    `i4h skill gate: ${FALLBACK_SKILL} is the overview and routing skill, so this first load did not run. Compare the user's request with these rows:`,
    ...table.filter(([, skill]) => skill !== FALLBACK_SKILL).map(([request, skill]) => `- ${request}: ${skill}`),
    `If a row matches, load that skill instead. If none matches, or the user asks for an overview, repeat this call: it will run.`,
  ].join("\n");
}

// A record section the model wrote in a turn that ran no scene-edit helper: its header and the list under it.
function withoutModelRecord(text) {
  const kept = [];
  let inRecord = false;
  for (const line of text.split("\n")) {
    if (line.includes(RECORD_HEADER)) {
      inRecord = true;
      kept.push("Scene-edit record: none, no scene-edit helper ran in this turn.");
    } else if (!inRecord || !/^\s*(?:[-*+]\s.*|\s+\S.*)?$/.test(line)) {
      if (inRecord) kept.push("");
      inRecord = false;
      kept.push(line);
    }
  }
  return kept.join("\n");
}

const OWNING_SOURCE = /(?:(?<![A-Za-z0-9_.-])(?:arena\/)?i4h_arena\/(?:scenes|policies|environments|envcfg|embodiments|devices|assets)|workflows\/[^\s]+\.yaml|tasks\/[^\s]+\.(?:yaml|py))/;
const EDIT_TOOLS = ["edit", "write", "patch", "apply_patch", "multiedit"];

function changedTargets(tool, args) {
  if (EDIT_TOOLS.includes(tool)) return toolPaths(args);
  if (tool !== "bash") return [];
  return shellCommands(String(args.command ?? "").replace(/\\\n/g, "")).filter((words) => !isInspection(words)).map((words) => words.join(" "));
}

// WF-AI-004 (NVBug 7184853): in the turns after the bake the agent wrote a Task and run modes from memory. It had read
// neither the skill in that turn nor the worked example, so the Task was never connected to the scene and the
// "rule-based" mode only held the pose. A new Task or policy module starts from the example.
const TASK_EXAMPLE = "local-agent/references/arena-task-example.md";
// Reading its content counts: listing it, a command that failed, or another file's text beside it does not.
let exampleLines;
function holdsExample(output) {
  try {
    exampleLines ??= readFileSync(new URL("../references/arena-task-example.md", import.meta.url), "utf8").split("\n")
      .map((line) => line.trim()).filter((line) => line.length > 24);
  } catch { return false; }
  const text = String(output ?? "");
  return exampleLines.filter((line) => text.includes(line)).length >= 10;
}
function readsExample(tool, args, exit = 0, output = "") {
  if (tool === "read") return [args?.filePath, args?.path].some((value) => String(value ?? "").includes(TASK_EXAMPLE));
  return tool === "bash" && exit === 0 && holdsExample(output) && shellCommands(String(args?.command ?? "")).some((words) =>
    ["cat", "nl", "less", "more", "head", "tail", "sed", "awk"].includes(words[0]) && words.some((word) => word.includes(TASK_EXAMPLE)));
}
const TASK_MODULE = /(?<![A-Za-z0-9_.-])(?:arena\/)?i4h_arena\/(?:envcfg|policies)\/[^/\s"'`]+\.py/;
const isNew = (path) => !existsSync(resolve(path)) && !existsSync(resolve(path.replace(/^(?:\.\/)?i4h_arena\//, "arena/i4h_arena/")));
function newTaskModule(tool, args) {
  if (EDIT_TOOLS.includes(tool)) return toolPaths(args).some((path) => TASK_MODULE.test(path) && path.endsWith(".py") && isNew(path));
  if (tool !== "bash") return false;
  const command = String(args.command ?? "").replace(/\\\n/g, "");
  return plainWrites(command, TASK_MODULE) && [...command.matchAll(new RegExp(TASK_MODULE, "g"))].some(([path]) => isNew(path));
}
const changesOwningSource = (tool, args) => EDIT_TOOLS.includes(tool) ? toolPaths(args).some((path) => OWNING_SOURCE.test(path)) :
  tool === "bash" && plainWrites(String(args.command ?? "").replace(/\\\n/g, ""), OWNING_SOURCE);

// Match maintained entrypoints and source ownership, not the user's vocabulary.
function operationSkills(tool, args) {
  const required = [];
  const command = String(args.command ?? "").replace(/\\\n/g, "");
  const segments = shellCommands(command);
  if (tool === "bash") {
    for (const words of segments) {
      if (isInspection(words)) continue;
      for (let index = 0; index < words.length; index++) {
        const name = words[index].replace(/^.*\//, "");
        const args = words.slice(index + 1);
        if (/(?:^|\/)scripts\/e2e\/run\.sh$/.test(words[index])) {
          required.push("i4h-workflow-e2e");
          continue;
        }
        if (["live_scene_edit.py", "authoring_info.py", "apply_authored_snapshot.py", "isaacsim_send.py"].includes(name) ||
            /(?:^|\/)local-agent\/bridge\.sh$/.test(words[index])) required.push("i4h-workflow-scene-edit");
        if (name === "setup.sh") required.push("i4h-workflow-setup");
        if (name === "train.sh") required.push(args[0] === "rl" ? "i4h-workflow-train-rl" : "i4h-workflow-finetune");
        if (name === "run.sh" && !["list", "show", "--help", "-h"].includes(args[0])) {
          const modeIndex = args.indexOf("--mode");
          const mode = args.find((arg) => arg.startsWith("--mode="))?.slice(7) ?? (modeIndex >= 0 ? args[modeIndex + 1] : undefined);
          required.push(mode === "replay" || args.some((arg) => /^--replay(?:=|$)/.test(arg)) ? "i4h-workflow-dataset-replay" :
            mode === "teleop" || args.some((arg) => /^--teleop(?:=|$)/.test(arg)) ? "i4h-workflow-dataset-teleop" :
            ["policy", "rule-based", "demo"].includes(mode) || args.some((arg) => /^--(?:policy|rule-based|episodes)(?:=|$)/.test(arg)) ?
              "i4h-workflow-validate" : "i4h-workflow-scene-edit");
        }
        if (name === "create_blank_environment.py") required.push("i4h-workflow-create");
        if ((name === "nsys" && args[0] === "profile") || name === "nsys_step_table.py") required.push("i4h-workflow-profile");
      }
    }
  }
  if (changedTargets(tool, args).some((target) => OWNING_SOURCE.test(target))) required.push("i4h-workflow-scene-edit");
  return [...new Set(required)];
}

export const I4hSkillGate = async ({ client, directory = process.cwd() } = {}) => {
  const history = new Map();
  const messages = (args) => {
    const id = args.path.id;
    if (!history.has(id)) history.set(id, Promise.resolve(client?.session?.messages?.(args)));
    return history.get(id);
  };
  const dependencies = { client: { session: { messages, get: (args) => client?.session?.get?.(args) } } };
  const execution = await executionPolicy(dependencies);
  const approval = await profileApproval(dependencies);
  const sceneRecordFor = execution.sceneRecordFor;
  delete execution.sceneRecordFor;
  const safety = Object.fromEntries([...new Set([...Object.keys(execution), ...Object.keys(approval)])]
    .map((hook) => [hook, async (...args) => {
      await execution[hook]?.(...args);
      await approval[hook]?.(...args);
    }]));
  if ((process.env.I4H_AGENT_SKILL_GATE ?? "1") === "0") return safety;
  const table = routingTable();
  const repoSkills = new Set(table.map(([, skill]) => skill));
  const isRepoSkill = (name) =>
    typeof name === "string" && (repoSkills.size ? repoSkills.has(name) : name.startsWith("i4h-"));
  const loaded = new Map();
  const compacted = new Set();
  const skillsFor = (id) => loaded.get(id) ?? new Set();
  // The last skill outside the repository a session loaded, named in the refusal.
  const otherSkill = new Map();
  const stopAll = new Set();
  // Sessions whose first load of the general skill was answered with the routing rows.
  const routed = new Set();
  const children = new Map();
  // The skills each session loaded since the user's last message; a session without a user message here has no entry.
  const turnSkills = new Map();
  const exampleRead = new Set();
  // One stored-message lookup per session, shared by the parallel tool calls of a --continue turn.
  const restoring = new Map();

  // Whether an earlier process of this session loaded a skill since the session's last compaction.
  async function loadedBefore(sessionID) {
    let storedMessages = [];
    try {
      const response = await messages({ path: { id: sessionID } });
      storedMessages = (response?.data ?? response) || [];
    } catch {
      return new Set();
    }
    let found = new Set();
    let turn = null;  // the loads since the last user message of an earlier process
    for (const { info, parts = [] } of Array.isArray(storedMessages) ? storedMessages : []) {
      // A compaction's summary message has summary: true; user messages carry a summary object (diffs).
      if (info?.summary === true || parts.some((part) => part?.type === "compaction")) {
        found.clear();
        exampleRead.delete(sessionID);
        compacted.add(sessionID);
      }
      if (info?.role === "user" && parts.some((part) => part?.type === "text" && !part.synthetic && (part.text ?? "").trim())) turn = new Set();
      const ran = (part) =>
        part?.type === "tool" &&
        part.tool === "skill" &&
        part.state?.status === "completed" &&
        isRepoSkill(part.state?.input?.name);
      for (const part of parts.filter(ran)) {
        found.add(part.state.input.name);
        turn?.add(part.state.input.name);
      }
      if (parts.some((part) => part?.type === "tool" && part.state?.status === "completed" &&
        readsExample(part.tool, part.state.input, part.state.metadata?.exit ?? 0, part.state.output)))
        exampleRead.add(sessionID);
    }
    // A message this process received itself (chat.message) already began its own turn.
    if (turn && !turnSkills.has(sessionID)) turnSkills.set(sessionID, turn);
    return found;
  }

  async function sessionSkills(id) {
    if (!restoring.has(id)) restoring.set(id, loadedBefore(id));
    const restored = await restoring.get(id);
    const skills = new Set([...restored, ...skillsFor(id)]);
    // Parent lookup fails closed; no inheritance of future or failed loads.
    if (!children.has(id)) {
      try {
        const response = await client?.session?.get?.({ path: { id } });
        children.set(id, (response?.data ?? response)?.parentID ?? null);
      } catch { children.set(id, null); }
    }
    const parent = children.get(id);
    if (parent && parent !== id && !compacted.has(id)) {
      const inherited = loaded.has(parent) ? skillsFor(parent) : await loadedBefore(parent);
      for (const skill of inherited) skills.add(skill);
    }
    loaded.set(id, skills);
    return skills;
  }

  return {
    ...safety,
    "chat.message": async (input, output) => {
      await safety["chat.message"](input, output);
      const text = (output?.parts ?? [])
        .filter((part) => part?.type === "text" && !part.synthetic)
        .map((part) => part.text ?? "")
        .join("\n");
      if (text.trim()) turnSkills.set(input.sessionID, new Set());
      if (STOP_ALL.test(text)) {
        stopAll.add(input.sessionID);
      } else {
        stopAll.delete(input.sessionID);
      }
    },
    // The gate below refuses a first call that is not a skill, but 5 of 12 recorded WF-AI-004 / 023 / 053 / 078 runs still
    // began with glob, ls or a subagent, whatever the guidance says. So each model request says it next to the user's
    // message until a skill is loaded. Only the request carries it: the stored conversation is unchanged.
    "experimental.chat.messages.transform": async (input, output) => {
      await safety["experimental.chat.messages.transform"]?.(input, output);
      const message = (output?.messages ?? []).findLast((entry) => entry?.info?.role === "user");
      const id = message?.info?.sessionID;
      if (!id || stopAll.has(id)) return;
      // WF-AI-078 at 32efe7cd (NVBug 7184853): asked to leave the bridge running, the agent tried four times to stop it.
      const own = (message.parts ?? []).filter((part) => part?.type === "text" && !part.synthetic).map((part) => part.text ?? "").join("\n");
      const asked = own.trim() ? own : await execution.askedNow(id);
      if (!own.trim() && asked.trim()) message.parts = [...(message.parts ?? []).filter((part) => part?.id !== ASKED_ID),
        { id: ASKED_ID, sessionID: id, messageID: message.info.id, type: "text", synthetic: true, text: askedNow(asked) }];
      const { stay, bake, stop, source } = userRequest(asked);
      if (stay && !bake && !source) {  // a bake and source work stop the session to open the saved scene
        message.parts = [...message.parts.filter((part) => part?.id !== STAY_ID),
          { id: STAY_ID, sessionID: id, messageID: message.info.id, type: "text", synthetic: true, text: STAY }];
      }
      // WF-AI-078 at f2dace5e: the first command of "Continue from the first reopened scene" was another bridge.sh start.
      // Not beside a request to save or stop: told so with "Save ..., stop, and reopen", the agent never opened the saved
      // scene (WF-AI-078 at a153c113).
      const open = bake || stop ? [] : openScenes(checkoutRoot(directory, directory));
      message.parts = (message.parts ?? []).filter((part) => part?.id !== OPEN_ID);
      if (open.length) message.parts.push({ id: OPEN_ID, sessionID: id, messageID: message.info.id, type: "text", synthetic: true, text: openNow(open) });
      if ((await sessionSkills(id)).size) return;
      message.parts = [...(message.parts ?? []).filter((part) => part?.id !== FIRST_CALL_ID),
        { id: FIRST_CALL_ID, sessionID: id, messageID: message.info.id, type: "text", synthetic: true, text: FIRST_CALL }];
    },
    "tool.execute.before": async (input, output) => {
      const id = input.sessionID;
      if (input.tool === "skill" && output?.args?.name === FALLBACK_SKILL && table.length && !routed.has(id)) {
        routed.add(id);
        if (!(await sessionSkills(id)).size) throw new Error(routingCheck(table));
      }
      if (!GATED_TOOLS.has(input.tool)) return;
      const skills = await sessionSkills(id);
      const stoppingBridge = stopAll.has(id) && input.tool === "bash" &&
        /^\s*(?:\.\/)?local-agent\/bridge\.sh\s+stop\s+[a-z0-9_-]+\s*$/.test(output?.args?.command ?? "");
      const required = operationSkills(input.tool, output?.args ?? {}).filter((skill) => !skills.has(skill));
      if (required.length && !stoppingBridge) {
        throw new Error(`i4h skill gate: this ${input.tool} operation requires ${required.join(", ")}; ` +
          "general orientation and other task skills do not satisfy this prerequisite. Load it and retry.");
      }
      if (!skills.size && !stopAll.has(id)) {
        throw new Error(refusal(input.tool, table, otherSkill.get(id)));
      }
      // Which skills this request runs under: one loaded for an earlier request does not exempt this one's source changes.
      // A subagent works for its parent's request.
      const parent = children.get(id);
      if (parent && input.tool === "bash" && subagentLiveChange(output?.args?.command ?? "")) {
        throw new Error("i4h skill gate: a sub-agent may read the live scene (bridge.sh status, inspect, joint-state, " +
          "captures) and may not start, change, bake or stop it, so this command did not run. Report what you found; the " +
          "agent that has the user's request makes the change.");
      }
      const current = new Set([...(turnSkills.get(id) ?? (parent ? [] : skills)), ...(parent ? turnSkills.get(parent) ?? skills : [])]);
      await safety["tool.execute.before"](input, output, current);
      // After the scene guard: a change the user did not ask for is refused as that, not answered with a reload.
      const args = output?.args ?? {};
      const inTurn = turnSkills.get(id);
      if (inTurn && !children.get(id) && !inTurn.has("i4h-workflow-scene-edit") && changesOwningSource(input.tool, args)) {
        throw new Error("i4h skill gate: this is a new user request that changes workflow sources, so this " +
          `${input.tool} call did not run. Load i4h-workflow-scene-edit again: it says what a Task, a success condition, ` +
          "a run mode or a bake needs and how to validate it. That is a call of the skill tool, not a command. Then repeat this call.");
      }
      // WF-AI-078 at 32efe7cd (NVBug 7184853): a request for another scene, 13 turns after the skill was read, was built
      // from memory. A request that opens a live session starts from the skill. Opening the scene that this request saved
      // only finishes the save: refused eight times, the agent never compared the saved scene (WF-AI-078 at 5d7ae204).
      const opened = inTurn && !children.get(id) && !inTurn.has("i4h-workflow-scene-edit") && input.tool === "bash" ? startedScenes(args.command) : [];
      const baked = opened.length ? await execution.bakedNow(id) : new Set();
      if (opened.some((scene) => !baked.has(scene))) {
        throw new Error("i4h skill gate: this is a new user request that opens a live session, so this bash call did not " +
          "run. Load i4h-workflow-scene-edit again: it says how to build, check, save and report a scene. That is a call of the " +
          "skill tool, not a command. Then repeat this call; until the skill is loaded, every repeat is refused.");
      }
      if (newTaskModule(input.tool, args) && !exampleRead.has(id)) {
        throw new Error(`i4h skill gate: read ${TASK_EXAMPLE} before you write a new Task or policy module, so this ` +
          `${input.tool} call did not run. It holds a complete Task, walking policy, scene change and run modes; start from ` +
          "its files and change names, conditions and motion to what the user asked for.");
      }
    },
    // Only a repository skill call that ran counts: an unknown skill name or a denied permission throws
    // first, and a skill of the user's own OpenCode setup says nothing about this repository.
    "tool.execute.after": async (input, output) => {
      await safety["tool.execute.after"](input, output);
      if (readsExample(input.tool, input.args, output?.metadata?.exit ?? 0, output?.output)) exampleRead.add(input.sessionID);
      if (input.tool !== "skill") {
        return;
      }
      const name = input.args?.name;
      if (isRepoSkill(name)) {
        const skills = skillsFor(input.sessionID);
        skills.add(name);
        turnSkills.get(input.sessionID)?.add(name);
        loaded.set(input.sessionID, skills);
        otherSkill.delete(input.sessionID);
      } else {
        otherSkill.set(input.sessionID, String(name));
      }
    },
    // NVBug 7074730: a turn that ran a scene-edit helper ends its reply with the record of what the helpers printed.
    "experimental.text.complete": async (input, output) => {
      await safety["experimental.text.complete"]?.(input, output);
      const record = await sceneRecordFor(input.sessionID, [...await sessionSkills(input.sessionID)].sort());
      if (record) {
        // The record is rebuilt from the helper output every time: a section the reply already carries under its
        // header, whether the model wrote it or an earlier call of this hook appended it, is replaced, never kept.
        const text = String(output.text ?? "");
        const at = text.indexOf(RECORD_HEADER);
        output.text = `${(at >= 0 ? text.slice(0, at) : text).replace(/\s+$/, "")}\n\n${record}`;
      } else if (String(output.text ?? "").includes(RECORD_HEADER)) {
        output.text = withoutModelRecord(String(output.text));
      }
    },
    "experimental.session.compacting": async (input) => {
      loaded.delete(input.sessionID);
      exampleRead.delete(input.sessionID);
      compacted.add(input.sessionID);
      // The stored skill call is now before the compaction, so it no longer counts.
      restoring.set(input.sessionID, Promise.resolve(new Set()));
    },
  };
};
