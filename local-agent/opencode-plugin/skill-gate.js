// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Operation prerequisites for the Local Agent (NVBug 7184853). Orientation permits
// inspection; an operation's owning skill must be loaded before that operation.
// This does not classify natural-language requests. Multiple skills can coexist.
// Completed loads are restored across processes; compaction requires reloading.
// Children inherit completed parent loads, never a blanket tool exemption.

import { readFileSync } from "node:fs";

import { RECORD_HEADER, executionPolicy, toolPaths } from "./execution-policy.js";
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
  if (["edit", "write", "patch", "apply_patch", "multiedit", "bash"].includes(tool)) {
    const targets = tool === "bash" ? segments.filter((words) => !isInspection(words)).map((words) => words.join(" ")) : toolPaths(args);
    if (targets.some((target) => /(?:arena\/i4h_arena\/(?:scenes|policies|environments|envcfg|embodiments|devices|assets)|workflows\/[^\s]+\.yaml|tasks\/[^\s]+\.(?:yaml|py))/.test(target)))
      required.push("i4h-workflow-scene-edit");
  }
  return [...new Set(required)];
}

export const I4hSkillGate = async ({ client } = {}) => {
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
    for (const { info, parts = [] } of Array.isArray(storedMessages) ? storedMessages : []) {
      // A compaction's summary message has summary: true; user messages carry a summary object (diffs).
      if (info?.summary === true || parts.some((part) => part?.type === "compaction")) {
        found.clear();
        compacted.add(sessionID);
      }
      const ran = (part) =>
        part?.type === "tool" &&
        part.tool === "skill" &&
        part.state?.status === "completed" &&
        isRepoSkill(part.state?.input?.name);
      for (const part of parts.filter(ran)) found.add(part.state.input.name);
    }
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
      if (STOP_ALL.test(text)) {
        stopAll.add(input.sessionID);
      } else {
        stopAll.delete(input.sessionID);
      }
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
      await safety["tool.execute.before"](input, output, skills);
    },
    // Only a repository skill call that ran counts: an unknown skill name or a denied permission throws
    // first, and a skill of the user's own OpenCode setup says nothing about this repository.
    "tool.execute.after": async (input, output) => {
      await safety["tool.execute.after"](input, output);
      if (input.tool !== "skill") {
        return;
      }
      const name = input.args?.name;
      if (isRepoSkill(name)) {
        const skills = skillsFor(input.sessionID);
        skills.add(name);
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
      compacted.add(input.sessionID);
      // The stored skill call is now before the compaction, so it no longer counts.
      restoring.set(input.sessionID, Promise.resolve(new Set()));
    },
  };
};
