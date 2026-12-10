// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// OpenCode plugin that makes the Local Agent load a repository skill before it works (NVBug 7184853).
//
// The routing gate in agent-guidance.md was prose only, and the model skipped it: whole sessions ran
// shell commands, reads and edits without one `skill` call. This plugin refuses a file, shell or
// subagent tool call in a session that has not loaded a skill yet. The refusal reaches the model as
// that tool call's error, so it can load the skill and try again.
//
// One skill load covers the session, not each prompt: reloading a long SKILL.md on every turn of a
// `--continue` chain would fill the context. Each `opencode run --continue` is a new process, so the
// first gated call of a session this process has not seen looks for a completed skill call in the
// session's stored messages; parallel calls share that one lookup. A skill call opens the gate only
// once it has run (tool.execute.after), so a call with a wrong skill name does not, and only for a
// skill in agent-guidance.md's routing table (or an i4h- skill if the table cannot be read): OpenCode
// also offers the user's own skills, which say nothing about this repository. Compaction drops the
// loaded skill from the context, so it re-arms the gate. A subagent session (one with a parent) is let
// through: the parent's `task` call that created it already passed the gate. The exact request
// "Stop all" needs no skill, as agent-guidance.md says. I4H_AGENT_SKILL_GATE=0 turns the gate off.
//
// Hooks from @opencode-ai/plugin 1.19.3: tool.execute.before, tool.execute.after (OpenCode runs it
// only when the tool returned, not when it threw), chat.message, experimental.session.compacting.

import { readFileSync } from "node:fs";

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

export const I4hSkillGate = async ({ client } = {}) => {
  if ((process.env.I4H_AGENT_SKILL_GATE ?? "1") === "0") {
    return {};
  }
  const table = routingTable();
  const repoSkills = new Set(table.map(([, skill]) => skill));
  const isRepoSkill = (name) =>
    typeof name === "string" && (repoSkills.size ? repoSkills.has(name) : name.startsWith("i4h-"));
  const loaded = new Set();
  // The last skill outside the repository a session loaded, named in the refusal.
  const otherSkill = new Map();
  const stopAll = new Set();
  const children = new Map();
  // One stored-message lookup per session, shared by the parallel tool calls of a --continue turn.
  const restoring = new Map();

  // Whether an earlier process of this session loaded a skill since the session's last compaction.
  async function loadedBefore(sessionID) {
    let messages = [];
    try {
      const response = await client?.session?.messages?.({ path: { id: sessionID } });
      messages = (response?.data ?? response) || [];
    } catch {
      return false;
    }
    let found = false;
    for (const { info, parts = [] } of Array.isArray(messages) ? messages : []) {
      // A compaction's summary message has summary: true; user messages carry a summary object (diffs).
      if (info?.summary === true || parts.some((part) => part?.type === "compaction")) {
        found = false;
      }
      const ran = (part) =>
        part?.type === "tool" &&
        part.tool === "skill" &&
        part.state?.status === "completed" &&
        isRepoSkill(part.state?.input?.name);
      if (parts.some(ran)) {
        found = true;
      }
    }
    return found;
  }

  async function isChild(sessionID) {
    if (!children.has(sessionID)) {
      let parent = false;
      try {
        const session = await client?.session?.get?.({ path: { id: sessionID } });
        parent = Boolean((session?.data ?? session)?.parentID);
      } catch {
        parent = false;
      }
      children.set(sessionID, parent);
    }
    return children.get(sessionID);
  }

  return {
    "chat.message": async (input, output) => {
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
    "tool.execute.before": async (input) => {
      const id = input.sessionID;
      if (!GATED_TOOLS.has(input.tool) || loaded.has(id) || stopAll.has(id)) {
        return;
      }
      if (!restoring.has(id)) {
        restoring.set(id, loadedBefore(id));
      }
      if (await restoring.get(id)) {
        loaded.add(id);
        return;
      }
      // A skill call that completed while this one waited for the lookup.
      if (loaded.has(id) || (await isChild(id))) {
        return;
      }
      throw new Error(refusal(input.tool, table, otherSkill.get(id)));
    },
    // Only a repository skill call that ran counts: an unknown skill name or a denied permission throws
    // first, and a skill of the user's own OpenCode setup says nothing about this repository.
    "tool.execute.after": async (input) => {
      if (input.tool !== "skill") {
        return;
      }
      const name = input.args?.name;
      if (isRepoSkill(name)) {
        loaded.add(input.sessionID);
        otherSkill.delete(input.sessionID);
      } else {
        otherSkill.set(input.sessionID, String(name));
      }
    },
    "experimental.session.compacting": async (input) => {
      loaded.delete(input.sessionID);
      // The stored skill call is now before the compaction, so it no longer counts.
      restoring.set(input.sessionID, Promise.resolve(false));
    },
  };
};
