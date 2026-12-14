// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// OpenCode plugin that makes the Local Agent load the matching repository skill for each request (NVBug 7184853).
//
// The routing gate in agent-guidance.md was prose only, and the model skipped it: whole sessions ran
// shell commands, reads and edits without one `skill` call. A later run loaded only the read-only
// router `i4h-workflow` for a scene edit and then drove the live scene and baked it without the
// scene-edit skill, so none of that skill's checks ran. This plugin enforces three rules, each read
// from the repository rather than kept here:
//
// 1. Each user request needs a skill call. A new user message re-arms the gate, as agent-guidance.md
//    says ("Before the first repository Read, shell command, or edit for a user request"). A skill
//    already loaded earlier in the session (since the last compaction) is not sent again: its second
//    load returns a one-line confirmation, so a `--continue` chain does not fill the context.
// 2. A read-only skill (its SKILL.md `compatibility` starts with "Read-only.", such as the router
//    `i4h-workflow`) opens only the read tools. A shell, edit, write or subagent call needs a stage
//    skill from the routing table.
// 3. A shell command that runs a tool listed in agent-guidance.md's "Commands that need their skill"
//    table (the live scene bridge, the bake helpers, Nsight Systems) needs that tool's skill loaded
//    for the current request.
//
// The refusal reaches the model as that tool call's error and names the skill to load. A skill call
// counts only once it has run (tool.execute.after), so a call with a wrong skill name does not, and
// only for a skill in the routing table (or an i4h- skill if the table cannot be read): OpenCode also
// offers the user's own skills, which say nothing about this repository. Compaction drops the loaded
// skills from the context, so it re-arms the gate and the next load is sent in full. A subagent
// session (one with a parent) is let through: the parent's `task` call that created it already passed
// the gate. The exact request "Stop all" needs no skill, as agent-guidance.md says.
// I4H_AGENT_SKILL_GATE=0 turns the gate off.
//
// Hooks from @opencode-ai/plugin 1.19.3: chat.message, tool.execute.before, tool.execute.after
// (OpenCode runs it only when the tool returned, not when it threw, and uses its output object),
// experimental.session.compacting.

import { readFileSync } from "node:fs";

// Tools that read something in the checkout: a read-only skill opens these.
const READ_TOOLS = new Set(["read", "grep", "glob", "list"]);
// Tools that change or run something in the checkout, or start a subagent: these need a stage skill.
const WRITE_TOOLS = new Set(["bash", "edit", "write", "patch", "apply_patch", "multiedit", "task"]);

const FALLBACK_SKILL = "i4h-workflow";
// `opencode run` hands the prompt over in double quotes ("Stop all"), so allow quotes around it.
const STOP_ALL = /^\s*["'`]?\s*stop all[\s.!]*["'`]?\s*$/i;

const GUIDANCE = new URL("../agent-guidance.md", import.meta.url);
const SKILLS = new URL("../../skills/", import.meta.url);

// The rows of the table under `## <heading>` in agent-guidance.md, as [first cell, skill].
function guidanceTable(guidance, heading) {
  const start = guidance.indexOf(`\n## ${heading}\n`);
  if (start < 0) {
    return [];
  }
  const end = guidance.indexOf("\n## ", start + 1);
  return guidance
    .slice(start, end < 0 ? undefined : end)
    .split("\n")
    .map((line) => line.match(/^\|\s*([^|]+?)\s*\|\s*`([a-z0-9-]+)`\s*\|$/))
    .filter(Boolean)
    .map((match) => [match[1], match[2]]);
}

function readGuidance() {
  try {
    return readFileSync(GUIDANCE, "utf8");
  } catch {
    return "";
  }
}

// Whether a skill declares itself read-only in its SKILL.md front matter.
function isReadOnlySkill(name) {
  try {
    const text = readFileSync(new URL(`${name}/SKILL.md`, SKILLS), "utf8");
    const front = text.match(/^---\n([\s\S]*?)\n---/);
    const compatibility = front?.[1].match(/^compatibility:\s*(.*)$/m)?.[1] ?? "";
    return /^["']?read-only\b/i.test(compatibility.trim());
  } catch {
    return false;
  }
}

// `scripts/live_scene_edit.py` as a pattern: the path (or its file name) as a word of the command.
function commandPattern(cell) {
  const tool = cell.replace(/`/g, "").trim();
  const escaped = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const names = [...new Set([tool, tool.split("/").pop()])].map(escaped).join("|");
  return new RegExp(`(?:^|[^\\w.-])(?:${names})(?![\\w.-])`);
}

function routingList(table) {
  return [
    ...table.map(([request, skill]) => `- ${request}: ${skill}`),
    `If no row matches, load ${FALLBACK_SKILL}.`,
  ];
}

export const I4hSkillGate = async ({ client } = {}) => {
  if ((process.env.I4H_AGENT_SKILL_GATE ?? "1") === "0") {
    return {};
  }
  const guidance = readGuidance();
  const table = guidanceTable(guidance, "Load the matching skill first");
  const repoSkills = new Set(table.map(([, skill]) => skill));
  const isRepoSkill = (name) =>
    typeof name === "string" && (repoSkills.size ? repoSkills.has(name) : name.startsWith("i4h-"));
  const readOnly = new Map();
  const isReadOnly = (name) => {
    if (!readOnly.has(name)) {
      readOnly.set(name, isReadOnlySkill(name));
    }
    return readOnly.get(name);
  };
  const owned = guidanceTable(guidance, "Commands that need their skill").map(([cell, skill]) => ({
    tool: cell.replace(/`/g, "").trim(),
    skill,
    pattern: commandPattern(cell),
  }));

  // Repository skills loaded since the session's last compaction: their text is in the context.
  const inContext = new Map();
  // Repository skills loaded since the current user request.
  const forRequest = new Map();
  // The last skill outside the repository a session loaded, named in the refusal.
  const otherSkill = new Map();
  const stopAll = new Set();
  const children = new Map();
  // One stored-message lookup per session, shared by the parallel tool calls of a --continue turn.
  const restoring = new Map();

  const setOf = (map, id) => {
    if (!map.has(id)) {
      map.set(id, new Set());
    }
    return map.get(id);
  };

  // The repository skills an earlier process of this session loaded since its last compaction. Each
  // `opencode run --continue` is a new process; it still needs a skill call for its own request, but
  // a skill already in the context is only confirmed, not sent again.
  async function restore(sessionID) {
    if (!restoring.has(sessionID)) {
      restoring.set(
        sessionID,
        (async () => {
          let messages = [];
          try {
            const response = await client?.session?.messages?.({ path: { id: sessionID } });
            messages = (response?.data ?? response) || [];
          } catch {
            return;
          }
          let found = new Set();
          for (const { info, parts = [] } of Array.isArray(messages) ? messages : []) {
            // A compaction's summary message has summary: true; user messages carry a summary object (diffs).
            if (info?.summary === true || parts.some((part) => part?.type === "compaction")) {
              found = new Set();
            }
            for (const part of parts) {
              const name = part?.state?.input?.name;
              if (part?.type === "tool" && part.tool === "skill" && part.state?.status === "completed" && isRepoSkill(name)) {
                found.add(name);
              }
            }
          }
          const loaded = setOf(inContext, sessionID);
          found.forEach((name) => loaded.add(name));
        })(),
      );
    }
    await restoring.get(sessionID);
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

  function refusal(tool, sessionID, command) {
    const loaded = [...setOf(forRequest, sessionID)];
    const stage = loaded.filter((name) => !isReadOnly(name));
    const head = `i4h skill gate: this ${tool} call did not run.`;
    const owner = command ? owned.find(({ pattern }) => pattern.test(command)) : undefined;
    if (owner && stage.length && !loaded.includes(owner.skill)) {
      return [
        head,
        `It runs ${owner.tool}, which belongs to ${owner.skill}, and that skill is not loaded for this request` +
          ` (loaded: ${loaded.join(", ")}).`,
        `Call the skill tool with ${owner.skill}, follow its procedure and completion gate, then repeat this call.`,
      ].join("\n");
    }
    if (loaded.length) {
      return [
        head,
        `The skill loaded for this request (${loaded.join(", ")}) is read-only: it routes and reads, it does not run or change anything.`,
        "Call the skill tool with the stage skill that matches the user's request, follow it, then repeat this call:",
        ...table.filter(([, skill]) => !isReadOnly(skill)).map(([request, skill]) => `- ${request}: ${skill}`),
      ].join("\n");
    }
    const other = otherSkill.get(sessionID);
    return [
      `${head} No repository skill is loaded for the current request; each user request needs its matching skill.`,
      ...(other ? [`The skill "${other}" is not one of this repository's skills and does not count.`] : []),
      "Call the skill tool first with the skill that matches the user's request (a skill already loaded earlier",
      "in this session is confirmed in one line, not sent again):",
      ...routingList(table),
      "Then follow that skill and repeat this call.",
    ].join("\n");
  }

  return {
    "chat.message": async (input, output) => {
      const text = (output?.parts ?? [])
        .filter((part) => part?.type === "text" && !part.synthetic)
        .map((part) => part.text ?? "")
        .join("\n");
      if (!text.trim()) {
        return;
      }
      // A new user request: it needs its own skill call.
      forRequest.set(input.sessionID, new Set());
      if (STOP_ALL.test(text)) {
        stopAll.add(input.sessionID);
      } else {
        stopAll.delete(input.sessionID);
      }
    },
    "tool.execute.before": async (input, output) => {
      const id = input.sessionID;
      const reads = READ_TOOLS.has(input.tool);
      if ((!reads && !WRITE_TOOLS.has(input.tool)) || stopAll.has(id)) {
        return;
      }
      const loaded = setOf(forRequest, id);
      const command = input.tool === "bash" ? String(output?.args?.command ?? "") : "";
      const stage = [...loaded].some((name) => !isReadOnly(name));
      const owner = command ? owned.find(({ pattern }) => pattern.test(command)) : undefined;
      if ((reads && loaded.size) || (stage && (!owner || loaded.has(owner.skill)))) {
        return;
      }
      if (await isChild(id)) {
        return;
      }
      throw new Error(refusal(input.tool, id, command));
    },
    // Only a repository skill call that ran counts: an unknown skill name or a denied permission throws
    // first, and a skill of the user's own OpenCode setup says nothing about this repository.
    "tool.execute.after": async (input, output) => {
      if (input.tool !== "skill") {
        return;
      }
      const id = input.sessionID;
      const name = input.args?.name ?? output?.metadata?.name;
      if (!isRepoSkill(name)) {
        otherSkill.set(id, String(name));
        return;
      }
      otherSkill.delete(id);
      await restore(id);
      const loaded = setOf(inContext, id);
      if (loaded.has(name) && output && typeof output === "object") {
        output.output =
          `Skill ${name} is already loaded earlier in this session; its instructions above still apply. ` +
          "Follow its procedure and completion gate for this request.";
      }
      loaded.add(name);
      setOf(forRequest, id).add(name);
    },
    "experimental.session.compacting": async (input) => {
      // The compacted context no longer holds the skills' text: the next load is sent in full.
      inContext.set(input.sessionID, new Set());
      forRequest.set(input.sessionID, new Set());
      restoring.set(input.sessionID, Promise.resolve());
    },
  };
};
