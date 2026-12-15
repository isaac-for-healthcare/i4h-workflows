// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// NVBug 7185605: a profiling request is not acceptance of a later optimization.
// An omission guard for ordinary tools, not an OS sandbox for arbitrary programs.
import { resolve, relative, isAbsolute } from "node:path";
import { toolPaths } from "./execution-policy.js";
import { shellCommands, isInspection } from "./shell-commands.js";

const WRITERS = new Set(["edit", "write", "patch", "apply_patch", "multiedit"]);
const ROOT = resolve(new URL("../../", import.meta.url).pathname);
function sourcePath(path, cwd = ROOT) {
  path = path.replace(/\$\{PWD\}|\$PWD(?=\/|$)/g, cwd);
  const name = relative(ROOT, resolve(cwd, path)).replaceAll("\\", "/");
  if (name.startsWith("../") || isAbsolute(name) || /^(?:runs|docs)\//.test(name)) return null;
  return /^(?:arena|common|scripts|tasks|rl|workflows|tests|local-agent|skills)\//.test(name) ||
    /^(?:AGENTS\.md|run\.sh|setup\.sh|train\.sh)$/.test(name) ? name : null;
}

function inspection(words, cwd) {
  if (isInspection(words)) return true;
  if (words.some((word) => /`|\$\(/.test(word))) return false;
  // Readers may redirect their output to a new run artifact, never into source.
  for (let index = 0; index < words.length; index++) {
    const redirect = words[index].match(/^(?:\d*|&)>>?(.*)$/);
    if (redirect && sourcePath(redirect[1] || words[index + 1] || "", cwd)) return false;
  }
  if (["cat", "head", "tail", "rg", "grep", "wc", "less"].includes(words[0])) return true;
  if (words[0] === "sed" && words[1] === "-n" && /^[\d,$p;\s]+$/.test(words[2] ?? "")) return true;
  if (words[0] === "pytest") return true;
  return /(?:^|\/)python(?:3(?:\.\d+)?)?$/.test(words[0]) &&
    (words[1] === "-m" && words[2] === "pytest" || /(?:^|\/)nsys_step_table\.py$/.test(words[1] ?? ""));
}

// Standalone protocol lines only: fenced or quoted examples cannot grant rights.
function records(text, prefix) {
  let fence = "";
  const values = [];
  for (const line of String(text).split("\n")) {
    const marker = line.match(/^\s*(`{3,}|~{3,})/);
    if (marker) {
      if (!fence) fence = marker[1];
      else if (marker[1][0] === fence[0] && marker[1].length >= fence.length) fence = "";
      continue;
    }
    if (fence || !line.startsWith(prefix)) continue;
    try { values.push(JSON.parse(line.slice(prefix.length))); } catch { /* malformed is not approval */ }
  }
  return values;
}

export async function profileApproval({ client } = {}) {
  const sessions = new Map();
  const proposal = (state, text) => {
    if (!state.active) return;
    for (const value of records(text, "I4H profiling proposal: ")) {
      // Any new proposal revokes previous approval, including malformed revisions.
      state.approved = null;
      state.proposal = null;
      if (!value || typeof value !== "object" || Array.isArray(value) ||
          !/^[a-zA-Z0-9_-]{1,80}$/.test(value.id ?? "") || state.ids.has(value.id) ||
          typeof value.change !== "string" || !value.change.trim() ||
          !Number.isFinite(value.expected_ms_per_step) || value.expected_ms_per_step <= 0 ||
          !Array.isArray(value.files) || !value.files.length ||
          !value.files.every((path) => typeof path === "string" && sourcePath(path))) continue;
      state.ids.add(value.id);
      state.proposal = { id: value.id, files: new Set(value.files.map((path) => sourcePath(path))) };
    }
  };
  const user = (state, text) => {
    for (const value of records(text, "I4H authorization: ")) {
      if (!value || typeof value !== "object" || Array.isArray(value)) continue;
      // Only a user can end the profiling scope for independent work in a mixed
      // session. A later successful profile skill load opens a new guarded scope.
      if (value.profile_session === "end") {
        state.active = false;
        state.approved = null;
        state.proposal = null;
      }
      if (value.profile_proposal && value.profile_proposal === state.proposal?.id)
        state.approved = value.profile_proposal;
      if (value.profile_proposal === null) state.approved = null;
    }
  };
  async function stateFor(id) {
    if (!sessions.has(id)) sessions.set(id, (async () => {
      const state = { active: false, proposal: null, approved: null, ids: new Set() };
      try {
        const response = await client?.session?.messages?.({ path: { id } });
        for (const { info, parts = [] } of (response?.data ?? response) || []) {
          for (const part of parts) {
            if (part.type === "tool" && part.tool === "skill" && part.state?.status === "completed" &&
                part.state.input?.name === "i4h-workflow-profile") state.active = true;
            if (part.type === "text" && !part.synthetic) {
              if (info?.role === "user") user(state, part.text);
              if (info?.role === "assistant" && !info.summary) proposal(state, part.text);
            }
          }
        }
      } catch { /* no stored evidence, no approval */ }
      return state;
    })());
    return sessions.get(id);
  }
  return {
    "chat.message": async (input, output) => {
      const state = await stateFor(input.sessionID);
      for (const part of output?.parts ?? []) if (part.type === "text" && !part.synthetic) user(state, part.text);
    },
    "experimental.text.complete": async (input, output) => proposal(await stateFor(input.sessionID), output.text),
    "tool.execute.after": async (input) => {
      if (input.tool === "skill" && input.args?.name === "i4h-workflow-profile")
        (await stateFor(input.sessionID)).active = true;
    },
    "tool.execute.before": async (input, output) => {
      const state = await stateFor(input.sessionID);
      if (!state.active) return;
      const args = output?.args ?? {};
      let targets = WRITERS.has(input.tool) ? toolPaths(args) : [];
      if (input.tool === "bash") {
        targets = shellCommands(args.command).filter((words) => !isInspection(words))
          .flatMap((words) => words.join(" ").match(/(?:[^\s"'<>;]*\/)?(?:arena|common|scripts|tasks|rl|workflows|tests|local-agent|skills)\/[^\s"'<>;]+/g) ?? []);
      }
      targets = targets.map((path) => sourcePath(path, args.workdir)).filter(Boolean);
      if (!targets.length) return;
      // Running a maintained reader/capture tool does not write its source.
      if (input.tool === "bash" && shellCommands(args.command).every((words) => inspection(words, args.workdir))) return;
      if (state.approved !== state.proposal?.id || !targets.every((path) => state.proposal.files.has(path)))
        throw new Error('i4h profiling approval: this source change did not run. Report the measured baseline and ' +
          'one concrete optimization with its expected saving in ms/step, then end the turn. Include a standalone ' +
          'I4H profiling proposal: {"id":"unique-id","change":"one change","expected_ms_per_step":1,"files":["owning/file"]}. ' +
          'Only a later user message I4H authorization: {"profile_proposal":"unique-id"} accepts those files. ' +
          'A speed request, assistant/tool text, or skill load is not acceptance. Unrelated source edits in this ' +
          'profiling session also need an explicitly scoped proposal; reads, runs and artifacts remain available.');
    },
  };
}
