// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// NVBug 7185605: a profiling request is not acceptance of a later optimization.
// An omission guard for ordinary tools, not an OS sandbox for arbitrary programs.
import { statSync } from "node:fs";
import { resolve, relative, isAbsolute, basename } from "node:path";
import { toolPaths } from "./execution-policy.js";
import { shellCommands } from "./shell-commands.js";

const WRITERS = new Set(["edit", "write", "patch", "apply_patch", "multiedit"]);
const ROOT = resolve(new URL("../../", import.meta.url).pathname);
const expandedPath = (path, cwd) => path.replace(/\$\{PWD\}|\$PWD(?=\/|$)/g, cwd)
  .replace(/\$\{I4H_WORKFLOWS\}|\$I4H_WORKFLOWS(?=\/|$)/g, ROOT);
function sourcePath(path, cwd = ROOT) {
  path = expandedPath(path, cwd);
  const name = relative(ROOT, resolve(cwd, path)).replaceAll("\\", "/");
  if (name.startsWith("../") || isAbsolute(name) || /^(?:runs|docs)\//.test(name)) return null;
  return /^(?:arena|common|scripts|tasks|rl|workflows|tests|local-agent|skills)\//.test(name) ||
    /^(?:AGENTS\.md|run\.sh|setup\.sh|train\.sh)$/.test(name) ? name : null;
}

// Recognize destinations of ordinary shell writes, not program/input paths.
// This deliberately does not attempt to sandbox arbitrary shell or Python code.
function pythonWrites(code, argv) {
  const variables = new Map();
  const pathVariables = new Set();
  const targets = [];
  let unknown = false;
  const path = (expression) => {
    expression = expression.trim();
    const literal = expression.match(/^(["'])(.*?)\1$/);
    if (literal) return literal[2];
    const argument = expression.match(/^sys\.argv\[(\d+)\]$/);
    if (argument) return argv[Number(argument[1])];
    const wrapped = expression.match(/^(?:pathlib\.)?Path\((.*)\)$/);
    return wrapped ? path(wrapped[1]) : variables.get(expression);
  };
  const add = (expression) => {
    const value = path(expression);
    if (value === undefined) unknown = true;
    else targets.push(value);
  };
  for (const match of code.matchAll(/(?:^|[;\n])\s*(\w+)\s*=\s*((?:pathlib\.)?Path\([^\n]+?\)|["'][^"'\n]*["'])\s*(?=;|\n|$)/g)) {
    const value = path(match[2]);
    if (value !== undefined) variables.set(match[1], value);
    if (/^(?:pathlib\.)?Path\(/.test(match[2])) pathVariables.add(match[1]);
  }
  for (const match of code.matchAll(/(?:pathlib\.)?Path\(([^\n]*?)\)\.(?:write_text|write_bytes|touch|unlink)\s*\(/g)) add(match[1]);
  for (const match of code.matchAll(/\b(\w+)\.(?:write_text|write_bytes|touch|unlink)\s*\(/g)) add(match[1]);
  for (const match of code.matchAll(/\bopen\(\s*([^,\n]+),\s*(["'])(?:[wax][^"']*|r\+[^"']*)\2/g)) add(match[1]);
  for (const match of code.matchAll(/((?:pathlib\.)?Path\([^\n]+?\)|\b\w+)\.(?:rename|replace)\(\s*([^\n]+?)\s*\)/g)) {
    // str.replace and other non-Path methods do not move files.
    if (!match[1].includes("Path(") && !pathVariables.has(match[1])) continue;
    add(match[1]);
    add(match[2]);
  }
  return {targets, unknown};
}

function shellWrites(command, initialCwd = ROOT) {
  const targets = [];
  let unknown = false;
  const directories = new Map();
  const directory = (scope) => directories.get(scope) ?? (scope?.parent ? directory(scope.parent) : initialCwd);
  const add = (path, cwd) => {
    const source = sourcePath(path, cwd);
    if (source) targets.push(source);
  };
  for (const words of shellCommands(command)) {
    const cwd = directory(words.scope);
    let args = [];
    for (let index = 0; index < words.length; index++) {
      const redirect = words[index].match(/^(?:\d*|&)(?:>>?|>\|)(.*)$/);
      if (redirect) {
        const target = redirect[1] || words[++index] || "";
        if (!/^&\d+$/.test(target)) add(target, cwd);
      } else if (words[index] === "<<") {
        // The parser retains heredoc data, which the Python case analyzes below.
      } else args.push(words[index]);
    }
    // Shell environment assignments and common execution wrappers do not change
    // the destination semantics of the command they invoke.
    while (/^[A-Za-z_][A-Za-z_0-9]*=/.test(args[0] ?? "")) args.shift();
    while (["env", "command", "exec"].includes((args[0] ?? "").replace(/^.*\//, ""))) {
      const wrapper = args.shift().replace(/^.*\//, "");
      while (args.length && (args[0].startsWith("-") || /^[A-Za-z_][A-Za-z_0-9]*=/.test(args[0]))) {
        const option = args.shift();
        if (wrapper === "env" && ["-u", "--unset"].includes(option)) args.shift();
        if (option === "--") break;
      }
    }
    const name = (args[0] ?? "").replace(/^.*\//, "");
    if (/^python(?:3(?:\.\d+)?)?$/.test(name)) {
      while (/^-[uBIEsS]+$/.test(args[1] ?? "")) args.splice(1, 1);
    }
    if (name === "cd" && args[1]) {
      directories.set(words.scope, resolve(cwd, expandedPath(args[1], cwd)));
      continue;
    }
    if (["sed", "perl"].includes(name) && args.some((arg) => /^-[^-]*i|^--in-place(?:=|$)/.test(arg))) {
      let expression = false;
      for (let index = 1; index < args.length; index++) {
        const arg = args[index];
        if (["-e", "--expression", "-f", "--file"].includes(arg)) { index++; expression = true; continue; }
        if (/^-[ef].+|^--(?:expression|file)=/.test(arg)) { expression = true; continue; }
        if (arg.startsWith("-")) continue;
        if (!expression) { expression = true; continue; }
        add(arg, cwd);
      }
    } else if (["tee", "rm", "unlink", "touch", "truncate"].includes(name)) {
      for (const arg of args.slice(1).filter((arg) => !arg.startsWith("-"))) add(arg, cwd);
    } else if (["cp", "install", "mv"].includes(name)) {
      const operands = [];
      let targetDirectory;
      for (let index = 1; index < args.length; index++) {
        const arg = args[index];
        if (["-t", "--target-directory"].includes(arg)) { targetDirectory = args[++index]; continue; }
        if (arg.startsWith("--target-directory=")) { targetDirectory = arg.slice(19); continue; }
        if (!arg.startsWith("-")) operands.push(arg);
      }
      const destination = (targetDirectory ?? operands.at(-1)) && expandedPath(targetDirectory ?? operands.at(-1), cwd);
      const sources = targetDirectory === undefined ? operands.slice(0, -1) : operands;
      let isDirectory = targetDirectory !== undefined || destination?.endsWith("/");
      try { isDirectory ||= statSync(resolve(cwd, destination)).isDirectory(); } catch { /* new destination */ }
      if (destination) {
        if (isDirectory) for (const path of sources) add(resolve(cwd, destination, basename(path)), cwd);
        else add(destination, cwd);
      }
      if (name === "mv") for (const arg of sources) add(arg, cwd);
    } else if (/^python(?:3(?:\.\d+)?)?$/.test(name) && ["-", "-c"].includes(args[1])) {
      const inline = args[1] === "-c";
      const code = inline ? args[2] ?? "" : args.find((arg) => arg.startsWith("heredoc data:")) ?? "";
      const argv = inline ? ["-c", ...args.slice(3)] : args.slice(1);
      const writes = pythonWrites(code, argv);
      unknown ||= writes.unknown;
      for (const path of writes.targets) add(path, cwd);
    } else if (name === "apply_patch") {
      for (const path of toolPaths({patch:args.join("\n")})) add(path, cwd);
    }
  }
  return {targets, unknown};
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
        state.ended = true;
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
      const state = { active: false, ended: false, proposal: null, approved: null, ids: new Set() };
      try {
        const response = await client?.session?.messages?.({ path: { id } });
        for (const { info, parts = [] } of (response?.data ?? response) || []) {
          for (const part of parts) {
            if (part.type === "tool" && part.tool === "skill" && part.state?.status === "completed" &&
                part.state.input?.name === "i4h-workflow-profile") { state.active = true; state.ended = false; }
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
  const parents = new Map();
  async function restricted(id, ancestors = new Set()) {
    if (ancestors.has(id)) return true;
    ancestors.add(id);
    const state = await stateFor(id);
    if (state.active || state.ended) return state.active;
    if (!parents.has(id)) {
      try {
        const response = await client?.session?.get?.({path:{id}});
        parents.set(id, (response?.data ?? response)?.parentID ?? null);
      } catch {
        // A failed parent lookup cannot be used to shed an inherited restriction.
        state.active = true;
        return true;
      }
    }
    const parent = parents.get(id);
    if (parent && await restricted(parent, ancestors)) state.active = true;
    return state.active;
  }
  return {
    "chat.message": async (input, output) => {
      const state = await stateFor(input.sessionID);
      for (const part of output?.parts ?? []) if (part.type === "text" && !part.synthetic) user(state, part.text);
    },
    "experimental.text.complete": async (input, output) => {
      await restricted(input.sessionID);
      proposal(await stateFor(input.sessionID), output.text);
    },
    "tool.execute.after": async (input) => {
      if (input.tool === "skill" && input.args?.name === "i4h-workflow-profile") {
        const state = await stateFor(input.sessionID);
        state.active = true;
        state.ended = false;
      }
    },
    "tool.execute.before": async (input, output) => {
      const state = await stateFor(input.sessionID);
      if (!await restricted(input.sessionID)) return;
      const args = output?.args ?? {};
      let targets = WRITERS.has(input.tool) ? toolPaths(args).map((path) => sourcePath(path, args.workdir)).filter(Boolean) : [];
      if (input.tool === "bash") {
        const writes = shellWrites(args.command, args.workdir);
        if (writes.unknown) throw new Error("i4h profiling approval: inline write destination is unresolved; use literal paths or a file-edit tool.");
        targets = writes.targets;
      }
      if (!targets.length) return;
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
