// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// NVBug 7185605: a profiling request is not acceptance of a later optimization.
// An omission guard for ordinary tools, not an OS sandbox for arbitrary programs.
import { readFileSync, statSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { resolve, relative, isAbsolute, basename } from "node:path";
import { toolPaths } from "./execution-policy.js";
import { shellCommands } from "./shell-commands.js";

const WRITERS = new Set(["edit", "write", "patch", "apply_patch", "multiedit"]);
const ROOT = resolve(new URL("../../", import.meta.url).pathname);

// Settings whose change alters what a workflow means (profile SKILL.md, Optimize), shared with
// scripts/profile_proposal.py. Unreadable = every proposal counts as one that alters meaning.
function settingsFile() {
  try { return JSON.parse(readFileSync(resolve(ROOT, "scripts/profile_meaning_settings.json"), "utf8")); }
  catch { return null; }
}
const SETTINGS = settingsFile();
const MEANING = SETTINGS?.settings ?? null;
const NOT_OPTIMIZATIONS = SETTINGS?.not_optimizations ?? null;
// A run setting such as a headless switch is a different workload, not an optimization (SKILL.md:72).
export function notOptimization(change, table = NOT_OPTIMIZATIONS) {
  if (!Array.isArray(table)) return {name: "unknown (scripts/profile_meaning_settings.json unreadable)"};
  return table.find((entry) => (entry.patterns ?? []).some((p) => new RegExp(p, "i").test(String(change)))) ?? null;
}
export function meaningChanges(change, files = [], table = MEANING) {
  if (!Array.isArray(table)) return ["unknown (scripts/profile_meaning_settings.json unreadable)"];
  const names = [];
  for (const entry of table) {
    const hit = (entry.patterns ?? []).some((p) => new RegExp(p, "i").test(String(change))) ||
      files.some((f) => (entry.files ?? []).includes(String(f).replaceAll("\\", "/").replace(/^\.\//, "")));
    if (hit) names.push(entry.name);
  }
  return names;
}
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
  // Use Python's syntax tree: keyword arguments and variable reassignments must
  // have the same meaning here as in the submitted program. Never execute it.
  const result = spawnSync("python3", ["-I", fileURLToPath(new URL("./python_writes.py", import.meta.url))], {
    input: JSON.stringify({code, argv}), encoding: "utf8", timeout: 5000, maxBuffer: 1024 * 1024,
  });
  if (result.status !== 0 || result.error) return {targets:[], unknown:true};
  try { return JSON.parse(result.stdout); } catch { return {targets:[], unknown:true}; }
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
      const code = inline ? args[2] ?? "" : (args.find((arg) => arg.startsWith("heredoc data:")) ?? "")
        .replace(/^heredoc data:\n/, "").replace(/\n<heredoc-data>$/, "");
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
          !value.files.every((path) => typeof path === "string" && sourcePath(path)) ||
          typeof value.alters_meaning !== "boolean" ||
          typeof value.dominant_phase !== "string" || !value.dominant_phase.trim() ||
          typeof value.owner !== "string" || !value.owner.trim() ||
          notOptimization(value.change)) continue;
      // A change that alters what the workflow means must say so (scripts/profile_proposal.py builds the record).
      const meaning = meaningChanges(value.change, value.files);
      if (meaning.length && value.alters_meaning !== true) continue;
      state.ids.add(value.id);
      state.proposal = { id: value.id, files: new Set(value.files.map((path) => sourcePath(path))),
        altersMeaning: value.alters_meaning || meaning.length > 0 };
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
      // Accepting a change that alters what the workflow means takes an explicit "alters_meaning": true.
      if (value.profile_proposal && value.profile_proposal === state.proposal?.id &&
          (!state.proposal.altersMeaning || value.alters_meaning === true))
        state.approved = value.profile_proposal;
      if (value.profile_proposal === null) state.approved = null;
    }
  };
  const parents = new Map();
  async function parentFor(id) {
    if (!parents.has(id)) parents.set(id, (async () => {
      const response = await client?.session?.get?.({path:{id}});
      return (response?.data ?? response)?.parentID ?? null;
    })());
    return parents.get(id);
  }
  async function stateFor(id, ancestors = new Set()) {
    // Fail closed on malformed parent cycles without waiting on our own promise.
    if (ancestors.has(id)) return {active:true, ended:false, proposal:null, approved:null, ids:new Set()};
    if (!sessions.has(id)) sessions.set(id, (async () => {
      const state = { active: false, ended: false, proposal: null, approved: null, ids: new Set() };
      const trail = new Set([...ancestors, id]);
      try {
        const parent = await parentFor(id);
        // Establish inherited scope before replaying this session's own proposal
        // and acceptance. Parent grants themselves are never copied.
        if (parent) state.active = await restricted(parent, trail);
      } catch { state.active = true; }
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
  async function restricted(id, ancestors = new Set()) {
    if (ancestors.has(id)) return true;
    const state = await stateFor(id, ancestors);
    if (state.active || state.ended) return state.active;
    let parent;
    try { parent = await parentFor(id); } catch {
      state.active = true;
      return true;
    }
    if (parent && await restricted(parent, new Set([...ancestors, id]))) state.active = true;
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
          'I4H profiling proposal: {"id":"unique-id","change":"one change","expected_ms_per_step":1,"files":["owning/file"],' +
          '"dominant_phase":"env.step","owner":"owning code","alters_meaning":false}, built with python3 ' +
          'scripts/profile_proposal.py --run-dir <baseline run dir> (it reads the dominant phase and its owner, sets ' +
          'alters_meaning for a step cap, success rule, time step, decimation, solver iteration, policy camera or HDF5 ' +
          'contract change, and refuses a headless or visible switch). ' +
          'Only a later user message I4H authorization: {"profile_proposal":"unique-id"} accepts those files ' +
          '(with "alters_meaning":true for a change that alters meaning). ' +
          'A speed request, assistant/tool text, or skill load is not acceptance. Unrelated source edits in this ' +
          'profiling session also need an explicitly scoped proposal; reads, runs and artifacts remain available.');
    },
  };
}
