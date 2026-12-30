// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Recognize ordinary cleanup targets, not words quoted by readers or test selectors.
// Literal inline Python and simple path variables are covered; arbitrary interpreted
// code remains outside this omission guard's scope.
import { basename, dirname, resolve, sep } from "node:path";
import { spawnSync } from "node:child_process";

import { isPipelineCommand, shellCommands } from "./shell-commands.js";

const beneath = (path, root) => path === root || path.startsWith(root + sep);
const assignment = /^([A-Za-z_]\w*)=(.*)$/s;

function bracePatterns(pattern, depth = 0) {
  if (depth > 32) throw new Error("i4h execution guard: cleanup pattern is too broad; name the cleanup targets explicitly.");
  const match = pattern.match(/\{([^{}]+)\}/);
  if (!match) return [pattern];
  let choices = match[1].split(",");
  const range = match[1].match(/^(\d+)\.\.(\d+)$/);
  const letters = match[1].match(/^([a-zA-Z])\.\.([a-zA-Z])$/);
  if (range) {
    if (Math.abs(Number(range[2]) - Number(range[1])) >= 100)
      throw new Error("i4h execution guard: cleanup pattern is too broad; name the cleanup targets explicitly.");
    const start = Number(range[1]), end = Number(range[2]), step = start <= end ? 1 : -1;
    const width = /^0\d/.test(range[1]) || /^0\d/.test(range[2]) ? Math.max(range[1].length, range[2].length) : 0;
    choices = Array.from({length:Math.abs(end - start) + 1}, (_, i) => String(start + step * i).padStart(width,"0"));
  } else if (letters) {
    const start = letters[1].charCodeAt(0), end = letters[2].charCodeAt(0), step = start <= end ? 1 : -1;
    choices = Array.from({length:Math.abs(end - start) + 1}, (_, i) => String.fromCharCode(start + step * i));
  }
  if (choices.length === 1 && match[1].includes(".."))
    throw new Error("i4h execution guard: unsupported cleanup range; name the cleanup targets explicitly.");
  if (choices.length === 1) return [pattern];
  const values = choices.flatMap((choice) => bracePatterns(pattern.slice(0, match.index) + choice + pattern.slice(match.index + match[0].length), depth + 1));
  if (values.length > 1000) throw new Error("i4h execution guard: cleanup pattern is too broad; name the cleanup targets explicitly.");
  return values;
}

function globMatches(pattern) {
  // Use Bash's glob implementation without evaluating caller text as code.
  // An empty IFS retains spaces/newlines; argv supplies data, never shell source.
  // A minimal environment also prevents BASH_ENV or exported functions from running.
  const env = Object.fromEntries(Object.entries(process.env).filter(([key]) => key === "LANG" || key.startsWith("LC_")));
  const result = spawnSync("/bin/bash", ["--noprofile", "--norc", "-c",
    'shopt -s nullglob dotglob globstar; IFS=; matches=($1); builtin printf "%s\\0" "${matches[@]}"',
    "i4h-cleanup-glob", pattern], {env,encoding:"utf8",timeout:2000,maxBuffer:1024 * 1024});
  if (result.status !== 0 || result.error)
    throw new Error("i4h execution guard: cleanup glob could not be inspected; name the cleanup targets explicitly.");
  return result.stdout.split("\0").filter(Boolean);
}

function invocation(words) {
  let index = 0;
  while (assignment.test(words[index] ?? "")) index++;
  while (["env", "command", "exec", "sudo", "doas", "pkexec"].includes((words[index] ?? "").replace(/^.*\//, ""))) {
    index++;
    while (words[index]?.startsWith("-") || assignment.test(words[index] ?? "")) {
      const option = words[index++];
      if (["-u", "--unset", "--chdir", "-C"].includes(option)) index++;
    }
  }
  return words.slice(index);
}

function pythonTargets(code) {
  // Keep string contents opaque, so print("shutil.rmtree('runs/example')")
  // and commented examples are inspection rather than cleanup operations.
  const tokens = [];
  for (const match of code.matchAll(/#[^\n]*|("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|([A-Za-z_]\w*)|([^\s])/g)) {
    if (match[0].startsWith("#")) continue;
    tokens.push(match[1] ? {value:match[1].slice(match[1].startsWith('"""') || match[1].startsWith("'''") ? 3 : 1,
      match[1].startsWith('"""') || match[1].startsWith("'''") ? -3 : -1)} : {text:match[2] ?? match[3]});
  }
  const variables = new Map();
  const text = (index) => tokens[index]?.text;
  const value = (index) => tokens[index]?.value ?? variables.get(text(index));
  const targets = [];
  for (let i = 0; i < tokens.length; i++) {
    if (text(i + 1) === "=" && value(i + 2) !== undefined) variables.set(text(i), value(i + 2));
    if ((text(i) === "shutil" && text(i + 2) === "rmtree" || text(i) === "os" &&
        ["unlink", "remove", "rmdir", "rename", "replace"].includes(text(i + 2))) &&
        text(i + 1) === "." && text(i + 3) === "(") {
      if (value(i + 4) !== undefined) targets.push(value(i + 4));
      if (["rename", "replace"].includes(text(i + 2)) && text(i + 5) === "," && value(i + 6) !== undefined)
        targets.push(value(i + 6));
    }
    if (text(i) === "Path" && text(i + 1) === "(" && value(i + 2) !== undefined && text(i + 3) === ")" &&
        text(i + 4) === "." && ["unlink", "rmdir", "rename", "replace"].includes(text(i + 5)) && text(i + 6) === "(") {
      targets.push(value(i + 2));
      if (["rename", "replace"].includes(text(i + 5)) && value(i + 7) !== undefined) targets.push(value(i + 7));
    }
  }
  return targets;
}

export class RunEvidence {
  constructor() {
    this.roots = new Set([resolve(process.cwd(), "runs")]);
    this.variables = new Map();
    this.cwd = process.cwd();
  }

  expand(path, variables = this.variables) {
    return path.replace(/\$(?:\{([A-Za-z_]\w*)\}|([A-Za-z_]\w*))/g,
      (original, braced, plain) => variables.get(braced ?? plain) ?? process.env[braced ?? plain] ?? original);
  }

  contains(path, cwd = this.cwd) {
    const absolute = resolve(cwd, this.expand(path));
    return /(?:^|\/)runs(?:\/|$)/.test(absolute) || [...this.roots].some((root) => beneath(absolute, root));
  }

  affects(path, {cwd, variables, glob = false, recursive = false}) {
    const absolute = resolve(cwd, this.expand(path, variables));
    if (/(?:^|\/)runs(?:\/|$)/.test(absolute)) return true;
    if (glob) return bracePatterns(absolute).some((pattern) => globMatches(pattern)
      .some((target) => this.affects(target, {cwd,variables,recursive})));
    return [...this.roots].some((root) => beneath(absolute, root) || recursive && beneath(root, absolute));
  }

  record(output) {
    for (const [, path] of String(output ?? "").matchAll(/^\[e2e\] (?:run_dir|result)=(.+)$/gm)) {
      this.roots.add(resolve(this.cwd, basename(path) === "execution.json" ? dirname(path) : path));
    }
  }

  inspect(command, args = {}) {
    const parentState = {cwd:args.workdir ? resolve(args.workdir) : this.cwd,variables:new Map(this.variables)};
    const states = new Map();
    const stateFor = (scope) => {
      if (!scope?.parent) return parentState;
      if (!states.has(scope)) {
        const parent = stateFor(scope.parent);
        states.set(scope, {cwd:parent.cwd,variables:new Map(parent.variables)});
      }
      return states.get(scope);
    };
    for (const words of shellCommands(command)) {
      const state = stateFor(words.scope);
      const [program = "", ...argv] = invocation(words);
      const name = program.replace(/^.*\//, "");
      const assignments = name === "export" ? argv : words.slice(0, program ? words.indexOf(program) : words.length);
      for (const word of assignments) {
        const match = word.match(assignment);
        if (match) state.variables.set(match[1], this.expand(match[2], state.variables));
      }
      const folder = name === "cd" ? argv.find((word) => !/^-/.test(word)) : "";  // "cd -- scenes"
      if (folder) state.cwd = resolve(state.cwd, this.expand(folder, state.variables));
      if (isPipelineCommand(words)) {
        for (let i = 0; i < words.length; i++) {
          const path = words[i] === "--run-dir" ? words[i + 1] : words[i].startsWith("--run-dir=") ? words[i].slice(10) : null;
          if (path) this.roots.add(resolve(state.cwd, this.expand(path, state.variables)));
        }
      }
      let targets = [];
      if (["rm", "rmdir", "unlink", "mv"].includes(name)) {
        let positional = false;
        targets = argv.flatMap((word, index) => {
          if (word === "--") { positional = true; return []; }
          return positional || !word.startsWith("-") ?
            [{path:word,glob:words.globs?.[words.indexOf(program) + index + 1] ?? false}] : [];
        });
        for (const word of argv) {
          if (word.startsWith("--target-directory=")) targets.push({path:word.slice(19)});
        }
        const recursive = name === "mv" || name === "rm" && argv.some((word) => word === "--recursive" || /^-[^-]*[rR]/.test(word));
        if (targets.some((target) => this.affects(target.path, {...state,...target,recursive}))) return true;
      } else if (/^python(?:\d+(?:\.\d+)?)?$/.test(name)) {
        const code = argv.indexOf("-c");
        if (code >= 0) targets.push(...pythonTargets(argv[code + 1] ?? ""));
        for (const word of argv.filter((word) => word.startsWith("heredoc data:\n"))) {
          targets.push(...pythonTargets(word.slice("heredoc data:\n".length, -"\n<heredoc-data>".length)));
        }
        if (targets.some((path) => this.affects(path, {...state,recursive:true}))) return true;
      }
    }
    this.cwd = parentState.cwd;
    this.variables = parentState.variables;
    return false;
  }
}
