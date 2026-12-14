// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Recognize ordinary cleanup targets, not words quoted by readers or test selectors.
// Literal inline Python and simple path variables are covered; arbitrary interpreted
// code remains outside this omission guard's scope.
import { basename, dirname, resolve, sep } from "node:path";

import { isPipelineCommand, shellCommands } from "./shell-commands.js";

const beneath = (path, root) => path === root || path.startsWith(root + sep);
const assignment = /^([A-Za-z_]\w*)=(.*)$/s;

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
    this.roots = new Set();
    this.variables = new Map();
    this.cwd = process.cwd();
  }

  expand(path) {
    return path.replace(/\$(?:\{([A-Za-z_]\w*)\}|([A-Za-z_]\w*))/g,
      (original, braced, plain) => this.variables.get(braced ?? plain) ?? process.env[braced ?? plain] ?? original);
  }

  contains(path, cwd = this.cwd) {
    const absolute = resolve(cwd, this.expand(path));
    return /(?:^|\/)runs(?:\/|$)/.test(absolute) || [...this.roots].some((root) => beneath(absolute, root));
  }

  record(output) {
    for (const [, path] of String(output ?? "").matchAll(/^\[e2e\] (?:run_dir|result)=(.+)$/gm)) {
      this.roots.add(resolve(this.cwd, basename(path) === "execution.json" ? dirname(path) : path));
    }
  }

  inspect(command, args = {}) {
    let cwd = args.workdir ? resolve(args.workdir) : this.cwd;
    for (const words of shellCommands(command)) {
      const [program = "", ...argv] = invocation(words);
      const name = program.replace(/^.*\//, "");
      const assignments = name === "export" ? argv : words.slice(0, program ? words.indexOf(program) : words.length);
      for (const word of assignments) {
        const match = word.match(assignment);
        if (match) this.variables.set(match[1], this.expand(match[2]));
      }
      if (name === "cd" && argv[0] && !argv[0].startsWith("-")) cwd = resolve(cwd, this.expand(argv[0]));
      if (isPipelineCommand(words)) {
        for (let i = 0; i < words.length; i++) {
          const path = words[i] === "--run-dir" ? words[i + 1] : words[i].startsWith("--run-dir=") ? words[i].slice(10) : null;
          if (path) this.roots.add(resolve(cwd, this.expand(path)));
        }
      }
      let targets = [];
      if (["rm", "rmdir", "unlink", "mv"].includes(name)) {
        let positional = false;
        targets = argv.filter((word) => {
          if (word === "--") { positional = true; return false; }
          return positional || !word.startsWith("-");
        });
        for (const word of argv) {
          if (word.startsWith("--target-directory=")) targets.push(word.slice(19));
        }
      } else if (/^python(?:\d+(?:\.\d+)?)?$/.test(name)) {
        const code = argv.indexOf("-c");
        if (code >= 0) targets.push(...pythonTargets(argv[code + 1] ?? ""));
        for (const word of argv.filter((word) => word.startsWith("heredoc data:\n"))) {
          targets.push(...pythonTargets(word.slice("heredoc data:\n".length, -"\n<heredoc-data>".length)));
        }
      }
      if (targets.some((path) => this.contains(path, cwd))) return true;
    }
    this.cwd = cwd;
    return false;
  }
}
