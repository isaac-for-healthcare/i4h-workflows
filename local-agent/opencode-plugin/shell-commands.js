// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Recognize maintained entrypoints in ordinary shell calls, including quoted
// paths and compound commands. This is an omission guard, not a shell sandbox.
// Find a substitution's closing delimiter without confusing quoted parentheses
// or a nested substitution with the end of the outer command.
function substitutionEnd(text, start, backtick = false) {
  let quote = "", depth = 1;
  for (let i = start; i < text.length; i++) {
    const ch = text[i];
    if (ch === "\\" && quote !== "'") { i++; continue; }
    if (backtick && ch === "`") return i;
    if (ch === "$" && text[i + 1] === "(" && quote !== "'") {
      i = substitutionEnd(text, i + 2);
    } else if (ch === "`" && quote !== "'") {
      i = substitutionEnd(text, i + 1, true);
    } else if (quote) {
      if (ch === quote) quote = "";
    } else if (ch === '"' || ch === "'") quote = ch;
    else if (!backtick && ch === "(") depth++;
    else if (!backtick && ch === ")" && --depth === 0) return i;
  }
  throw new Error("i4h execution guard: unterminated shell substitution; simplify the command and retry.");
}

export function shellCommands(command, depth = 0) {
  if (depth > 32) throw new Error("i4h execution guard: shell nesting is too deep; simplify the command and retry.");
  const commands = [];
  let words = [], word = "", quote = "", started = false;
  const endWord = () => {
    if (started) words.push(word);
    word = "";
    started = false;
  };
  const endCommand = () => {
    endWord();
    if (words.length) commands.push(words);
    words = [];
  };
  const text = String(command ?? "").replace(/\\\n/g, "");
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch === "\\" && quote !== "'") {
      word += text[++i] ?? "";
      started = true;
    } else if ((ch === "$" && text[i + 1] === "(" || ch === "`") && quote !== "'") {
      const backtick = ch === "`";
      const start = i + (backtick ? 1 : 2);
      const end = substitutionEnd(text, start, backtick);
      commands.push(...shellCommands(text.slice(start, end), depth + 1));
      word += backtick ? "``" : "$()";
      started = true;
      i = end;
    } else if (quote) {
      if (ch === quote) quote = "";
      else word += ch;
    } else if (ch === '"' || ch === "'") {
      quote = ch;
      started = true;
    } else if (/[;&|()\n]/.test(ch)) endCommand();
    else if (/\s/.test(ch)) endWord();
    else {
      word += ch;
      started = true;
    }
  }
  endCommand();
  for (const words of [...commands]) {
      const shell = words.findIndex((word) => /(?:^|\/)(?:bash|sh|zsh)$/.test(word));
      if (shell < 0) continue;
      const flag = words.findIndex((word, index) => index > shell && /^-[a-z]*c[a-z]*$/.test(word));
      if (flag >= 0 && words[flag + 1]) commands.push(...shellCommands(words[flag + 1], depth + 1));
  }
  return commands;
}

export const isPipeline = (command) => shellCommands(command).some((words) =>
  !isInspection(words) && words.some((word) => /(?:^|\/)scripts\/e2e\/run\.sh$/.test(word)));

// Only explicit readers are exempt from the source-mutation prerequisite.
// Redirections/substitutions remain conservative; inspect every compound part.
export function isInspection(words) {
  if (words.some((word) => /[<>`]|\$\(/.test(word))) return false;
  if (["cat", "head", "tail", "less", "rg", "grep", "wc"].includes(words[0])) return true;
  return words[0] === "git" && ["diff", "show", "log", "status", "blame"].includes(words[1]) &&
    !words.includes("--output") && !words.some((word) => word.startsWith("--output="));
}
