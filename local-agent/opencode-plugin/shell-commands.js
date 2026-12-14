// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Recognize maintained entrypoints in ordinary shell calls, including quoted
// paths and compound commands. This is an omission guard, not a shell sandbox.
export function shellCommands(command, depth = 0) {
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
  if (depth < 8) {
    for (const words of [...commands]) {
      const shell = words.findIndex((word) => /(?:^|\/)(?:bash|sh|zsh)$/.test(word));
      if (shell < 0) continue;
      const flag = words.findIndex((word, index) => index > shell && /^-[a-z]*c[a-z]*$/.test(word));
      if (flag >= 0 && words[flag + 1]) commands.push(...shellCommands(words[flag + 1], depth + 1));
    }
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
