// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Recognize maintained entrypoints in ordinary shell calls, including quoted
// paths and compound commands. This is an omission guard, not a shell sandbox.
// Find a substitution's closing delimiter without confusing quoted parentheses
// or a nested substitution with the end of the outer command.
function substitutionEnd(text, start, backtick = false) {
  let quote = "", depth = 1;
  const heredocs = [];
  for (let i = start; i < text.length; i++) {
    const ch = text[i];
    if (ch === "\\" && quote !== "'") { i++; continue; }
    if (backtick && ch === "`") return i;
    if (!quote && ch === "#" && (i === start || /[\s;&|()]/.test(text[i - 1]))) {
      const newline = text.indexOf("\n", i);
      i = newline < 0 ? text.length : newline - 1;
      continue;
    }
    if (!quote && text.slice(i, i + 3) === "<<<") { i += 2; continue; }
    if (!quote && ch === "<" && text[i + 1] === "<" && text[i + 2] !== "<") {
      const doc = heredocAt(text, i);
      if (doc) { heredocs.push(doc); i += doc.length - 1; continue; }
    }
    if (!quote && ch === "\n" && heredocs.length) {
      let cursor = i + 1;
      for (const doc of heredocs.splice(0)) cursor = readHeredoc(text, cursor, doc).end;
      i = cursor - 1;
      continue;
    }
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

function heredocAt(text, index) {
  const match = text.slice(index).match(/^<<(-?)[ \t]*((?:'[^']*'|"(?:\\.|[^"\\])*"|\\.|[^\s;&|()<>'"\\])+)/);
  if (!match || text[index + 2] === "<") return null;
  const raw = match[2];
  return { length: match[0].length, delimiter: raw.replace(/["']/g, "").replace(/\\(.)/g, "$1"),
    quoted: /["'\\]/.test(raw), stripTabs: match[1] === "-" };
}

function readHeredoc(text, start, doc) {
  let cursor = start;
  while (cursor <= text.length) {
    const newline = text.indexOf("\n", cursor);
    const end = newline < 0 ? text.length : newline;
    const line = text.slice(cursor, end);
    if ((doc.stripTabs ? line.replace(/^\t+/, "") : line) === doc.delimiter)
      return { body: text.slice(start, cursor), end: newline < 0 ? text.length : newline + 1 };
    if (newline < 0) break;
    cursor = newline + 1;
  }
  throw new Error("i4h execution guard: unterminated heredoc; finish the delimiter and retry.");
}

// A heredoc body is shell data. Only an unquoted delimiter enables command
// substitutions; quotes *inside* that body do not disable its expansions.
function bodyCommands(body, depth) {
  const commands = [];
  for (let i = 0; i < body.length; i++) {
    if (body[i] === "\\") { i++; continue; }
    if (body[i] === "`" || body[i] === "$" && body[i + 1] === "(") {
      const backtick = body[i] === "`";
      const start = i + (backtick ? 1 : 2);
      const end = substitutionEnd(body, start, backtick);
      commands.push(...shellCommands(body.slice(start, end), depth + 1));
      i = end;
    }
  }
  return commands;
}

export function shellCommands(command, depth = 0) {
  if (depth > 32) throw new Error("i4h execution guard: shell nesting is too deep; simplify the command and retry.");
  const commands = [];
  const heredocs = [];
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
    } else if (!quote && ch === "#" && !started) {
      const newline = text.indexOf("\n", i);
      i = newline < 0 ? text.length : newline - 1;
    } else if (!quote && text.slice(i, i + 3) === "<<<") {
      endWord();
      words.push("<<<");
      i += 2;
    } else if (!quote && ch === "<" && text[i + 1] === "<" && text[i + 2] !== "<") {
      const doc = heredocAt(text, i);
      if (doc) {
        endWord();
        heredocs.push({ ...doc, owner: words });
        words.push("<<");
        i += doc.length - 1;
      } else { word += ch; started = true; }
    } else if (!quote && ch === "\n" && heredocs.length) {
      endCommand();
      let cursor = i + 1;
      for (const doc of heredocs.splice(0)) {
        const { body, end } = readHeredoc(text, cursor, doc);
        // Preserve source-path ownership checks on embedded Python/code,
        // while keeping the data opaque to entrypoint recognition.
        doc.owner.push(`heredoc data:\n${body}\n<heredoc-data>`);
        if (!doc.quoted) commands.push(...bodyCommands(body, depth));
        cursor = end;
      }
      i = cursor - 1;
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

export const isPipelineCommand = (words) =>
  !isInspection(words) && words.some((word) => /(?:^|\/)scripts\/e2e\/run\.sh$/.test(word));

export const isPipeline = (command) => shellCommands(command).some(isPipelineCommand);

// Only explicit readers are exempt from the source-mutation prerequisite.
// Redirections/substitutions remain conservative; inspect every compound part.
export function isInspection(words) {
  if (words.some((word) => /[<>`]|\$\(/.test(word))) return false;
  if (["cat", "head", "tail", "less", "rg", "grep", "wc"].includes(words[0])) return true;
  return words[0] === "git" && ["diff", "show", "log", "status", "blame"].includes(words[1]) &&
    !words.includes("--output") && !words.some((word) => word.startsWith("--output="));
}
