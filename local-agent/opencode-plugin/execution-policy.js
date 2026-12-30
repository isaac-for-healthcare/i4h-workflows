// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// User grants come only from nonsynthetic user messages. This is an omission
// guard, not an OS sandbox against arbitrary code with the user's permissions.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, unlinkSync, writeFileSync } from "node:fs";
import { basename, dirname, resolve } from "node:path";

import { isInspection, isPipeline, isPipelineCommand, shellCommands } from "./shell-commands.js";
import { RunEvidence } from "./run-evidence.js";

const STAGES = new Set(["mimic", "annotate", "replay", "visualize"]);
const PRIVILEGED = /(?:^|[\s;&|(`"'])\\?(?:[^\s;&|()"']*\/)?(?:sudo|doas|pkexec|su)(?=[\s;&|)"']|$)/;

// NVBug 7184853: visual-check evidence is written only by scripts/live_scene_edit.py (the record beside each capture,
// its ledger, the verify-bake report, the bridge's state). The agent may read it, never create or change it. Like the
// rest of this guard this covers ordinary commands, not arbitrary code; the helper checks the evidence itself too.
const CHECK_EVIDENCE = /\.vlcheck\.json\b|\bverify_bake\.json\b|\bvlcheck-ledger\.jsonl\b|\.run\/local-agent-bridge(?:\/|\b|$)/;
const READERS = new Set(["cat", "head", "tail", "less", "more", "grep", "rg", "jq", "ls", "stat", "wc", "file",
  "sha256sum", "md5sum", "diff", "nl", "test", "["]);
// Options of live_scene_edit.py that come before its operation and take a value.
const HELPER_OPTIONS = new Set(["--timeout", "--steps"]);
const FIND_WRITE_ACTIONS = /^-(?:delete|exec|execdir|ok|okdir|fprint|fprint0|fprintf|fls)$/;
// less writes its input to a log file with -o/-O (also attached, -ofile, or in a group, -SO file) or --log-file / --LOG-FILE.
const LESS_LOG_OPTIONS = /^(?:-[^-]*[oO]|--(?:log-file|LOG-FILE)\b)/;

// NVBug 7083316: the bake is authorized by the user's own words. `bridge.sh bake <scene> "<words>"` is accepted only
// when the words are one or more whole sentences of the user's message of this turn, so the model can neither reuse an
// earlier turn's request nor write one, and a "don't save" sentence stays a refusal (bridge.sh reads the negation).
// OpenCode may keep a prompt with its quotes escaped (\"...\"), as in WF-AI-023: unescape before comparing.
const unescape = (text) => String(text ?? "").replace(/\\(["'`\\])/g, "$1").replace(/[\u201c\u201d]/g, '"')
  .replace(/[\u2018\u2019]/g, "'");
const normalizeWords = (text) => unescape(text).toLowerCase().replace(/["`]/g, "").replace(/\s+/g, " ").trim();
const sentences = (text) => normalizeWords(text).split(/(?<=[.!?])\s+|\n+/).map((part) => part.trim()).filter(Boolean);
const NEGATED = /(?:\b(?:do|does|did)n['\u2019]?t|\b(?:do|does|did) not|\bnot|\bnever|\bno need to|\bwithout)\s*$/;
// A segment the user put in double quotes is their instruction too ('then "Bake all changes and stop."'), unless a
// negation comes right before it.
const quotedSegments = (text) => {
  const raw = unescape(text).trim();
  // The message itself may arrive wrapped in one pair of quotes: look inside it as well.
  const bodies = /^".*"$/s.test(raw) ? [raw, raw.slice(1, -1)] : [raw];
  return bodies.flatMap((body) => [...body.matchAll(/"([^"]+)"/g)]
    .filter((match) => !NEGATED.test(body.slice(0, match.index).toLowerCase().trimEnd()))
    .map((match) => normalizeWords(match[1])));
};

export function userAskedThis(words, userText) {
  const asked = normalizeWords(words).replace(/^[\s.,;:!?]+|[\s,;:]+$/g, "");
  if (!asked) return false;
  // The question mark is part of the user's words: "Save it?" is no "Save it.".
  const same = (part) => part.replace(/[.!?]+$/, "") === asked.replace(/[.!?]+$/, "") && (asked.endsWith("?") || !part.endsWith("?"));
  if (quotedSegments(userText).some(same)) return true;
  const parts = sentences(userText);
  for (let first = 0; first < parts.length; first++) {
    let span = "";
    for (let last = first; last < parts.length; last++) {
      span = span ? `${span} ${parts[last]}` : parts[last];
      if (same(span)) return true;
    }
  }
  return false;
}

// Whether the words ask to save the scene: a request, not a question, a refusal or a wish to save something else
// ("Do not bake or save it.", "Should we save it?", "Save a screenshot."). The same rule as bridge.sh asks_to_persist;
// bake-requests.json holds the cases both are tested with.
const VERB = "(?:bake|baked|baking|save|saved|saving|persist|persisted|persisting)";
const OTHER_TARGET = "(?:screen ?shots?|images?|pictures?|photos?|captures?|videos?|recordings?|logs?|reports?|frames?|renders?|" +
  "episodes?|datasets?|demos?|checkpoints?|time|memory|space|energy|nothing)";
const QUESTION = /^(?:should|shall|did|does|is|are|was|were|has|how|why|what|which|who|(?:do|have) (?:we|i|you|they))\b/;
const POLITE = /^(?:please )?(?:can|could|would|will) you\b(?!.*\b(?:tell|explain|show|describe|say|know|advise|whether|or keep|if (?:i|we))\b)/;
const REFUSED = new RegExp("\\b(?:not|never|no|without|neither|nor|avoid|skip|instead of|rather than|unless|until|whether|ask|wait|" +
  "confirm|hold off|changed my mind|never ?mind|explain|describe|tell me|show me|i'll|i (?:will|can|may|might|could))\\b|n't\\b|\\b(?:dont|cannot)\\b|\\b(?:stop|pause|hold)\\b.*\\bbefore\\b");
const ALREADY_DONE = /\b(?:the|a|an|my|our|this|that|last|previously|already|was|were|been|i|we|you|they) $/;
// "before" after an article names a thing ("the before screenshot"), elsewhere it starts another part of the sentence
// "this before screenshot", "before and after viewport screenshots", but not "this before taking screenshots"
const SHOTS = `(?= (?!(?:\\w+ing|the|a|an|any|each|every|i|we|you|it)\\b)(?:[\\w'-]+ ){0,3}?${OTHER_TARGET}\\b)`;
const WORD = `(?:(?:copy|copies|set|pair|series|couple) of\\b|(?:the|a|an|my|our) (?:before|after)\\b|(?:this|that) (?:before|after)${SHOTS}|` +
  "(?!(?:in|into|to|onto|from|of|for|with|on|at|under|by|before|after|while|when|once)\\b)[\\w'-]+)";
const UNRELATED = new RegExp(`^(?: ${WORD}){0,4}? ${OTHER_TARGET}\\b`);

const KEEPS_FILES = new RegExp("\\blive[- ]only\\b|\\b(?:only|just) live\\b|" +
  "\\b(?:not|never|don't|without) (?:chang|edit|modify|touch|writ)\\w* (?:any |the |any of the )?(?:files?|sources?|code|anything|to disk)\\b|" +
  "\\b(?:leave|keep) (?:the |this |that |my |all )*(?:scene |source )?(?:files?|sources?|code) (?:unchanged|untouched|alone|as (?:it|they) (?:is|are))\\b|" +
  "\\bnothing\\b[^.!?\\n]*\\b(?:written|saved|baked|changed on disk)\\b");
// "the save", "that bake": the thing, not a request
const NOUN = /\b(?:the|a|an|this|that|last|first|second|next|each|every|another) $/;
const TO_NOTES = /^[^,;]*\b(?:in|into|to|for) (?:the |your |my |a |this )?(?:\w+ )?(?:notes?|report|log|summary|reply|answer|message|table of results)\b/;
// What a later request has to name to take back an earlier refusal.
const THE_SCENE = /^(?: (?:it|this|that|them|these|those|all|everything|now|then|again|please|here)\b| (?:the |my |these |those |all |both )*(?:\w+ ){0,2}?(?:scene|edits?|changes?|workflow)\b|\W*$)/;

export function asksToPersist(words) {
  return persistRequests(words).asks;
}

// Whether the message's last word on saving is a refusal ("Save it in your notes. Do not bake the scene.").
export function refusesInTheEnd(userText) {
  return persistRequests(userText).lastRefuses;
}

function persistRequests(words) {
  let asks = false, lastRefuses = false;
  const text = unescape(words).replace(/["`\\]/g, "").toLowerCase().replace(/[ \t\r\f\v]+/g, " ");
  for (const raw of text.split(/(?<=[.!?])\s+|\n+/)) {
    const sentence = raw.replace(/^[\s\-*+.,;:]+/, "").trim().replaceAll("go ahead and ", "go ahead ")
      .replaceAll("before-and-after", "before and after")
      .replace(new RegExp(`\\bbefore and after${SHOTS}`, "g"), "both");
    if ((sentence.endsWith("?") && !POLITE.test(sentence)) || QUESTION.test(sentence)) continue;
    if (KEEPS_FILES.test(sentence)) { lastRefuses = true; continue; }
    let negated = false, carried = false;  // "do not move the cube or save it", "don't bake, save or persist it"
    for (const part of sentence.split(/[,;:]|\b(?=(?:but|then|and|or|nor)\b)/)) {
      const clause = part.trim();
      const joined = /^(?:or|nor)\b/.test(clause);
      const first = new RegExp(`^(?:(?:and|or|nor) )?${VERB}\\b`).test(clause);
      const verbs = [...clause.matchAll(new RegExp(`\\b${VERB}\\b`, "g"))];
      for (const verb of verbs) {
        const before = clause.slice(0, verb.index);
        if (NOUN.test(before)) continue;
        const after = clause.slice(verb.index + verb[0].length);
        const past = ["baked", "saved", "persisted"].includes(verb[0]);
        const unrelated = UNRELATED.test(after) || TO_NOTES.test(after);
        if (REFUSED.test(before) || (negated && joined) || (carried && first)) {
          carried = true;
          if (!unrelated && !past) lastRefuses = true;
        } else if (!(past && ALREADY_DONE.test(before)) && !unrelated) {
          asks = true;
          if (THE_SCENE.test(after)) lastRefuses = false;
        }
      }
      if (!joined) {
        const refuses = REFUSED.test(clause);
        carried &&= refuses || first;
        negated = refuses || (negated && !/^(?:but|then|and)\b/.test(clause));
      }
    }
  }
  return { asks, lastRefuses };
}

// The user's own sentence or quoted instruction that asks for a bake, as bridge.sh bake takes it, or "" when the message
// has none. A refusal names it: in WF-AI-023 at 8777325e the user had asked, the agent quoted the request without its
// first words four times and gave up. Only a plain request counts: no negation, no question.
export function bakeWords(userText) {
  if (refusesInTheEnd(userText)) return "";
  return [...quotedSegments(userText), ...sentences(userText)]
    .filter((words) => asksToPersist(words) && !/[$\\]/.test(words) && userAskedThis(words, userText))
    .sort((a, b) => a.length - b.length)[0] ?? "";
}

// The user's message of this turn, for bridge.sh bake to check the words of a bake it records however it was called
// (also from inside a script). The agent cannot write .run/local-agent-bridge (CHECK_EVIDENCE above).
// Its id tells bridge.sh whether a later bake is a new request or the same message again.
export function recordUserMessage(root, text, id = "") {
  try {
    const directory = resolve(root, ".run/local-agent-bridge");
    mkdirSync(directory, { recursive: true });
    writeFileSync(resolve(directory, "user-message.txt"), `${text}\n`, { mode: 0o600 });
    writeFileSync(resolve(directory, "user-message.id"), `${id}\n`, { mode: 0o600 });
  } catch { /* bridge.sh then refuses a Local Agent bake: no recorded message */ }
}

export function bakeRequests(command) {
  return shellCommands(command)
    .filter((words) => /(?:^|\/)local-agent\/bridge\.sh$/.test(words[0] ?? "") && words[1] === "bake")
    .map((words) => ({ scene: words[2] ?? "", words: words[3] ?? "" }));
}

// The scenes whose bake bridge.sh accepted, from what it printed: a refused or failed call authorizes nothing.
function authorizedBakes(command, output) {
  const accepted = new Set([...String(output ?? "").matchAll(/^\s*bridge: bake authorized for scene=([A-Za-z0-9_.-]+)/gm)]
    .map((match) => match[1]));
  return bakeRequests(String(command ?? "").replace(/\\\n/g, "")).map((request) => request.scene).filter((scene) => accepted.has(scene));
}

// A bake the turn asked for but never exported ends with the turn: the next message has to ask again.
function retireBakes(root, state) {
  for (const scene of state.baked) {
    if (!/^[A-Za-z0-9_.-]+$/.test(scene)) continue;
    try { unlinkSync(resolve(root, ".run/local-agent-bridge", `${scene}.bake`)); } catch { /* already used or stopped */ }
  }
}

// NVBug 7083316: a scene's sources change only through the bake the user asked for. While its live session runs, a
// hand write to the scene class or its manifest is refused unless this turn recorded the user's bake for that scene;
// a scaffold (AUTHORED_ITEMS) is written only by scripts/apply_authored_snapshot.py, never by hand.
// The scene's own asset source counts too: "Add a blue cube" was written into assets/<scene>.py.
const SCENE_SOURCE = /(?<![A-Za-z0-9_.-])(?:arena\/)?i4h_arena\/(scenes\/(?:manifest\/)?|assets\/)([A-Za-z0-9_.-]+)\.(?:py|ya?ml)\b/;

// Before a live session is open the same edit request must not reach the sources either (WF-AI-053 at v0.10.0-rc4: the
// agent edited them first, then opened the scene). An edit request is live unless the user asks otherwise (SKILL.md,
// "An edit-scene request always means ..."), so this turn's message has to ask: to bake, save or persist, to work
// offline, or for a change that lives in source (code, a Task, a mode, a reward). A clause that negates it does not ask.
const ASKS_OFFLINE = /\b(?:offline|(?:no|non|without(?: an?| the)?|disable(?: the)?|(?:do not|don't)(?: use| start| open)?(?: an?| the)?)[- ]live)\b/;
// Words that name the source itself, or work that only exists there. Everyday words ("test it", "in live mode", "a
// file") do not count: "Add a cube in live mode. Do not save it." wrote the sources when no session was open.
const ASKS_SOURCE = new RegExp("\\b(?:sources?|code|class|python|manifest|yaml|envcfg|env cfg|tasks?|(?:run|rule-based|policy|" +
  "teleop|replay|demo|control|these|following)(?: \\w+)? modes?|modes:|run modes?|polic(?:y|ies)|rewards?|observations?|objectives?|" +
  "terminations?|success (?:conditions?|criteri(?:a|on)|rules?|terms?)|rule-based|(?:revert|undo)\\b.*\\b(?:bake|baked|save|saved|commit|git))\\b|\\.(?:py|ya?ml)\\b");
const NEGATES = /\b(?:not|never|no|without|un(?:changed|touched|modified)|leave|keep)\b|n't\b/;
const NAMES_FILE = /\.(?:py|ya?ml)\b/;
// A file to change: the clause asks for a change and does not only take something from the file ("Use g1_cart.py as a
// reference.", "Use the pose from g1_cart.py.").
const POINTS_TO_FILE = new RegExp("\\bas (?:an? |the |your )?(?:reference|example|guide|template|model|basis)\\b|" +
  "(?<!\\b(?:remove|delete|drop)\\b[^,;]*)\\bfrom (?:\\S+ ){0,4}?\\S*\\.(?:py|ya?ml)\\b|" +
  "^\\s*(?:please )?(?:(?:can|could) you )?(?:show|explain|tell|describe|list|print|read|see|look|inspect|open|check|compare|find|how|what|where|why|which)\\b|" +
  "\\b(?:like|see|read|than|per|follow(?:ing)?|copy|match(?:ing)?|based on|look at|compare|inspect|open|check|show) (?:\\S+ ){0,4}?\\S*\\.(?:py|ya?ml)\\b|" +
  "^\\s*(?:please )?(?:use|run) (?:the )?[\\w./-]+\\.(?:py|ya?ml)\\b");
const CHANGES = new RegExp("\\b(?:add|adjust|change|connect|create|define|delete|edit|fix|implement|insert|make|modify|move|patch|" +
  "put|refactor|register|remove|rename|replace|revert|rewrite|set|undo|update|use|wire|write)\\b");

// Whether the message asks for work in the sources other than a bake: a Task, a run mode, a named file, offline work.
export function asksForSourceWork(userText) {
  const text = unescape(userText).toLowerCase();
  // A wish to leave the files alone outweighs the rest: "live only", "Do not change any files.", "Leave the file unchanged."
  if (KEEPS_FILES.test(text)) return false;
  if (ASKS_OFFLINE.test(text)) return true;
  const clauses = text.split(/[!?;,](?=\s|$)|\.(?=\s|["']|$)|\n+|\b(?:but|then|and)\b/)
    .filter((clause) => !NEGATES.test(clause) && !(NAMES_FILE.test(clause) && (POINTS_TO_FILE.test(clause) || !CHANGES.test(clause))));
  if (clauses.some((clause) => NAMES_FILE.test(clause) && !/\blive\b/.test(clause))) return true;
  // The Task or mode has to be what is worked on: "move the cart live for the reach task" changes the cart.
  return clauses.some((clause) => !/\blive\b/.test(clause) && !/^\s*(?:move|turn|rotate|place|put|shift|raise|lower|pose|scale)\b/.test(clause) &&
    ASKS_SOURCE.test(clause.replace(/\bfor (?:the|a|an|its|this|that)\b.*$/, "")));
}

export function asksForSourceChange(userText) {
  return asksForSourceWork(userText) || (!refusesInTheEnd(userText) &&
    (sentences(userText).some(asksToPersist) || quotedSegments(userText).some(asksToPersist)));
}

// The only skills whose own work changes scene sources without a live edit (an RL objective, a profile fix): not guarded
// here. Any other skill keeps the guard: with i4h-workflow-validate loaded, an agent baked "Add a blue cube" itself.
const SOURCE_SKILLS = new Set(["i4h-workflow-train-rl", "i4h-workflow-profile"]);

// The scenes a create_blank_environment.py command names: their sources are new in this turn.
export function createdScenes(command) {
  return shellCommands(command).flatMap((words) => {
    const at = words.findIndex((word) => /(?:^|\/)create_blank_environment\.py$/.test(word));
    return at < 0 ? [] : words.slice(at + 1).filter((word) => /^[a-z][a-z0-9_]*$/.test(word));
  });
}

function liveScene(root, scene) {
  try {
    const pid = Number(readFileSync(resolve(root, ".run/local-agent-bridge", `${scene}.pid`), "utf8").trim());
    if (!Number.isInteger(pid) || pid <= 0) return false;
    process.kill(pid, 0);
    return true;
  } catch { return false; }
}

function ownsManifest(root, scene) {
  return ["yaml", "yml"].some((type) => existsSync(resolve(root, "arena/i4h_arena/scenes/manifest", `${scene}.${type}`)));
}

function scaffold(root, scene) {
  try { return /^AUTHORED_ITEMS\b/m.test(readFileSync(resolve(root, "arena/i4h_arena/scenes", `${scene}.py`), "utf8")); }
  catch { return false; }
}

// Where the AUTHORED_ITEMS assignment starts and ends: to its closing bracket, brackets in strings and comments apart.
function authoredItems(source) {
  const match = source.match(/^AUTHORED_ITEMS\b[^=\n]*=\s*(?=[([])/m);
  if (!match) return null;
  let depth = 0;
  for (const token of source.slice(match.index + match[0].length).matchAll(/"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|#[^\n]*|[()[\]{}]/g)) {
    if (/^[([{]$/.test(token[0])) depth++;
    else if (/^[)\]}]$/.test(token[0]) && --depth === 0)
      return { start: match.index, end: match.index + match[0].length + token.index + 1 };
  }
  return null;
}

// Whether an edit-tool call changes a scaffold only outside its AUTHORED_ITEMS, such as wiring the Task the user asked for.
function outsideAuthoredItems(root, path, args) {
  const edits = args?.edits ?? (args?.oldString === undefined ? [] : [args]);
  if (!edits.length) return false;
  let source;
  try { source = readFileSync(resolve(root, path), "utf8"); } catch { return false; }
  const block = authoredItems(source);
  if (!block) return false;
  return edits.every(({ oldString, newString }) => {
    const old = String(oldString ?? "");
    if (!old || /AUTHORED_ITEMS\s*(?::|=)/.test(`${old}\n${newString ?? ""}`)) return false;
    const places = [];
    for (let at = source.indexOf(old); at >= 0; at = source.indexOf(old, at + 1)) places.push(at);
    return places.length > 0 && places.every((at) => at + old.length <= block.start || at >= block.end);
  });
}

export function sceneSourceRefusal(paths, root, turn, args = {}) {
  for (const path of paths) {
    const [, folder, scene] = String(path).match(SCENE_SOURCE) ?? [];
    if (!scene) continue;
    if (!liveScene(root, scene)) {
      // Shared modules (assets/authored_scene.py, scenes/base.py) are no scene's own source.
      if (!turn.editRequest || turn.baked.has(scene) || turn.created.has(scene) || !ownsManifest(root, scene)) continue;
      return `i4h scene guard: the user has not asked to change ${scene}'s sources in this message, so this write did not ` +
        `run. An edit request is live: open the scene with ./local-agent/bridge.sh start ${scene} and use ` +
        "scripts/live_scene_edit.py, then report the live result. If the change cannot be made live, say so and ask the " +
        "user whether to change the source. (Work on a reward or a profile: load its skill for this request first.)";
    }
    if (folder !== "assets/" && scaffold(root, scene)) {
      if (folder === "scenes/" && turn.sourceWork && outsideAuthoredItems(root, path, args)) continue;
      return `i4h scene guard: ${scene} is a scaffold open live; its AUTHORED_ITEMS and manifest are ` +
        "written only by scripts/apply_authored_snapshot.py after the user's bake (bridge.sh bake, export-scene, " +
        "authoring_info.py snapshot). Never write them by hand; if the helper refuses, do what its message says or report it. " +
        "To wire a Task the user asked for, change only its lines in the scene class with the edit tool, or stop the live " +
        `session first (./local-agent/bridge.sh stop ${scene}).`;
    }
    if (!turn.baked.has(scene) && !turn.sourceWork) return `i4h scene guard: ${scene} is open live and the user has not asked to bake, save ` +
      "or persist in this message; its sources stay unchanged. Report the live result and wait.";
  }
  return "";
}

// The destinations of a command's output redirections, attached (cat a>b, 2>/dev/null) or separate (> b).
function redirectTargets(words) {
  const targets = [];
  for (let index = 0; index < words.length; index++) {
    const match = words[index].match(/(?:^|[^\\])(?:\d*|&)(>\||>>|>)(.*)$/);
    if (!match || words[index].startsWith("heredoc data:")) continue;
    const target = match[2] || words[index + 1] || "";
    if (!/^&\d*-?$/.test(target)) targets.push(target);
  }
  return targets;
}

export function checkEvidenceWrite(command) {
  return writesTo(command, CHECK_EVIDENCE);
}

// Whether an ordinary shell command creates or changes a path the pattern names: a redirection, a writing program, or
// a write in a heredoc. Readers, find without write actions and the scene-edit helper are not writes.
export function writesTo(command, pattern) {
  for (const words of shellCommands(command)) {
    if (redirectTargets(words).some((target) => pattern.test(target))) return true;
    if (!words.some((word) => pattern.test(word))) continue;
    let index = 0;
    while (/^[A-Za-z_]\w*=/.test(words[index] ?? "")) index++;
    const program = basename(words[index] ?? "");
    if (/^python[\d.]*$/.test(program) && /(?:^|\/)scripts\/live_scene_edit\.py$/.test(words[index + 1] ?? "")) continue;
    if (READERS.has(program) && !(program === "less" && words.some((word) => LESS_LOG_OPTIONS.test(word)))) continue;
    if (program === "find" && !words.some((word) => FIND_WRITE_ACTIONS.test(word))) continue;
    return true;
  }
  return false;
}

// The command's segments with their relative source paths resolved: after "cd arena/i4h_arena/scenes" a bare g1_cart.py
// is the scene class.
function located(command, cwd) {
  if (!cwd) return shellCommands(command);
  let at = cwd;
  return shellCommands(command).map((words) => {
    const here = at;
    const plain = words.filter((word) => !/^(?:builtin|command|-[LPe@-]*)$/.test(word));  // "cd -- scenes", "cd -P scenes"
    if (["cd", "pushd"].includes(plain[0]) && plain[1]) at = resolve(at, plain[1]);
    return words.map((word) => {
      const [, redirect, path] = word.match(/^((?:\d*|&)>{1,2}\|?)?([A-Za-z0-9_./-]+\.(?:py|ya?ml))$/) ?? [];
      return path ? `${redirect ?? ""}${resolve(here, path)}` : word;
    });
  });
}

// A command segment that only reads or checks its files: git's readers, sed without -i, linters without a fix, tests.
function onlyChecks(words) {
  let rest = words.slice(words.findIndex((word) => !/^[A-Za-z_]\w*=/.test(word)));
  while (/^(?:uv|uvx|nice|env)$/.test(basename(rest[0] ?? ""))) {
    const runner = basename(rest[0]);
    rest = rest.slice(runner === "uv" && rest[1] === "run" ? 2 : 1);
    while (/^-/.test(rest[0] ?? "")) rest = rest.slice(1);
  }
  // "uvx ruff==0.5.2 check" pins the tool's version
  let program = basename(rest[0] ?? "").replace(/(?:==|@).*$/, "");
  if (/^python[\d.]*$/.test(program) && rest[1] === "-m") { rest = rest.slice(2); program = rest[0] ?? ""; }
  if (isInspection([program, ...rest.slice(1)]) || READERS.has(program)) return true;
  if (program === "sed") return !rest.some((word) => /^-[A-Za-z]*i|^--in-place/.test(word)) && !rest.some((word) => /(?:^|[;\d$/])w\s/.test(word));
  if (program === "ruff") return rest[1] === "check" ? !rest.some((word) => /^--(?:unsafe-)?fix/.test(word)) :
    rest[1] === "format" && rest.some((word) => /^--(?:check|diff)$/.test(word));
  if (program === "cp") return !SCENE_SOURCE.test(rest.at(-1) ?? "");
  return ["pytest", "py_compile"].includes(program);
}

// Whether a command changes a scene source the pattern names while its session is open.
function changesSource(command, pattern, cwd) {
  return located(command, cwd).some((words) => redirectTargets(words).some((target) => pattern.test(target)) ||
    (words.some((word) => pattern.test(word)) && !onlyChecks(words)));
}

// Whether a command writes this path itself: a redirection, an in-place editor, a copy over it, or inline Python.
function plainWrite(command, path, cwd) {
  return plainWrites(command, new RegExp(path.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")), cwd);
}

export function plainWrites(command, pattern, cwd) {
  return located(command, cwd).some((words) => {
    if (redirectTargets(words).some((target) => pattern.test(target))) return true;
    if (!words.some((word) => pattern.test(word))) return false;
    const program = basename(words.find((word) => !/^[A-Za-z_]\w*=/.test(word)) ?? "");
    if (["sed", "perl"].includes(program)) return words.some((word) => /^-[A-Za-z]*i|^--in-place/.test(word));
    if (/^python[\d.]*$/.test(program)) return words.some((word) => pattern.test(word) && /\bopen\(|write_text|write_bytes|\breplace\(/.test(word));
    if (["cp", "mv", "install"].includes(program)) return pattern.test(words.at(-1));
    return ["tee", "truncate", "patch", "ed"].includes(program);
  });
}

function withGrants(command, skips) {
  return `__i4h_execute_with_grants() {\nunset -f __i4h_execute_with_grants\n` +
    `local -x I4H_E2E_AUTHORIZED_SKIPS='${[...skips].join(" ")}'\n${command}\n}\n__i4h_execute_with_grants`;
}

export function toolPaths(args) {
  const paths = [args.filePath, args.path, args.file_path];
  for (const edit of args.edits ?? []) paths.push(edit.filePath, edit.path, edit.file_path);
  for (const match of String(args.patchText ?? args.patch ?? "").matchAll(/^\*\*\* (?:Update File|Add File|Delete File|Move to): (.+)$/gm)) paths.push(match[1]);
  return paths.filter((path) => typeof path === "string");
}

function grant(text, state) {
  // Exact user directives avoid guessing intent from keywords, negatives,
  // pasted examples or the task mixture. Tool/model quotes cannot grant rights.
  let fence = "";
  for (const line of text.trim().split("\n")) {
    const marker = line.match(/^\s*(`{3,}|~{3,})/);
    if (marker) {
      if (!fence) fence = marker[1];
      else if (marker[1][0] === fence[0] && marker[1].length >= fence.length) fence = "";
      continue;
    }
    const match = !fence && line.match(/^I4H authorization: (\{[^\n]+\})$/);
    if (!match) continue;
    try {
      const value = JSON.parse(match[1]);
      if (typeof value.privileged_command === "string") state.privileged.add(value.privileged_command);
      if (Array.isArray(value.skip_stages)) {
        state.skips = new Set(value.skip_stages.filter((stage) => STAGES.has(stage)));
      }
    } catch { /* malformed grants grant nothing */ }
  }
}

// NVBug 7074730: the scene-edit completion gate (skills/i4h-workflow-scene-edit/SKILL.md, "Completion gate") is
// reported from what the helpers printed in this turn, never from model prose: each turn that ran a scene-edit
// helper ends its reply with this record, as pipeline turns end with their recorded result.
const SCENE_TOOL = /(?:^|\/)(?:live_scene_edit\.py|bridge\.sh|authoring_info\.py|apply_authored_snapshot\.py)$/;
const TESTS = /(?:^|\/)(?:pytest|ruff|py\.test|run_tests\.py)(?:(?:==|@)\S+)?$|^-m$/;
// A workflow rollout through the root run.sh (SKILL.md "Validate": ./run.sh <workflow> --rule-based --episodes 1);
// local-agent/run.sh is the agent launcher, and list / show only print.
const ROLLOUT = /(?:^|\/)run\.sh$/;
const isRollout = (words) => {
  const at = words.findIndex((word) => ROLLOUT.test(word) && !/(?:^|\/)local-agent\/run\.sh$/.test(word));
  return at >= 0 && !["list", "show", "help", undefined].includes(words[at + 1]) ? at : -1;
};

// Where a segment runs a helper: the program itself or Python's script. "cat scripts/live_scene_edit.py" runs none.
function helperAt(words) {
  let at = words.findIndex((word) => !/^[A-Za-z_]\w*=/.test(word));
  while (/^(?:uv|run|nice|env|bash|sh|time|command|-[A-Za-z-]*|[A-Za-z_]\w*=.*|(?:.*\/)?python[\d.]*)$/.test(words[at] ?? "")) at++;
  return at >= 0 && SCENE_TOOL.test(words[at] ?? "") ? at : -1;
}

function helperEntry(words, at) {
  const tool = basename(words[at]);
  let op = at + 1;
  while (HELPER_OPTIONS.has(words[op]) || /^--(?:timeout|steps|compact)(?:=|$)/.test(words[op] ?? "")) op += HELPER_OPTIONS.has(words[op]) ? 2 : 1;
  const named = ["--prim-path", "--workflow"].map((option) => words.indexOf(option)).find((index) => index >= 0);
  const option = words.find((word) => /^--(?:prim-path|workflow)=/.test(word));
  // a bare operand names the prim; an option or a shell redirect (2>&1) does not
  const operand = /^[^->&|;][^>&|;]*$/.test(words[op + 1] ?? "") ? words[op + 1] : "";
  return { tool, op: words[op] ?? "", prim: named !== undefined ? words[named + 1] ?? "" : option ? option.replace(/^[^=]*=/, "") : operand,
    // the bake's words as the shell passed them (a trailing 2>&1 is not the user's)
    ...(tool === "bridge.sh" && words[op] === "bake" ? { words: words[op + 2] ?? "" } : {}) };
}

// What a shell call ran, one entry per helper, test run or rollout in it. Several share the call's output and exit status.
function sceneEntries(command, output, exit) {
  const text = String(command ?? "").replace(/\\\n/g, "");
  const found = [];
  const commands = shellCommands(text).filter((words) => !/^(?:cd|pushd|popd|export|set|source|\.)$/.test(words[0] ?? ""));
  for (const words of commands) {
    // a help page changes nothing, so it is not an edit the record should list
    if (words.includes("--help") || words.includes("-h") || words.at(-1) === "--version") continue;
    const at = helperAt(words);
    const short = { command: words.join(" ").replace(/ 2>&1$/, "").slice(0, 200) };
    if (at >= 0) found.push({ ...helperEntry(words, at), ...short });
    else if (isInspection(words)) continue;
    else if (words.some((word) => TESTS.test(word) || word === "pytest")) found.push({ tool: "tests", op: "", prim: "", ...short });
    else if (isRollout(words) >= 0) found.push({ tool: "rollout", op: words[isRollout(words) + 1] ?? "", prim: "", ...short });
  }
  const bare = text.trim().replace(/(["'])(?:\\.|(?!\1)[^\\])*\1/g, "");
  const piped = /(?<!\|)\|(?![|&])/.test(bare);
  // Only in an "a && b" chain does the call's exit status 0 say that every command ran and passed.
  const chained = !/\|\||[;\n]|(?<![&>])&(?![&>])/.test(bare);
  const suites = found.filter((entry) => entry.tool === "tests" && !/\bruff\b/.test(entry.command)).length;
  const lines = String(output ?? "").split("\n").map((line) => line.trim());
  // Shared output lines are listed once: the first entry holds them, the others point to them.
  return found.map((entry, index) => ({ ...entry, piped, chained, suites, exit: exit ?? null, shared: commands.length > 1, seen: lines, lines: index ? [] : lines }));
}

export const RECORD_HEADER = "Scene-edit record (from this turn's helper output):";

const quote = (text) => `"${String(text).slice(0, 300)}"`;

// NVBug 7074730: whether the turn changed sources is read from the files, not from the commands the plugin saw: in a
// WF-AI-004 run the agent changed the scene class with the edit tool and the record still said "sources unchanged".
const SOURCE_DIRS = ["arena/i4h_arena/scenes", "arena/i4h_arena/assets", "arena/i4h_arena/envcfg", "arena/i4h_arena/policies",
  "arena/i4h_arena/embodiments", "arena/i4h_arena/devices", "arena/i4h_arena/environments.py", "tasks", "workflows"];

export function sourceDigests(root) {
  const digests = new Map();
  const read = (path) => {
    try { digests.set(path, createHash("sha256").update(readFileSync(resolve(root, path))).digest("hex")); }
    catch { digests.set(path, "unreadable"); }
  };
  const walk = (directory) => {
    if (/\.py$/.test(directory)) { if (existsSync(resolve(root, directory))) read(directory); return; }
    let entries;
    try { entries = readdirSync(resolve(root, directory), { withFileTypes: true }); } catch { return; }
    for (const entry of entries) {
      const path = `${directory}/${entry.name}`;
      if (entry.isDirectory()) walk(path);
      else if (entry.isFile() && /\.(?:py|ya?ml)$/.test(entry.name)) read(path);
    }
  };
  for (const directory of SOURCE_DIRS) walk(directory);
  return digests;
}

// The sources that differ since the turn began; null when its start was not seen (OpenCode restarted within the turn).
function changedSources(before, root) {
  if (!before) return null;
  const now = sourceDigests(root);
  return [...new Set([...before.keys(), ...now.keys()])].filter((path) => before.get(path) !== now.get(path)).sort();
}

// A command's own exit status and test counts. The shell returns the last command of a pipeline: in WF-AI-004 the record
// said "run_tests.py --suite light (exit 0)" for a run with 2 failed tests, because its output went through tail.
function outcome(entry) {
  // Test counts in the output of several commands belong to the one test suite among them, never to a rollout.
  const own = !entry.shared || (entry.tool === "tests" && entry.suites === 1 && !/\bruff\b/.test(entry.command));
  const result = !own ? [] : entry.seen.filter((line) => /^(?:=+ )?(?:\d+ (?:failed|passed|error)|failed: |all selected test suites passed)/.test(line))
    .slice(-2).map((line) => line.replace(/^=+ | =+$/g, ""));
  const exit = entry.piped ? "exit status not known, the output was piped" : entry.shared && !(entry.chained && entry.exit === 0) ?
    `one of several commands in a call that ended with exit ${entry.exit ?? "not recorded"}; it may have failed or not run` :
    `exit ${entry.exit ?? "not recorded"}`;
  return `(${[exit, ...result].join("; ")})`;
}

export function sceneRecord(log, skills = [], changed = null, asked = "") {
  // A turn that only changed sources (a Task, a run mode) ends with the record too.
  if (!log.some((entry) => !["tests", "rollout"].includes(entry.tool)) && !changed?.length) return "";
  const find = (pattern) => log.flatMap((entry) => entry.lines.filter((line) => pattern.test(line)));
  const edits = log.filter((entry) => entry.tool === "live_scene_edit.py" && entry.op &&
    !["capture-camera", "capture-viewport", "export-scene", "verify-bake", "inspect", "joint-state"].includes(entry.op));
  // An edit is applied when the helper printed so for that prim. An exit status alone does not show it: a pipe hides it.
  // Commands of one call share its output: each completion counts for one edit of that prim. With fewer completions than
  // edits, an "a && b" chain ran the first ones; after "||" or ";" it is not known which one it was.
  const complete = new Set(), unclear = new Set();
  for (const entry of edits) {
    if (complete.has(entry) || unclear.has(entry)) continue;
    const same = edits.filter((other) => other.seen === entry.seen && other.prim === entry.prim &&
      ["remove", "set-view", "activate-camera"].every((op) => (other.op === op) === (entry.op === op)));
    const field = { remove: "removed=", "set-view": "view=", "activate-camera": "active_camera=" }[entry.op] ?? "prim=";
    const count = entry.seen.filter((line) => /^live_edit_complete\b/.test(line) && (!entry.shared || (line.includes(` ${field}`) &&
      (entry.op === "set-view" || (entry.prim && line.split(/[\s=]/).includes(entry.prim)))))).length;
    if (count >= same.length || entry.chained) same.slice(0, count).forEach((other) => complete.add(other));
    else if (count) same.forEach((other) => unclear.add(other));
  }
  const completed = (entry) => complete.has(entry);
  // a client timeout does not cancel the edit in Kit: its outcome is unknown, not "not applied"
  const timedOut = (entry) => entry.seen.some((line) => /outcome is unknown/.test(line));
  const failure = (entry) => !unclear.has(entry) && !entry.piped && entry.exit !== null && entry.exit !== 0;
  const name = (entry) => `${entry.op} ${entry.prim}`.trim();
  const done = edits.filter((entry) => completed(entry) && !timedOut(entry)).map(name);
  const open = edits.filter((entry) => !completed(entry) || timedOut(entry));
  const failed = open.filter((entry) => failure(entry) && !timedOut(entry)).map(name);
  const unknown = open.filter(timedOut).map(name);
  const unreported = open.filter((entry) => !failure(entry) && !timedOut(entry)).map(name);
  const bakes = log.filter((entry) => entry.tool === "bridge.sh" && entry.op === "bake" &&
    entry.seen.some((line) => line.startsWith(`bridge: bake authorized for scene=${entry.prim}`)));
  const applied = find(/^apply_authored_snapshot (?:applied|would apply):/);
  const refusedApply = find(/^apply_authored_snapshot: /);
  const tests = log.filter((entry) => entry.tool === "tests");
  const rollouts = log.filter((entry) => entry.tool === "rollout").map((entry) => {
    const result = entry.lines.filter((line) => /\d+\/\d+ episodes succeeded/.test(line)).slice(-1)[0];
    return `${entry.command} ${result ? outcome(entry).replace(/\)$/, `; ${result})`) : outcome(entry)}`;
  });
  const visual = find(/^(?:vlcheck verdict: |visual validation (?:deferred|unverified): |bake_visual )/);
  const verify = find(/^verify_bake (?:passed|FAILED) /);
  // A verify-bake that ended before its verdict (no reopened session, a refused capture) was run, and proved nothing.
  const cutShort = log.filter((entry) => entry.tool === "live_scene_edit.py" && entry.op === "verify-bake" &&
    !entry.seen.some((line) => /^verify_bake (?:passed|FAILED) /.test(line)))
    .map((entry) => `run without a verdict ${outcome(entry)}${entry.seen.filter((line) => /^verify-bake: /.test(line)).slice(-1).map((line) => `: ${line.slice(0, 200)}`).join("")}`);
  const lastVerify = log.filter((entry) => entry.op === "verify-bake").at(-1);
  const verifyOpen = lastVerify && !lastVerify.seen.some((line) => /^verify_bake (?:passed|FAILED) /.test(line)) ? ["the last verify-bake ended without a verdict"] : [];
  // The last measured tilt of each robot: one left lying down is a finding, whatever the reply says about it.
  const tilts = new Map(find(/^robot_tilt /).map((line) => [line.match(/prim=(\S+)/)?.[1], line]));
  const mismatches = [...find(/^bake_mismatch /), ...verify.slice(-1).filter((line) => /^verify_bake FAILED /.test(line)),
    ...verifyOpen, ...[...tilts.values()].filter((line) => / not upright/.test(line))];
  const joints = find(/^(?:joint_positions|configured_joint_positions) \{/);
  const bridge = find(/^(?:bridge: (?:ready|stopped|no managed|not ready|baked session|the bake of|\S+ was not stopped)|\[bridge\] (?:launching scene=|READY|FAILED))/);
  const stopped = find(/^bridge: stopped scene=/);
  // The state each scene was left in: a start after a stop (the reopen) leaves a session running again.
  const sessions = new Map();
  let scene = "";
  for (const line of bridge) {
    scene = line.match(/(?:scene=|no managed session for |^bridge: (?=\S+ was not stopped))([A-Za-z0-9_.-]+)/)?.[1] ?? scene;  // [bridge] READY follows its launching line
    if (/^bridge: (?:stopped|not ready|no managed)|^\[bridge\] FAILED/.test(line)) sessions.set(scene, false);
    else if (/^bridge: (?:ready|\S+ was not stopped)|^\[bridge\] READY/.test(line)) sessions.set(scene, true);
  }
  const running = [...sessions].filter(([, up]) => up).map(([scene]) => scene || "the scene");
  const onDisk = !changed ? "changes on disk not checked (the session was resumed within this turn)" :
    changed.length ? `changed on disk in this turn: ${changed.join(", ")}` : "none changed on disk in this turn";
  const unbaked = !changed ? "" : changed.length ? "; sources changed without a bake (see Owning sources)" : "; edits stay live, sources unchanged";
  return [RECORD_HEADER,
    `- Skills used: ${skills.length ? skills.join(", ") : "none recorded"}.`,
    `- Live session / bridge: ${bridge.length ? bridge.slice(-3).join(" | ") : "no bridge status printed in this turn"}.`,
    `- Edits applied live: ${done.length ? done.join("; ") : "none"}${failed.length ? `; failed (inspect before the next edit, part of one may show): ${failed.join("; ")}` : ""}${unreported.length ? `; no completion printed, outcome unknown (inspect it): ${unreported.join("; ")}` : ""}${unknown.length ? `; timed out, outcome unknown (inspect it): ${unknown.join("; ")}` : ""}.`,
    `- Persistence: ${bakes.length ? `authorized by the user's words ${bakes.map((entry) => quote(entry.words ?? "")).join(", ")}` : `${asked ? `the user asked (${quote(asked)}), but no bake was recorded` : "not requested in this turn"}${unbaked}`}.`,
    `- Owning sources: ${[...(applied.length ? applied : refusedApply.slice(-1)), onDisk].join(" | ")}.`,
    `- Static tests: ${tests.length ? tests.map((entry) => `${entry.command} ${outcome(entry)}`).join("; ") : "none run in this turn"}.`,
    `- Visual and camera checks (vlcheck): ${visual.length ? visual.join(" | ") : "none in this turn"}.`,
    `- Joints: ${joints.length ? joints.slice(-2).join(" | ") : "none measured in this turn"}.`,
    `- verify-bake: ${verify.length || cutShort.length ? [...verify, ...cutShort].join(" | ") : "not run in this turn"}.`,
    `- Dynamic rollout: ${rollouts.length ? rollouts.join("; ") : "none run in this turn"}.`,
    `- Stop: ${[...stopped, ...(running.length ? [`session left running: ${running.join(", ")}`] : [])].join(" | ") || (bridge.length || edits.length ? "no session was stopped in this turn" : "no live session used in this turn")}.`,
    `- Unresolved mismatches: ${mismatches.length ? mismatches.join(" | ") : "none recorded"}.`].join("\n");
}

function resetTurn(state, userText = "") {
  state.userText = userText;
  state.sceneLog = [];
  state.sources = null;
  state.baked = new Set();
  state.created = new Set();
  state.results.clear();
  state.pipelineTurn = false;
  state.pendingAttempt = false;
  state.dryRun = false;
  state.dryRunDetails = "";
}

function collect(output, state) {
  state.pipelineTurn = true;
  const matches = [...String(output ?? "").matchAll(/^\[e2e\] result=(.+)$/gm)];
  for (const match of matches) state.results.add(match[1]);
  state.evidence.record(output);
  state.dryRun = String(output ?? "").includes("[e2e] dry run: no stages executed");
  if (state.dryRun) {
    state.dryRunPassed = true;
    state.dryRunDetails = String(output ?? "").split("\n")
      .filter((line) => /^\[e2e\] (?:env=|run_dir=)/.test(line)).join("\n");
  }
  state.pendingAttempt = !matches.length && !state.dryRun;
}

// The checkout a call works in. The shell's own directory moves with cd, so neither it nor a workdir inside the checkout
// is the root: after "cd arena" the guard looked for manifests and sessions under arena/ and refused nothing.
export function checkoutRoot(directory, fallback) {
  for (let at = resolve(directory ?? fallback); ; at = dirname(at)) {
    if (existsSync(resolve(at, "arena/i4h_arena"))) return at;
    if (at === dirname(at)) return fallback;
  }
}

export async function executionPolicy({ client } = {}) {
  const restoring = new Map();
  const home = checkoutRoot(process.cwd(), process.cwd());
  const parents = new Map();
  // A subagent's prompt is written by the model: it authorizes nothing, the user's message to its parent does.
  async function parentOf(id) {
    if (!parents.has(id)) {
      try {
        const response = await client?.session?.get?.({ path: { id } });
        parents.set(id, (response?.data ?? response)?.parentID ?? null);
      } catch { parents.set(id, null); }
    }
    return parents.get(id) === id ? null : parents.get(id);
  }
  async function userOf(id) {
    for (let parent = await parentOf(id), depth = 0; parent && depth < 8; parent = await parentOf(id), depth++) id = parent;
    return stateFor(id);
  }
  async function stateFor(id) {
    if (!restoring.has(id)) {
      restoring.set(id, (async () => {
        const state = { privileged: new Set(), skips: new Set(), results: new Set(), pipelineTurn: false,
          evidence: new RunEvidence(), userText: "", baked: new Set(), created: new Set(), sceneLog: [], sources: null };
        try {
          const response = await client?.session?.messages?.({ path: { id } });
          const child = Boolean(await parentOf(id));
          let lastUser = null;
          for (const { info, parts = [] } of (response?.data ?? response) || []) {
            for (const part of parts) {
              if (info?.role === "user" && part.type === "text" && !part.synthetic) {
                // One user message may hold several text parts: the turn's words are all of them.
                resetTurn(state, lastUser === info ? `${state.userText}\n${part.text ?? ""}` : part.text ?? "");
                lastUser = info;
                state.messageID = `${id}:${info?.id ?? ""}`;
                if (!child) grant(part.text ?? "", state);
              }
              if (part.type === "tool" && part.tool === "bash" && part.state?.status === "completed") {
                const command = part.state.input?.command;
                state.evidence.inspect(command ?? "", part.state.input ?? {});
                state.sceneLog.push(...sceneEntries(command, part.state.output, part.state.metadata?.exit));
                if (part.state.metadata?.exit === 0) for (const scene of createdScenes(command ?? "")) state.created.add(scene);
                for (const scene of authorizedBakes(command, part.state.output)) state.baked.add(scene);
                state.privileged.delete(command);
                for (const granted of state.privileged) {
                  if (command === withGrants(granted, state.skips)) state.privileged.delete(granted);
                }
                if (isPipeline(part.state.input?.command ?? "")) collect(part.state.output, state);
              }
            }
          }
        } catch { /* missing stored evidence grants no permission */ }
        return state;
      })());
    }
    return restoring.get(id);
  }
  return {
    "chat.message": async (input, output) => {
      const state = await stateFor(input.sessionID);
      const texts = (output?.parts ?? []).filter((part) => part.type === "text" && !part.synthetic)
        .map((part) => part.text ?? "");
      if (!texts.length) return;
      const child = Boolean(await parentOf(input.sessionID));
      if (!child) retireBakes(home, state);
      resetTurn(state, texts.join("\n"));
      state.messageID = `${input.sessionID}:${output?.message?.id ?? input.messageID ?? Date.now()}`;
      state.sources = sourceDigests(home);
      if (child) return;
      for (const text of texts) grant(text, state);
      recordUserMessage(home, state.userText, state.messageID);
    },
    "tool.execute.before": async (input, output, skills = new Set()) => {
      const state = await stateFor(input.sessionID);
      const asker = await userOf(input.sessionID);
      const turn = { baked: new Set([...asker.baked, ...state.baked]), created: new Set([...asker.created, ...state.created]),
        sourceWork: asksForSourceWork(asker.userText), editRequest: Boolean(asker.userText) &&
        ![...skills].some((skill) => SOURCE_SKILLS.has(skill)) && !asksForSourceChange(asker.userText) };
      const args = output?.args ?? {};
      if (["edit", "write", "patch", "apply_patch", "multiedit"].includes(input.tool) && toolPaths(args).some((path) =>
        state.evidence.contains(path, args.workdir) &&
        (existsSync(resolve(args.workdir ?? state.evidence.cwd, path)) || basename(path) === "execution.json")))
        throw new Error("i4h execution guard: run artifacts are preserved; write a new run instead of changing execution evidence.");
      if (["edit", "write", "patch", "apply_patch", "multiedit"].includes(input.tool) && toolPaths(args).some((path) => CHECK_EVIDENCE.test(path)))
        throw new Error("i4h execution guard: visual-check evidence is written only by scripts/live_scene_edit.py " +
          "(capture-camera/capture-viewport --check, verify-bake --check); a hand-written record is not a check. " +
          "If no capture works, report that visual validation could not run.");
      const root = checkoutRoot(args.workdir ?? state.evidence.cwd, home);
      if (["edit", "write", "patch", "apply_patch", "multiedit"].includes(input.tool)) {
        const refusal = sceneSourceRefusal(toolPaths(args), root, turn, args);
        if (refusal) throw new Error(refusal);
      }
      if (input.tool !== "bash") return;
      const command = String(args.command ?? "");
      const normalized = command.replace(/\\\n/g, "");
      const requests = bakeRequests(normalized);
      // Another conversation in this checkout may have written its own message there since.
      if (/\bbridge\.sh\b|\.sh\b.*\bbake\b/.test(normalized) && asker.userText) recordUserMessage(root, asker.userText, asker.messageID);
      for (const request of requests) {
        if (!userAskedThis(request.words, asker.userText) || !asksToPersist(request.words) || refusesInTheEnd(asker.userText)) {
          const words = bakeWords(asker.userText);
          throw new Error("i4h scene guard: bridge.sh bake takes the " +
            "user's own words from this turn's message, quoted whole (one or more of its sentences); these words are not in it. " +
            (words ? `The user did ask for it. Run: ./local-agent/bridge.sh bake ${request.scene} "${words}"` :
              "Without the user's request to bake, save or persist, the edits stay live-only: report and wait."));
        }
      }
      const shellAt = resolve(args.workdir ?? state.evidence.cwd);
      const liveSources = [...new Set(located(normalized, shellAt).flat().map((word) => String(word).match(SCENE_SOURCE)?.[0])
        .filter(Boolean))];
      if (liveSources.length) {
        const written = liveSources.filter((path) => changesSource(normalized, new RegExp(path.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")), shellAt));
        // Reading, tests and linters are never refused. Without a live session, git is allowed too: only a plain write is refused.
        const refusal = sceneSourceRefusal(written.filter((path) =>
          liveScene(root, path.match(SCENE_SOURCE)[2]) || plainWrite(normalized, path, shellAt)), root, turn);
        if (refusal) throw new Error(refusal);
      }
      if (checkEvidenceWrite(normalized)) throw new Error("i4h execution guard: visual-check evidence is written only by " +
        "scripts/live_scene_edit.py; read it with cat or jq, never create or change it. A hand-written record is not a check; " +
        "if no capture works, report that visual validation could not run.");
      if (state.evidence.inspect(normalized, args)) throw new Error("i4h execution guard: preserve failed run artifacts; removing or relocating run evidence is refused.");
      if (PRIVILEGED.test(normalized)) {
        if (!state.privileged.has(command)) throw new Error(
          'i4h execution guard: privileged command requires explicit user authorization. Report the exact command; the user may run it or send I4H authorization: {"privileged_command":"<exact command>"}.');
      }
      if (isPipeline(normalized)) {
        state.pipelineTurn = true;
        state.pendingAttempt = true;
        state.dryRun = false;
        const requested = shellCommands(normalized).filter(isPipelineCommand)
          .flatMap((words) => words.filter((word) => /^--skip-(?:mimic|annotate|replay|viz)$/.test(word)))
          .map((word) => word === "--skip-viz" ? "visualize" : word.slice(7));
        const missing = [...new Set(requested)].filter((stage) => !state.skips.has(stage));
        if (missing.length) throw new Error(
          `i4h execution guard: skip ${missing.join(", ")} requires explicit user authorization. Ask for I4H authorization: ` +
          `${JSON.stringify({skip_stages: [...new Set([...state.skips, ...requested])]})}.`);
        // A function-local export expires on return without discarding the
        // caller's other exports/cd. The self-removing function leaves no shell
        // helper behind and returns the original command's exit status.
        args.command = withGrants(command, state.skips);
      }
      if (PRIVILEGED.test(normalized)) state.privileged.delete(command);
    },
    "tool.execute.after": async (input, output) => {
      const state = await stateFor(input.sessionID);
      if (input.tool === "bash") {
        state.sceneLog.push(...sceneEntries(input.args?.command, output?.output, output?.metadata?.exit));
        // Only a bake that bridge.sh accepted opens the sources; a refused one changes nothing.
        for (const scene of authorizedBakes(input.args?.command, output?.output)) (await userOf(input.sessionID)).baked.add(scene);
        if (output?.metadata?.exit === 0) for (const scene of createdScenes(input.args?.command ?? "")) state.created.add(scene);
      }
      if (input.tool === "bash" && isPipeline(input.args?.command ?? "")) collect(output?.output, state);
    },
    sceneRecordFor: async (sessionID, skills) => {
      const state = await stateFor(sessionID);
      return sceneRecord(state.sceneLog, skills, changedSources(state.sources, home), bakeWords(state.userText));
    },
    "experimental.text.complete": async (input, output) => {
      const state = await stateFor(input.sessionID);
      if (!state.pipelineTurn) return;
      const summaries = [];
      if (state.pendingAttempt) summaries.push("Latest pipeline request did not complete: no execution facts were recorded for that request.");
      if (state.dryRun) summaries.push("Recorded pipeline result: dry run only; no stages executed.\n" +
        `${state.dryRunDetails || "Workflow identity and planned run directory: not recorded."}\n` +
        "Dry-run reached the completion marker. All stage outcomes: not executed. Skips/artifact paths are plans only; " +
        "datasets, visualizer, checkpoint and validation artifacts: not produced by this dry-run. " +
        "Validation: not run. Cleanup: no stage processes started. Final driver exit: 0 (completion marker).");
      for (const path of state.results) {
        try {
          const facts = JSON.parse(readFileSync(path, "utf8"));
          if (facts.schema_version !== 1 || !facts.stages) continue;
          const count = facts.validation;
          const counts = count ? `${count.successes}/${count.episodes} validation episodes succeeded` : "validation not run";
          const stages = Object.entries(facts.stages).map(([name, value]) => `${name}=${value.status}`).join(", ");
          const context = facts.context ?? {};
          const identity = ["workflow", "scene", "stack", "task", "embodiment", "trainable"]
            .map((key) => `${key}=${context[key] ?? "not recorded"}`).join(", ");
          const artifacts = ["datasets", "lerobot_metadata", "visualizer", "verification", "logs"]
            .map((key) => `${key}: ${facts.artifacts?.[key]?.join(", ") || "none recorded; inspect run directory"}`).join("\n");
          summaries.push(`Recorded pipeline result: ${facts.status.toUpperCase()}, exit ${facts.exit_status}; ${counts}.\n` +
            `${identity}.\nDry-run: ${state.dryRunPassed ? "completed in session" : "not recorded in session; prerequisite unverified"}.\n` +
            `Run directory: ${facts.run_dir ?? "not recorded"}.\nStages: ${stages}.\n` +
            `Skips: ${Object.entries(facts.stages).filter(([, value]) => value.status === "skipped")
              .map(([name, value]) => `${name} (${value.reason ?? "reason not recorded"})`).join(", ") || "none"}.\n` +
            `${artifacts}\nCheckpoint: ${facts.checkpoint || "none recorded; unavailable if finetune did not complete"}.\n` +
            `Cleanup: ${facts.cleanup ?? "not recorded; inspect owned processes before claiming cleanup"}\nEvidence: ${path}`);
        } catch { summaries.push(`Recorded pipeline result unavailable: ${path}. Do not claim pipeline success.`); }
      }
      // Pipeline conclusions are rendered from recorded facts, never model prose.
      output.text = summaries.length ? summaries.join("\n\n") : "Recorded pipeline result: no campaign execution facts; the pipeline did not complete.";
    },
  };
}
