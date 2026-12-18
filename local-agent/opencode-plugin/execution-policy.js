// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// User grants come only from nonsynthetic user messages. This is an omission
// guard, not an OS sandbox against arbitrary code with the user's permissions.
import { existsSync, readFileSync } from "node:fs";
import { basename, resolve } from "node:path";

import { isPipeline, isPipelineCommand, shellCommands } from "./shell-commands.js";
import { RunEvidence } from "./run-evidence.js";

const STAGES = new Set(["mimic", "annotate", "replay", "visualize"]);
const PRIVILEGED = /(?:^|[\s;&|(`"'])\\?(?:[^\s;&|()"']*\/)?(?:sudo|doas|pkexec|su)(?=[\s;&|)"']|$)/;

// NVBug 7184853: visual-check evidence is written only by scripts/live_scene_edit.py (the record beside each capture,
// its ledger, the verify-bake report, the bridge's state). The agent may read it, never create or change it. Like the
// rest of this guard this covers ordinary commands, not arbitrary code; the helper checks the evidence itself too.
const CHECK_EVIDENCE = /\.vlcheck\.json\b|\bverify_bake\.json\b|\bvlcheck-ledger\.jsonl\b|\.run\/local-agent-bridge(?:\/|\b|$)/;
const READERS = new Set(["cat", "head", "tail", "less", "more", "grep", "rg", "jq", "ls", "stat", "wc", "file",
  "sha256sum", "md5sum", "diff", "test", "["]);
const FIND_WRITE_ACTIONS = /^-(?:delete|exec|execdir|ok|okdir|fprint|fprint0|fprintf|fls)$/;
// less writes its input to a log file with -o/-O (also attached, -ofile, or in a group, -SO file) or --log-file / --LOG-FILE.
const LESS_LOG_OPTIONS = /^(?:-[^-]*[oO]|--(?:log-file|LOG-FILE)\b)/;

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
  for (const words of shellCommands(command)) {
    if (redirectTargets(words).some((target) => CHECK_EVIDENCE.test(target))) return true;
    if (!words.some((word) => CHECK_EVIDENCE.test(word))) continue;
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

function resetTurn(state) {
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

export async function executionPolicy({ client } = {}) {
  const restoring = new Map();
  async function stateFor(id) {
    if (!restoring.has(id)) {
      restoring.set(id, (async () => {
        const state = { privileged: new Set(), skips: new Set(), results: new Set(), pipelineTurn: false,
          evidence: new RunEvidence() };
        try {
          const response = await client?.session?.messages?.({ path: { id } });
          for (const { info, parts = [] } of (response?.data ?? response) || []) {
            for (const part of parts) {
              if (info?.role === "user" && part.type === "text" && !part.synthetic) {
                resetTurn(state);
                grant(part.text ?? "", state);
              }
              if (part.type === "tool" && part.tool === "bash" && part.state?.status === "completed") {
                const command = part.state.input?.command;
                state.evidence.inspect(command ?? "", part.state.input ?? {});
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
      for (const part of output?.parts ?? []) {
        if (part.type === "text" && !part.synthetic) {
          resetTurn(state);
          grant(part.text ?? "", state);
        }
      }
    },
    "tool.execute.before": async (input, output) => {
      const state = await stateFor(input.sessionID);
      const args = output?.args ?? {};
      if (["edit", "write", "patch", "apply_patch", "multiedit"].includes(input.tool) && toolPaths(args).some((path) =>
        state.evidence.contains(path, args.workdir) &&
        (existsSync(resolve(args.workdir ?? state.evidence.cwd, path)) || basename(path) === "execution.json")))
        throw new Error("i4h execution guard: run artifacts are preserved; write a new run instead of changing execution evidence.");
      if (["edit", "write", "patch", "apply_patch", "multiedit"].includes(input.tool) && toolPaths(args).some((path) => CHECK_EVIDENCE.test(path)))
        throw new Error("i4h execution guard: visual-check evidence is written only by scripts/live_scene_edit.py " +
          "(capture-camera/capture-viewport --check, verify-bake --check); a hand-written record is not a check. " +
          "If no capture works, report that visual validation could not run.");
      if (input.tool !== "bash") return;
      const command = String(args.command ?? "");
      const normalized = command.replace(/\\\n/g, "");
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
      if (input.tool === "bash" && isPipeline(input.args?.command ?? "")) collect(output?.output, await stateFor(input.sessionID));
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
