// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// node --test local-agent/opencode-plugin/skill-gate.test.mjs (tests/test_local_agent_skill_gate.py runs it).
// NVBug 7184853: Local Agent sessions ran shell commands, reads and edits without one skill call.

import assert from "node:assert/strict";
import { test } from "node:test";

import { I4hSkillGate } from "./skill-gate.js";

const client = (parents = {}, stored = {}) => ({
  session: {
    get: async ({ path }) => ({ data: { id: path.id, parentID: parents[path.id] } }),
    messages: async ({ path }) => ({ data: stored[path.id] ?? [] }),
  },
});

async function gate(parents, stored) {
  delete process.env.I4H_AGENT_SKILL_GATE;
  return I4hSkillGate({ client: client(parents, stored) });
}

// Stored messages as the OpenCode server returns them: {info, parts}.
// OpenCode 1.19.3 gives a user message a summary object ({diffs: []}); only a compaction summary has true.
const user = (text, extra = []) => ({
  info: { role: "user", summary: { diffs: [] } },
  parts: [{ type: "text", text }, ...extra],
});
const toolCall = (tool, status = "completed", input = tool === "skill" ? { name: "i4h-workflow-scene-edit" } : {}) => ({
  info: { role: "assistant" },
  parts: [{ type: "tool", tool, state: { status, input } }],
});
const summary = { info: { role: "assistant", summary: true }, parts: [{ type: "text", text: "Summary." }] };

const call = (hooks, tool, sessionID = "ses_a") =>
  hooks["tool.execute.before"]({ tool, sessionID, callID: "c" }, { args: {} });

// A skill call that ran: OpenCode calls tool.execute.after only when the tool returned.
async function load(hooks, sessionID = "ses_a", name = "i4h-workflow-scene-edit") {
  await call(hooks, "skill", sessionID);
  await hooks["tool.execute.after"](
    { tool: "skill", sessionID, callID: "c", args: { name } },
    { title: `Loaded skill: ${name}`, output: `<skill_content name="${name}">`, metadata: { name } },
  );
}

const say = (hooks, text, sessionID = "ses_a") =>
  hooks["chat.message"]({ sessionID }, { message: {}, parts: [{ type: "text", text }] });

test("a shell, file or subagent call before any skill load is refused and names the skills", async () => {
  const hooks = await gate();
  for (const tool of ["bash", "read", "edit", "write", "grep", "glob", "list", "task"]) {
    await assert.rejects(call(hooks, tool), (error) => {
      assert.match(error.message, new RegExp(`this ${tool} call did not run`));
      assert.match(error.message, /Edit a Scene, camera, task contract, or success rule: i4h-workflow-scene-edit/);
      assert.match(error.message, /Validate a policy or rule-based rollout: i4h-workflow-validate/);
      assert.match(error.message, /Profile step time .*: i4h-workflow-profile/);
      assert.match(error.message, /If no row matches, load i4h-workflow\./);
      return true;
    });
  }
});

test("tools that touch nothing in the checkout are not gated", async () => {
  const hooks = await gate();
  await call(hooks, "webfetch");
  await call(hooks, "todowrite");
});

test("a skill load opens the gate for the rest of the session, across prompts", async () => {
  const hooks = await gate();
  await say(hooks, "Add a blue cube to the table");
  await load(hooks);
  await call(hooks, "bash");
  await say(hooks, "Now move it 10 cm to the left");
  await call(hooks, "bash");
  await call(hooks, "edit");
});

test("a --continue run, a new process, finds the skill an earlier run of the session loaded", async () => {
  const hooks = await gate({}, { ses_a: [user("Add a cube"), toolCall("skill"), toolCall("bash"), user("Now move it")] });
  await say(hooks, "Now move it");
  await call(hooks, "bash");
});

test("a skill call that threw, such as a wrong skill name, does not open the gate", async () => {
  const hooks = await gate();
  // OpenCode ran tool.execute.before, then the skill tool threw "Skill not found", so no after hook.
  await call(hooks, "skill");
  await assert.rejects(call(hooks, "bash"), /did not run/);
  await load(hooks);
  await call(hooks, "bash");
});

test("a skill outside the repository does not open the gate", async () => {
  const hooks = await gate();
  // OpenCode also lists the user's own skills, such as customize-opencode.
  await load(hooks, "ses_a", "customize-opencode");
  await assert.rejects(call(hooks, "bash"), (error) => {
    assert.match(error.message, /The skill "customize-opencode" is not one of this repository's skills/);
    assert.match(error.message, /this bash call did not run/);
    return true;
  });
  await load(hooks, "ses_a", "i4h-workflow");
  await call(hooks, "bash");
  // Nor does one stored by an earlier process of the session.
  const stored = await gate({}, { ses_a: [user("Add a cube"), toolCall("skill", "completed", { name: "customize-opencode" })] });
  await assert.rejects(call(stored, "bash"), /did not run/);
});

test("parallel calls of a --continue turn share the stored-session lookup", async () => {
  delete process.env.I4H_AGENT_SKILL_GATE;
  let lookups = 0;
  const slow = {
    session: {
      get: async ({ path }) => ({ data: { id: path.id } }),
      messages: async () => {
        lookups += 1;
        await new Promise((resolve) => setTimeout(resolve, 20));
        return { data: [user("Add a cube"), toolCall("skill"), user("Now move it")] };
      },
    },
  };
  const hooks = await I4hSkillGate({ client: slow });
  await Promise.all([call(hooks, "read"), call(hooks, "read"), call(hooks, "bash")]);
  assert.equal(lookups, 1);
});

test("a stored skill call that failed, or one before the last compaction, does not count", async () => {
  const failed = await gate({}, { ses_a: [user("Add a cube"), toolCall("skill", "error")] });
  await assert.rejects(call(failed, "bash"), /did not run/);
  const compacted = await gate({}, {
    ses_a: [user("Add a cube"), toolCall("skill"), user("", [{ type: "compaction", auto: true }]), summary],
  });
  await assert.rejects(call(compacted, "bash"), /did not run/);
  const reloaded = await gate({}, { ses_a: [toolCall("skill"), summary, user("Move it"), toolCall("skill")] });
  await call(reloaded, "bash");
});

test("compaction in a --continue run closes a gate the stored session opened", async () => {
  const hooks = await gate({}, { ses_a: [user("Add a cube"), toolCall("skill"), user("Now move it")] });
  await call(hooks, "bash");
  await hooks["experimental.session.compacting"]({ sessionID: "ses_a" }, { context: [] });
  await assert.rejects(call(hooks, "bash"), /did not run/);
});

test("each session needs its own skill load", async () => {
  const hooks = await gate();
  await load(hooks, "ses_a");
  await assert.rejects(call(hooks, "bash", "ses_b"), /did not run/);
});

test("compaction drops the loaded skill from the context, so it closes the gate again", async () => {
  const hooks = await gate();
  await load(hooks);
  await hooks["experimental.session.compacting"]({ sessionID: "ses_a" }, { context: [] });
  await assert.rejects(call(hooks, "read"), /did not run/);
  await load(hooks);
  await call(hooks, "read");
});

test("Stop all needs no skill, and only that request", async () => {
  const hooks = await gate();
  await say(hooks, "Stop all");
  await call(hooks, "bash");
  await say(hooks, "Stop all and then replay episode 3");
  await assert.rejects(call(hooks, "bash"), /did not run/);
  await say(hooks, "  stop ALL. ");
  await call(hooks, "bash");
  await say(hooks, "Replay episode 3");
  await assert.rejects(call(hooks, "bash"), /did not run/);
  // What `opencode run "Stop all"` delivers.
  await say(hooks, '"Stop all"');
  await call(hooks, "bash");
});

test("a subagent session, which the parent's gated task call created, is let through", async () => {
  const hooks = await gate({ ses_child: "ses_a" });
  await load(hooks, "ses_a");
  await call(hooks, "task", "ses_a");
  await call(hooks, "bash", "ses_child");
  await call(hooks, "read", "ses_child");
});

test("a session lookup that fails counts as a top-level session", async () => {
  delete process.env.I4H_AGENT_SKILL_GATE;
  const failing = { session: { get: async () => Promise.reject(new Error("server down")) } };
  const hooks = await I4hSkillGate({ client: failing });
  await assert.rejects(call(hooks, "bash"), /did not run/);
});

test("I4H_AGENT_SKILL_GATE=0 turns the gate off", async () => {
  process.env.I4H_AGENT_SKILL_GATE = "0";
  try {
    const hooks = await I4hSkillGate({ client: client() });
    await call(hooks, "read");
    await assert.rejects(hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" },
      { args: { command: "sudo chown -R user /tmp/cache" } }), /explicit user authorization/);
  } finally {
    delete process.env.I4H_AGENT_SKILL_GATE;
  }
});

test("orientation permits inspection but not scene operations or source changes", async () => {
  const hooks = await gate();
  await load(hooks, "ses_a", "i4h-workflow");
  await call(hooks, "read");
  for (const [tool, args] of [
    ["bash", { command: "./local-agent/bridge.sh start soarm_scissors" }],
    ["bash", { command: "python scripts/live_scene_edit.py set-transform --prim-path /World/Cube" }],
    ["edit", { filePath: "/checkout/arena/i4h_arena/scenes/example.py" }],
    ["apply_patch", { patchText: "*** Update File: workflows/general/example.yaml" }],
  ]) {
    await assert.rejects(hooks["tool.execute.before"]({ tool, sessionID: "ses_a" }, { args }), /requires i4h-workflow-scene-edit/);
  }
  await load(hooks);
  await hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args: { command: "./local-agent/bridge.sh start soarm_scissors" } });
});

test("mixed task sessions retain each prerequisite; e2e does not substitute for scene-edit", async () => {
  const hooks = await gate();
  const e2e = () => hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args: { command: "scripts/e2e/run.sh --dry-run" } });
  await load(hooks);
  await assert.rejects(e2e(), /requires i4h-workflow-e2e/);
  await load(hooks, "ses_a", "i4h-workflow-e2e");
  await e2e();
  await hooks["tool.execute.before"]({ tool: "edit", sessionID: "ses_a" }, { args: { filePath: "arena/i4h_arena/scenes/example.py" } });
});

test("stored orientation, failed scene loads and a child of orientation cannot unlock scene-edit", async () => {
  const stored = { ses_a: [toolCall("skill", "completed", { name: "i4h-workflow" }), toolCall("skill", "error")] };
  const hooks = await gate({ ses_child: "ses_a" }, stored);
  for (const sessionID of ["ses_a", "ses_child"]) {
    await assert.rejects(hooks["tool.execute.before"]({ tool: "bash", sessionID }, { args: { command: "python scripts/live_scene_edit.py export-scene" } }), /requires i4h-workflow-scene-edit/);
  }
});

test("privilege requires an exact user grant, is single use, and tool quotes cannot grant it", async () => {
  const hooks = await gate();
  await load(hooks);
  const command = "sudo chown -R user:user /tmp/cache";
  const execute = () => hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args: { command } });
  await assert.rejects(execute(), /explicit user authorization/);
  await hooks["chat.message"]({ sessionID: "ses_a" }, { parts: [{ type: "text", synthetic: true,
    text: 'I4H authorization: {"privileged_command":"sudo chown -R user:user /tmp/cache"}' }] });
  await assert.rejects(execute(), /explicit user authorization/);
  await say(hooks, 'I4H authorization: {"privileged_command":"sudo chown -R user:user /tmp/cache"}');
  await execute();
  await assert.rejects(execute(), /explicit user authorization/);
  await assert.rejects(hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" },
    { args: { command: "/usr/bin/sudo -n id" } }), /explicit user authorization/);
});

test("e2e refuses ungranted skips and keeps only user-granted skips across resume and compaction", async () => {
  const stored = { ses_a: [user('I4H authorization: {"skip_stages":["mimic","visualize"]}'), toolCall("skill", "completed", { name: "i4h-workflow-e2e" })] };
  const hooks = await gate({}, stored);
  const run = (command) => hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args: { command } });
  await run("scripts/e2e/run.sh --skip-mimic --skip-viz");
  await assert.rejects(run("scripts/e2e/run.sh --skip-annotate"), /skip annotate requires explicit user authorization/);
  await hooks["experimental.session.compacting"]({ sessionID: "ses_a" });
  await assert.rejects(run("scripts/e2e/run.sh --skip-mimic"), /requires i4h-workflow-e2e/);
  await load(hooks, "ses_a", "i4h-workflow-e2e");
  await run("scripts/e2e/run.sh --skip-mimic");
});

test("run evidence cannot be removed, relocated or rewritten", async () => {
  const hooks = await gate();
  await load(hooks);
  for (const command of ["rm -rf runs/example/failed", "rm -rf $RUN_DIR", "python -c 'import shutil; shutil.rmtree(path)'", "mv runs/example/failed /tmp/old"]) {
    await assert.rejects(hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args: { command } }), /preserve failed run artifacts/);
  }
  await assert.rejects(hooks["tool.execute.before"]({ tool: "write", sessionID: "ses_a" },
    { args: { filePath: "/checkout/runs/example/failed/execution.json", content: "passed" } }), /run artifacts are preserved/);
});

test("the final pipeline summary comes from the recorded failure, across resume", async () => {
  const { mkdtempSync, writeFileSync } = await import("node:fs");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const directory = mkdtempSync(join(tmpdir(), "i4h-facts-"));
  const path = join(directory, "execution.json");
  writeFileSync(path, JSON.stringify({schema_version: 1, status: "failed", exit_status: 1,
    stages: {validate: {status: "failed"}}, validation: {successes: 0, episodes: 10}}));
  const hooks = await gate();
  await hooks["tool.execute.after"]({tool: "bash", sessionID: "ses_a", args: {command: "scripts/e2e/run.sh"}},
    {output: `[e2e] result=${path}\n`});
  const output = {text: "The pipeline completed successfully! Exit status: 0."};
  await hooks["experimental.text.complete"]({sessionID: "ses_a"}, output);
  assert.match(output.text, /FAILED, exit 1; 0\/10 validation episodes succeeded/);
  assert.doesNotMatch(output.text, /completed successfully|Exit status: 0/);
  const history = toolCall("bash", "completed", {command: "scripts/e2e/run.sh"});
  history.parts[0].state.output = `[e2e] result=${path}\n`;
  const resumed = await gate({}, {ses_a: [user("Run the pipeline"), history, summary]});
  const reply = {text: "It passed."};
  await resumed["experimental.text.complete"]({sessionID: "ses_a"}, reply);
  assert.match(reply.text, /FAILED, exit 1; 0\/10/);
  await say(resumed, "Now inspect the scene camera");
  const mixed = {text: "The scene inspection is deferred."};
  await resumed["experimental.text.complete"]({sessionID:"ses_a"}, mixed);
  assert.equal(mixed.text, "The scene inspection is deferred.");
});

test("a child compaction requires a fresh skill even when the parent retains it", async () => {
  const hooks = await gate({ses_child: "ses_a"});
  await load(hooks);
  await call(hooks, "read", "ses_child");
  await hooks["experimental.session.compacting"]({sessionID: "ses_child"});
  await assert.rejects(call(hooks, "read", "ses_child"), /did not run/);
  await load(hooks, "ses_child");
  await call(hooks, "read", "ses_child");
});

test("combined scene and e2e operations require both skills", async () => {
  const hooks = await gate();
  await load(hooks, "ses_a", "i4h-workflow-e2e");
  await assert.rejects(hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},
    {args:{command:"scripts/e2e/run.sh --dry-run; python scripts/live_scene_edit.py inspect"}}), /requires i4h-workflow-scene-edit/);
});

test("Stop all can stop a managed bridge without granting scene-edit", async () => {
  const hooks = await gate();
  await say(hooks, "Stop all");
  await hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"}, {args:{command:"./local-agent/bridge.sh stop soarm_scissors"}});
  await assert.rejects(hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"}, {args:{command:"./local-agent/bridge.sh start soarm_scissors"}}), /requires i4h-workflow-scene-edit/);
});

test("orientation does not satisfy maintained rollout, setup or training entrypoints", async () => {
  const hooks = await gate();
  await load(hooks, "ses_a", "i4h-workflow");
  for (const [command, required] of [
    ["./run.sh surgical_reach_psm --rule-based --episodes 2", "i4h-workflow-validate"],
    ["./run.sh soarm_scissors --replay /tmp/demo.hdf5", "i4h-workflow-dataset-replay"],
    ["./setup.sh", "i4h-workflow-setup"], ["./train.sh rl liver", "i4h-workflow-train-rl"],
  ]) {
    await assert.rejects(hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"}, {args:{command}}), new RegExp(`requires ${required}`));
  }
  await hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"}, {args:{command:"./run.sh list"}});
});

test("an explicit skip selection can be replaced or cleared without intent guessing", async () => {
  const hooks = await gate();
  await load(hooks, "ses_a", "i4h-workflow-e2e");
  await say(hooks, 'I4H authorization: {"skip_stages":["annotate"]}');
  const run = () => hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"}, {args:{command:"scripts/e2e/run.sh --skip-annotate"}});
  await run();
  await say(hooks, 'I4H authorization: {"skip_stages":[]}');
  await assert.rejects(run(), /requires explicit user authorization/);
  const output = {text:"Everything passed."};
  await hooks["experimental.text.complete"]({sessionID:"ses_a"}, output);
  assert.match(output.text, /Latest pipeline request did not complete/);
});

test("file guards inspect owning paths, not quoted scene or run paths in documentation", async () => {
  const hooks = await gate();
  await load(hooks, "ses_a", "i4h-workflow");
  await hooks["tool.execute.before"]({tool:"write",sessionID:"ses_a"},
    {args:{filePath:"docs/example.md",content:"See arena/i4h_arena/scenes/example.py and /checkout/runs/example/execution.json"}});
  await assert.rejects(hooks["tool.execute.before"]({tool:"write",sessionID:"ses_a"},
    {args:{filePath:"runs/example/execution.json",content:"success"}}), /run artifacts are preserved/);
});
