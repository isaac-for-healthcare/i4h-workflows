// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// node --test local-agent/opencode-plugin/skill-gate.test.mjs (tests/test_local_agent_skill_gate.py runs it).
// NVBug 7184853: Local Agent sessions ran shell commands, reads and edits without one skill call, and later
// drove a scene edit with only the read-only router i4h-workflow loaded.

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

const call = (hooks, tool, sessionID = "ses_a", command) =>
  hooks["tool.execute.before"]({ tool, sessionID, callID: "c" }, { args: command === undefined ? {} : { command } });

const SKILL_TEXT = (name) => `<skill_content name="${name}">`;

// A skill call that ran: OpenCode calls tool.execute.after only when the tool returned. Returns what the model sees.
async function load(hooks, sessionID = "ses_a", name = "i4h-workflow-scene-edit") {
  await call(hooks, "skill", sessionID);
  const output = { title: `Loaded skill: ${name}`, output: SKILL_TEXT(name), metadata: { name } };
  await hooks["tool.execute.after"]({ tool: "skill", sessionID, callID: "c", args: { name } }, output);
  return output.output;
}

const say = (hooks, text, sessionID = "ses_a") =>
  hooks["chat.message"]({ sessionID }, { message: {}, parts: [{ type: "text", text }] });

test("a shell, file or subagent call before any skill load is refused and names the skills", async () => {
  const hooks = await gate();
  await say(hooks, "Add a blue cube to the table");
  for (const tool of ["bash", "read", "edit", "write", "grep", "glob", "list", "task"]) {
    await assert.rejects(call(hooks, tool), (error) => {
      assert.match(error.message, new RegExp(`this ${tool} call did not run`));
      assert.match(error.message, /No repository skill is loaded for the current request/);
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

test("each user request needs its own skill call; a skill already loaded is confirmed in one line", async () => {
  const hooks = await gate();
  await say(hooks, "Add a blue cube to the table");
  assert.equal(await load(hooks), SKILL_TEXT("i4h-workflow-scene-edit"));
  await call(hooks, "bash");
  await call(hooks, "edit");
  // The next request re-arms the gate: the skill loaded for the previous request does not cover it.
  await say(hooks, "Now move it 10 cm to the left");
  await assert.rejects(call(hooks, "bash"), /No repository skill is loaded for the current request/);
  const again = await load(hooks);
  assert.match(again, /^Skill i4h-workflow-scene-edit is already loaded earlier in this session/);
  assert.doesNotMatch(again, /skill_content/);
  await call(hooks, "bash");
  // A different skill for a different request is sent in full.
  await say(hooks, "Validate the rule-based rollout");
  assert.equal(await load(hooks, "ses_a", "i4h-workflow-validate"), SKILL_TEXT("i4h-workflow-validate"));
});

test("the read-only router opens reads only; running or changing anything needs a stage skill", async () => {
  const hooks = await gate();
  await say(hooks, "Edit my_workflow live. Add a surgical table. Bake all changes and stop.");
  await load(hooks, "ses_a", "i4h-workflow");
  for (const tool of ["read", "grep", "glob", "list"]) {
    await call(hooks, tool);
  }
  for (const tool of ["bash", "edit", "write", "task"]) {
    await assert.rejects(call(hooks, tool, "ses_a", "./local-agent/bridge.sh start my_workflow"), (error) => {
      assert.match(error.message, new RegExp(`this ${tool} call did not run`));
      assert.match(error.message, /\(i4h-workflow\) is read-only/);
      assert.match(error.message, /Edit a Scene, camera, task contract, or success rule: i4h-workflow-scene-edit/);
      assert.doesNotMatch(error.message, /: i4h-workflow\n/);
      return true;
    });
  }
  await load(hooks);
  await call(hooks, "bash", "ses_a", "./local-agent/bridge.sh start my_workflow");
  await call(hooks, "edit");
});

test("a command listed in agent-guidance.md needs its own skill, whatever else is loaded", async () => {
  const hooks = await gate();
  await say(hooks, "Continue authoring my_workflow with a rule-based G1 reach-table Task.");
  await load(hooks, "ses_a", "i4h-workflow-validate");
  // What the skill-less run did: drive the live scene and bake without the scene-edit skill.
  for (const command of [
    "./local-agent/bridge.sh start my_workflow runs/my_workflow/x",
    "arena/.venv/bin/python scripts/live_scene_edit.py add-known-asset --name g1",
    "arena/.venv/bin/python scripts/authoring_info.py snapshot my_workflow runs/x/live_scene.json",
  ]) {
    await assert.rejects(call(hooks, "bash", "ses_a", command), (error) => {
      assert.match(error.message, /which belongs to i4h-workflow-scene-edit/);
      assert.match(error.message, /loaded: i4h-workflow-validate/);
      return true;
    });
  }
  // The profile tools belong to the profile skill; run.sh's own --nsys options are not the nsys command.
  await assert.rejects(call(hooks, "bash", "ses_a", "nsys stats --report nvtx_sum runs/x/profile.nsys-rep"), /i4h-workflow-profile/);
  await assert.rejects(call(hooks, "bash", "ses_a", "/opt/nvidia/nsys/bin/nsys profile -o x ./run.sh a"), /i4h-workflow-profile/);
  await assert.rejects(call(hooks, "bash", "ses_a", "python3 scripts/nsys_step_table.py runs/x"), /i4h-workflow-profile/);
  await call(hooks, "bash", "ses_a", "./run.sh my_workflow --rule-based --episodes 1 --run-dir runs/my_workflow/x");
  await call(hooks, "bash", "ses_a", "./run.sh my_workflow --rule-based --nsys-warmup=50");
  await call(hooks, "bash", "ses_a", "cat runs/x/live_scene_edit.log");
  await load(hooks);
  await call(hooks, "bash", "ses_a", "arena/.venv/bin/python scripts/live_scene_edit.py add-known-asset --name g1");
});

test("a --continue run, a new process, still needs a skill call; one the session loaded is confirmed in one line", async () => {
  const stored = { ses_a: [user("Add a cube"), toolCall("skill"), toolCall("bash"), user("Now move it")] };
  const hooks = await gate({}, stored);
  await say(hooks, "Now move it");
  await assert.rejects(call(hooks, "bash"), /did not run/);
  assert.match(await load(hooks), /^Skill i4h-workflow-scene-edit is already loaded earlier in this session/);
  await call(hooks, "bash");
});

test("a skill call that threw, such as a wrong skill name, does not open the gate", async () => {
  const hooks = await gate();
  await say(hooks, "Add a cube");
  // OpenCode ran tool.execute.before, then the skill tool threw "Skill not found", so no after hook.
  await call(hooks, "skill");
  await assert.rejects(call(hooks, "bash"), /did not run/);
  await load(hooks);
  await call(hooks, "bash");
});

test("a skill outside the repository does not open the gate", async () => {
  const hooks = await gate();
  await say(hooks, "Add a cube");
  // OpenCode also lists the user's own skills, such as customize-opencode.
  await load(hooks, "ses_a", "customize-opencode");
  await assert.rejects(call(hooks, "bash"), (error) => {
    assert.match(error.message, /The skill "customize-opencode" is not one of this repository's skills/);
    assert.match(error.message, /this bash call did not run/);
    return true;
  });
  await load(hooks);
  await call(hooks, "bash");
  // Nor is one stored by an earlier process of the session counted as already loaded.
  const later = await gate({}, { ses_a: [user("Add a cube"), toolCall("skill", "completed", { name: "customize-opencode" })] });
  await say(later, "Move it");
  assert.equal(await load(later), SKILL_TEXT("i4h-workflow-scene-edit"));
});

test("parallel skill calls of a --continue turn share the stored-session lookup", async () => {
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
  await say(hooks, "Now move it");
  await Promise.all([load(hooks), load(hooks, "ses_a", "i4h-workflow-validate")]);
  assert.equal(lookups, 1);
});

test("a stored skill call that failed, or one before the last compaction, is sent in full", async () => {
  const failed = await gate({}, { ses_a: [user("Add a cube"), toolCall("skill", "error")] });
  await say(failed, "Move it");
  assert.equal(await load(failed), SKILL_TEXT("i4h-workflow-scene-edit"));
  const compacted = await gate({}, {
    ses_a: [user("Add a cube"), toolCall("skill"), user("", [{ type: "compaction", auto: true }]), summary],
  });
  await say(compacted, "Move it");
  assert.equal(await load(compacted), SKILL_TEXT("i4h-workflow-scene-edit"));
  const reloaded = await gate({}, { ses_a: [toolCall("skill"), summary, user("Move it"), toolCall("skill")] });
  await say(reloaded, "Move it again");
  assert.match(await load(reloaded), /already loaded earlier/);
});

test("compaction drops the loaded skills from the context: the gate closes and the next load is sent in full", async () => {
  const hooks = await gate();
  await say(hooks, "Add a cube");
  await load(hooks);
  await hooks["experimental.session.compacting"]({ sessionID: "ses_a" }, { context: [] });
  await assert.rejects(call(hooks, "read"), /did not run/);
  assert.equal(await load(hooks), SKILL_TEXT("i4h-workflow-scene-edit"));
  await call(hooks, "read");
});

test("each session needs its own skill load", async () => {
  const hooks = await gate();
  await say(hooks, "Add a cube", "ses_a");
  await say(hooks, "Add a cube", "ses_b");
  await load(hooks, "ses_a");
  await assert.rejects(call(hooks, "bash", "ses_b"), /did not run/);
  assert.equal(await load(hooks, "ses_b"), SKILL_TEXT("i4h-workflow-scene-edit"));
});

test("a synthetic or empty message is not a new request", async () => {
  const hooks = await gate();
  await say(hooks, "Add a cube");
  await load(hooks);
  await hooks["chat.message"]({ sessionID: "ses_a" }, { message: {}, parts: [{ type: "text", text: "Continue", synthetic: true }] });
  await say(hooks, "   ");
  await call(hooks, "bash");
});

test("Stop all needs no skill, and only that request", async () => {
  const hooks = await gate();
  await say(hooks, "Stop all");
  await call(hooks, "bash", "ses_a", "./local-agent/bridge.sh stop my_workflow");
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
  await say(hooks, "Add a cube");
  await load(hooks, "ses_a");
  await call(hooks, "task", "ses_a");
  await call(hooks, "bash", "ses_child", "arena/.venv/bin/python scripts/live_scene_edit.py inspect");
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
    assert.deepEqual(hooks, {});
  } finally {
    delete process.env.I4H_AGENT_SKILL_GATE;
  }
});
