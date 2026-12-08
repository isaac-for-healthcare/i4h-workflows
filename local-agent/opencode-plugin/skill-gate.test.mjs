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
    assert.deepEqual(hooks, {});
  } finally {
    delete process.env.I4H_AGENT_SKILL_GATE;
  }
});
