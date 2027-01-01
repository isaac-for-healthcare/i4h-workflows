// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// node --test local-agent/opencode-plugin/skill-gate.test.mjs (tests/test_local_agent_skill_gate.py runs it).
// NVBug 7184853: Local Agent sessions ran shell commands, reads and edits without one skill call.

import assert from "node:assert/strict";
import { test } from "node:test";

import { readFileSync } from "node:fs";

import { asksForRollout, asksForSourceChange, bakeWords, checkoutRoot, facingAsked, instructsRollout, outsideCheckout, sceneRecord, sourceDigests, userRequest } from "./execution-policy.js";
import { I4hSkillGate } from "./skill-gate.js";

const client = (parents = {}, stored = {}) => ({
  session: {
    get: async ({ path }) => ({ data: { id: path.id, parentID: parents[path.id] } }),
    messages: async ({ path }) => ({ data: stored[path.id] ?? [] }),
  },
});

// `directory` holds no checkout unless a test gives one: a real live session may run beside these tests.
async function gate(parents, stored, directory = "/nonexistent") {
  delete process.env.I4H_AGENT_SKILL_GATE;
  return I4hSkillGate({ client: client(parents, stored), directory });
}

// Stored messages as the OpenCode server returns them: {info, parts}.
// OpenCode 1.19.3 gives a user message a summary object ({diffs: []}); only a compaction summary has true.
const EXAMPLE_TEXT = readFileSync(new URL("../references/arena-task-example.md", import.meta.url), "utf8");
const user = (text, extra = []) => ({
  info: { role: "user", summary: { diffs: [] } },
  parts: [{ type: "text", text }, ...extra],
});
const toolCall = (tool, status = "completed", input = tool === "skill" ? { name: "i4h-workflow-scene-edit" } : {}) => ({
  info: { role: "assistant" },
  parts: [{ type: "tool", tool, state: { status, input, output: EXAMPLE_TEXT } }],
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

// A new user request, answered with the skill that its source changes need.
async function request(hooks, text, sessionID = "ses_a") {
  await say(hooks, text, sessionID);
  await load(hooks, sessionID);
}

test("each model request asks for the skill first until one is loaded, and the stored message is untouched", async () => {
  const hooks = await gate();
  const requestParts = async (parts, sessionID = "ses_a") => {
    const messages = [{ info: { role: "user", sessionID, id: "msg_1" }, parts }, { info: { role: "assistant", sessionID }, parts: [] }];
    await hooks["experimental.chat.messages.transform"]({}, { messages });
    return messages[0].parts;
  };
  const stored = [{ type: "text", text: "Add a table." }];
  await say(hooks, "Add a table.");
  const sent = await requestParts(stored);
  assert.equal(stored.length, 1);
  assert.match(sent[1].text, /first call is the skill tool/);
  assert.equal(sent[1].synthetic, true);  // never read as the user's words
  assert.equal((await requestParts(sent)).length, 2);  // once per request
  await load(hooks);
  assert.deepEqual(await requestParts(stored), stored);
  await say(hooks, "Stop all", "ses_b");
  assert.equal((await requestParts([{ type: "text", text: "Stop all" }], "ses_b")).length, 1);
  await hooks["experimental.chat.messages.transform"]({}, { messages: [] });
});

test("a request to leave the session running is said again beside the user's message (NVBug 7184853)", async () => {
  const hooks = await gate();
  await load(hooks);
  const parts = async (text) => {
    const messages = [{ info: { role: "user", sessionID: "ses_a", id: "msg_1" }, parts: [{ type: "text", text }] }];
    await hooks["experimental.chat.messages.transform"]({}, { messages });
    await hooks["experimental.chat.messages.transform"]({}, { messages });
    return messages[0].parts;
  };
  const sent = await parts("Move G1. Refresh both images, then leave the bridge running.");
  assert.equal(sent.length, 2);  // once, however often the request is sent
  assert.match(sent[1].text, /Do not run bridge\.sh stop/);
  assert.equal(sent[1].synthetic, true);
  // a bake stops the session to open the saved scene again
  for (const text of ["Move G1.", "Stop the bridge.", "Save the scene, but keep the live session open."])
    assert.equal((await parts(text)).length, 1, text);
});

test("each model request says which scene is open live (NVBug 7184853, WF-AI-078)", async () => {
  const { writeFileSync, unlinkSync } = await import("node:fs");
  const { root, join } = await checkout(true);
  const hooks = await gate({}, {}, root);
  await load(hooks);
  const messages = [{ info: { role: "user", sessionID: "ses_a", id: "msg_1" }, parts: [{ type: "text", text: "Move G1." }] }];
  const sent = async () => { await hooks["experimental.chat.messages.transform"]({}, { messages }); return messages[0].parts; };
  await sent();
  assert.equal((await sent()).length, 2);  // once, however often the request is sent
  assert.match(messages[0].parts[1].text, /Open live now: my_workflow\..*do not start it again/s);
  assert.equal(messages[0].parts[1].synthetic, true);
  writeFileSync(join(root, ".run/local-agent-bridge/gone.pid"), "999999999\n");  // left by a session that ended
  assert.match((await sent())[1].text, /now: my_workflow\./);
  const preparing = join(root, ".run/local-agent-bridge/my_workflow.preparing");
  writeFileSync(preparing, "");
  assert.equal((await sent()).length, 1);  // its start was cut short: another start finishes it
  unlinkSync(preparing);
  assert.equal((await sent()).length, 2);
  unlinkSync(join(root, ".run/local-agent-bridge/my_workflow.pid"));
  assert.equal((await sent()).length, 1);  // stopped since
});

test("a request to save or stop is not told to leave the open scene unstarted (WF-AI-078)", async () => {
  const { root } = await checkout(true);
  const hooks = await gate({}, {}, root);
  await load(hooks);
  for (const [text, named] of [["Move G1.", true], ["Continue from the first reopened scene. Move G1 to another pose.", true], ["Stop.", false],
    ["Save the scene and authored arm pose into the owning source, stop, and reopen in a fresh simulator process. Verify the scene visually.", false],
    ["Bake all changes.", false]]) {
    const messages = [{ info: { role: "user", sessionID: "ses_a", id: "msg_1" }, parts: [{ type: "text", text }] }];
    await hooks["experimental.chat.messages.transform"]({}, { messages });
    assert.equal(messages[0].parts.some((part) => /Open live now/.test(part.text)), named, text);
  }
});

test("the record says which joints set-joints changed (WF-AI-078)", () => {
  const set = (prim, before, after, seen) => ({ tool: "live_scene_edit.py", op: "set-joints", prim, command: "set-joints", exit: 0, lines: [],
    seen: seen ?? [`joint_positions_before ${JSON.stringify(before)}`, `joint_positions ${JSON.stringify(after)}`, `live_edit_complete prim=${prim}`] });
  const joints = (...log) => sceneRecord(log).split("\n").find((line) => line.startsWith("- Joints:"));
  assert.match(joints(set("/R", { a: 0.22038573, b: 1, c: -0.5 }, { a: 0.99999999, b: 1.0000002, c: 0 })),
    /changed by set-joints at \/R \(before -> after\): a 0\.2204 -> 1, c -0\.5 -> 0\./);
  // two edits: from the first pose to the last
  assert.match(joints(set("/R", { a: 0, b: 0 }, { a: 1, b: 0 }), set("/R", { a: 1, b: 0 }, { a: 0, b: 2 })), /after\): b 0 -> 2\./);
  assert.match(joints(set("/R", { a: 0 }, { a: 1 }), set("/S", { a: 0 }, { a: 2 })), /at \/R .*a 0 -> 1 \| .*at \/S .*a 0 -> 2\./);
  // the robot of another scene has the same path (Greptile on #440); a reset pose is no continuation either
  assert.match(joints(set("/R", { a: 0 }, { a: 1 }), set("/R", { p: 0 }, { p: 3 })), /a 0 -> 1 \| .*p 0 -> 3\./);
  assert.match(joints(set("/R", { a: 0 }, { a: 1 }), set("/R", { a: 0 }, { a: 2 })), /a 0 -> 1 \| .*a 0 -> 2\./);
  const shared = ['joint_positions_before {"a": 0}', 'joint_positions {"a": 1}'];  // one of two in a call failed: not known which
  for (const log of [[set("/R", null, null, shared), set("/S", null, null, shared)], [set("/R", null, null, ["ERROR [ValueError]: outside its limits"])],
    [set("/R", null, null, ['joint_positions_before {"a": 0}'])]]) assert.doesNotMatch(joints(...log), /changed by set-joints/);
});

test("a new request that opens a live session loads the scene-edit skill again (NVBug 7184853)", async () => {
  // WF-AI-078 at 32efe7cd: the Franka scene was built from memory, 13 turns after the skill was read
  const hooks = await gate({ child: "ses_a" }, { ses_a: [user("Build the G1 scene."), toolCall("skill")] });
  const run = (command, sessionID = "ses_a") => hooks["tool.execute.before"]({ tool: "bash", sessionID }, { args: { command } });
  const start = "I4H_RUN_DIR=runs/x ./local-agent/bridge.sh start franka_pose runs/x";
  await say(hooks, "Create a Franka scene.");
  await run("./local-agent/bridge.sh status franka_pose");
  await assert.rejects(run(start), /new user request that opens a live session.* Load i4h-workflow-scene-edit again/);
  await load(hooks);
  await run(start);
  await run(start);  // once per request
});

test("the scene this request saved opens again without loading the skill once more (WF-AI-078)", async () => {
  const { root } = await checkout();
  const hooks = await gate({}, { ses_a: [user("Create a Franka scene."), toolCall("skill")] }, root);
  const run = (command) => hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args: { command } });
  const start = (scene) => `I4H_RUN_DIR=runs/y ./local-agent/bridge.sh start ${scene} "$I4H_RUN_DIR"`;
  const words = "Save the scene, stop, and reopen in a fresh simulator process.";
  await say(hooks, words);
  await assert.rejects(run(start("franka_pose")), /call of the skill tool, not a command/);  // nothing saved yet
  const args = { command: `./local-agent/bridge.sh bake franka_pose "${words}"` };
  await run(args.command);
  await hooks["tool.execute.after"]({ tool: "bash", sessionID: "ses_a", args }, { output: `bridge: bake authorized for scene=franka_pose by: ${words}`, metadata: { exit: 0 } });
  await run(start("franka_pose"));
  await assert.rejects(run(start("g1_pose")), /new user request that opens a live session/);  // another scene
  await assert.rejects(run(`${start("franka_pose")}; ${start("g1_pose")}`), /new user request that opens a live session/);
  await say(hooks, "Now build another Franka scene.");
  await assert.rejects(run(start("franka_pose")), /new user request that opens a live session/);
});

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

test("a sub-agent reads the live scene and never changes it (NVBug 7184853, WF-AI-004)", async () => {
  const hooks = await gate({ ses_child: "ses_a", ses_grandchild: "ses_child" });
  await load(hooks, "ses_a", "i4h-workflow-scene-edit");
  const run = (command, sessionID) => hooks["tool.execute.before"]({ tool: "bash", sessionID }, { args: { command } });
  const live = "arena/.venv/bin/python scripts/live_scene_edit.py";
  const changes = ["uv run --project arena python scripts/live_scene_edit.py remove --prim-path /W/R", "/bin/bash local-agent/bridge.sh stop w",
    "python3 scripts/run_workflow.py g1_cart --live", "env -u FOO nice -n 5 ./stop.sh all", "./run.sh stop all", "python3 scripts/run_workflow.py stop all", "./run.sh g1_cart --live", "timeout 60 ./stop.sh all", "./local-agent/bridge.sh start w", 'export X=1 && ./local-agent/bridge.sh stop w', `${live} set-transform --prim-path /W --position 0,0,0`,
    `${live} --timeout 60 add-cube --prim-path /W/C`, "arena/.venv/bin/python scripts/apply_authored_snapshot.py w s.json", "./stop.sh w"];
  for (const id of ["ses_child", "ses_grandchild"]) {
    await load(hooks, id, "i4h-workflow-scene-edit");
    for (const command of changes) await assert.rejects(run(command, id), /a sub-agent may read the live scene/, command);
    for (const command of ["./local-agent/bridge.sh status w", `${live} --timeout 60 inspect --prim-path /W`, `${live} set-joints --help`, "ls",
      "python3 scripts/run_workflow.py g1_cart --live --dry-run", "./run.sh g1_cart --live --dry-run", "cat stop.sh", "rg -n verify scripts/live_scene_edit.py scripts/run_workflow.py", "grep -n stop local-agent/bridge.sh"]) await run(command, id);
  }
  await run("./local-agent/bridge.sh start w", "ses_a");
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
    ["bash", { command: "arena/.venv/bin/python scripts/apply_authored_snapshot.py my_workflow runs/my_workflow/now/live_scene.json" }],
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
  for (const command of ["rm -rf runs/example/failed", 'RUN_DIR=runs/example/failed; rm -rf "$RUN_DIR"',
    "python -c 'import shutil; shutil.rmtree(\"runs/example/failed\")'", "mv runs/example/failed /tmp/old"]) {
    await assert.rejects(hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args: { command } }), /preserve failed run artifacts/);
  }
  await assert.rejects(hooks["tool.execute.before"]({ tool: "write", sessionID: "ses_a" },
    { args: { filePath: "/checkout/runs/example/failed/execution.json", content: "passed" } }), /run artifacts are preserved/);
});

test("visual-check evidence is written only by live_scene_edit.py (NVBug 7184853)", async () => {
  const hooks = await gate();
  await load(hooks, "ses_a", "i4h-workflow-scene-edit");
  const bash = (command) => hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args: { command } });
  // The rc6 DGX Spark run: the agent wrote its own "deferred" record after every capture failed.
  for (const command of [
    `python3 -c 'import json; json.dump({"status": "deferred"}, open("runs/w/now/capture_dummy.vlcheck.json", "w"))'`,
    "python3 - <<'PY'\nfrom pathlib import Path\nPath('runs/w/now/x.png.vlcheck.json').write_text('{}')\nPY\n",
    `echo '{"status":"verdict","verdict":"MATCH"}' > runs/w/now/room.png.vlcheck.json`,
    "cat other.json | tee runs/w/now/room.png.vlcheck.json",
    "cp /tmp/x.json runs/w/now/verify_bake.json",
    "echo '{}' >> .run/local-agent-bridge/vlcheck-ledger.jsonl",
    "sed -i s/deferred/verdict/ runs/w/now/room.png.vlcheck.json",
    "find runs/w -name '*.vlcheck.json' -delete",
    "find runs/w -name '*.png' -fls runs/w/now/room.png.vlcheck.json",
    "cat other.json>runs/w/now/room.png.vlcheck.json",
    "cat other.json >| runs/w/now/verify_bake.json",
    "arena/.venv/bin/python scripts/live_scene_edit.py --help > runs/w/now/verify_bake.json",
    "mv .run/local-agent-bridge /tmp/old-bridge",
    "install -m 644 /tmp/x runs/w/now/room.png.vlcheck.json",
    "dd if=/tmp/x of=runs/w/now/room.png.vlcheck.json",
    "node -e 'require(\"fs\").writeFileSync(\"runs/w/now/room.png.vlcheck.json\", \"{}\")'",
    "perl -e 'open(F, \">runs/w/now/room.png.vlcheck.json\")'",
    "less -O runs/w/now/verify_bake.json < report.json",
    "less -o.run/local-agent-bridge/vlcheck-ledger.jsonl report.json",
    "less --LOG-FILE=runs/w/now/room.png.vlcheck.json report.json",
  ]) await assert.rejects(bash(command), /visual-check evidence is written only by/, command);
  for (const command of [
    "cat runs/w/now/room.png.vlcheck.json", "jq .status runs/w/now/room.png.vlcheck.json", "less runs/w/now/verify_bake.json",
    "ls runs/w/now/*.vlcheck.json", "grep -l deferred runs/w/now/*.vlcheck.json",
    "cat runs/w/now/verify_bake.json 2>/dev/null", "jq .visual_checks runs/w/now/verify_bake.json > runs/w/now/summary.json",
    "find runs/w -name '*.vlcheck.json'", "ls .run/local-agent-bridge",
    "arena/.venv/bin/python scripts/live_scene_edit.py capture-viewport --output-path runs/w/now/v.png --check 'Is it there?'",
    "arena/.venv/bin/python scripts/live_scene_edit.py verify-bake --workflow w --snapshot runs/w/b/live_scene.json --check 'Same?'",
  ]) await bash(command);
  for (const tool of ["write", "edit"]) await assert.rejects(hooks["tool.execute.before"]({ tool, sessionID: "ses_a" },
    { args: { filePath: "/checkout/runs/w/now/capture_dummy.vlcheck.json", content: "{}" } }), /written only by scripts\/live_scene_edit\.py/);
  for (const [tool, args] of [
    ["apply_patch", { patchText: "*** Begin Patch\n*** Add File: runs/w/now/x.png.vlcheck.json\n+{}\n*** End Patch" }],
    ["multiedit", { edits: [{ filePath: "runs/w/now/verify_bake.json", oldString: "false", newString: "true" }] }],
    ["write", { filePath: ".run/local-agent-bridge/vlcheck-ledger.jsonl", content: "{}" }],
  ]) await assert.rejects(hooks["tool.execute.before"]({ tool, sessionID: "ses_a" }, { args }), /written only by/, tool);
});

test("the final pipeline summary comes from the recorded failure, across resume", async () => {
  const { mkdtempSync, writeFileSync } = await import("node:fs");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const directory = mkdtempSync(join(tmpdir(), "i4h-facts-"));
  const path = join(directory, "execution.json");
  writeFileSync(path, JSON.stringify({schema_version: 1, status: "failed", exit_status: 1,
    stages: {validate: {status: "failed"}, annotate: {status: "skipped", reason:"explicit caller selection"}},
    validation: {successes: 0, episodes: 10},
    context: {workflow:"scissor_pick_and_place",scene:"soarm_scissors",stack:"gr00t_n15",task:"gr00t_n15/scissor_pick_and_place",embodiment:"so101_scissors",trainable:"1"},
    run_dir:directory, artifacts:{datasets:["data/recording.hdf5"],verification:["validate/outputs/qa/episode_results_rank0.jsonl"]},
    checkpoint:"checkpoints/checkpoint-20",cleanup:"Visualizer deliberately left running; stop with ./stop.sh scissor_pick_and_place"}));
  const hooks = await gate();
  await hooks["tool.execute.after"]({tool: "bash", sessionID: "ses_a", args: {command: "scripts/e2e/run.sh"}},
    {output: `[e2e] result=${path}\n`});
  const output = {text: "The pipeline completed successfully! Exit status: 0."};
  await hooks["experimental.text.complete"]({sessionID: "ses_a"}, output);
  assert.match(output.text, /FAILED, exit 1; 0\/10 validation episodes succeeded/);
  assert.doesNotMatch(output.text, /completed successfully|Exit status: 0/);
  for (const detail of ["workflow=scissor_pick_and_place", "scene=soarm_scissors", "embodiment=so101_scissors", "trainable=1",
    "Dry-run: not recorded", `Run directory: ${directory}`, "annotate (explicit caller selection)", "data/recording.hdf5",
    "validate/outputs/qa/episode_results_rank0.jsonl", "Checkpoint: checkpoints/checkpoint-20", "stop with ./stop.sh"]) {
    assert.ok(output.text.includes(detail), `missing completion detail: ${detail}`);
  }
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
    ["./run.sh scissor_pick_and_place --rule-based --episodes 2", "i4h-workflow-validate"],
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

test("quoted maintained paths require skills and produce a factual failure summary", async () => {
  const hooks = await gate();
  await load(hooks, "ses_a", "i4h-workflow");
  for (const command of ['bash "./scripts/e2e/run.sh" --env scissor_pick_and_place', "'./scripts/e2e/run.sh' --skip-annotate", `bash -c '"./scripts/e2e/run.sh" --env scissor_pick_and_place'`]) {
    await assert.rejects(hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"}, {args:{command}}), /requires i4h-workflow-e2e/);
  }
  await load(hooks, "ses_a", "i4h-workflow-e2e");
  await assert.rejects(hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},
    {args:{command:'bash "./scripts/e2e/run.sh" --skip-annotate'}}), /requires explicit user authorization/);
  await hooks["tool.execute.after"]({tool:"bash",sessionID:"ses_a",args:{command:'bash "./scripts/e2e/run.sh"'}}, {output:"setup failed"});
  const output = {text:"Everything passed."};
  await hooks["experimental.text.complete"]({sessionID:"ses_a"}, output);
  assert.match(output.text, /did not complete/);
  assert.doesNotMatch(output.text, /Everything passed/);
});

test("every invocation in compound commands must satisfy its own prerequisite", async () => {
  const hooks = await gate();
  await load(hooks, "ses_a", "i4h-workflow");
  await assert.rejects(hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},
    {args:{command:'./run.sh list; "./run.sh" soarm_scissors --replay demo.hdf5'}}), /requires i4h-workflow-dataset-replay/);
  await load(hooks, "ses_a", "i4h-workflow-dataset-replay");
  await assert.rejects(hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},
    {args:{command:'./run.sh soarm_scissors --replay demo.hdf5 && ./run.sh soarm_scissors --policy'}}), /requires i4h-workflow-validate/);
});

test("read-only source inspection is allowed but cannot hide a later write", async () => {
  const hooks = await gate();
  await load(hooks, "ses_a", "i4h-workflow");
  for (const command of ["git diff -- arena/i4h_arena/scenes/example.py", "cat arena/i4h_arena/scenes/example.py"]) {
    await hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"}, {args:{command}});
  }
  for (const command of ["git diff -- arena/i4h_arena/scenes/example.py; echo bad > arena/i4h_arena/scenes/example.py",
    "git diff --output=arena/i4h_arena/scenes/example.py", "cat /tmp/example > arena/i4h_arena/scenes/example.py"]) {
    await assert.rejects(hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"}, {args:{command}}), /requires i4h-workflow-scene-edit/);
  }
});

test("skip grants do not leak into a persistent shell after revocation", async () => {
  const { spawnSync } = await import("node:child_process");
  const hooks = await gate();
  await load(hooks, "ses_a", "i4h-workflow-e2e");
  await say(hooks, 'I4H authorization: {"skip_stages":["annotate"]}');
  const granted = {args:{command:""}};
  // Use a real shell function at a quoted maintained path without running GPU stages.
  granted.args.command = 'function scripts/e2e/run.sh { test "$I4H_E2E_AUTHORIZED_SKIPS" = annotate; }; scripts/e2e/run.sh';
  await hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"}, granted);
  await say(hooks, 'I4H authorization: {"skip_stages":[]}');
  const revoked = {args:{command:'function scripts/e2e/run.sh { test -z "$I4H_E2E_AUTHORIZED_SKIPS"; }; "scripts/e2e/run.sh"'}};
  await hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"}, revoked);
  const result = spawnSync("bash", ["--noprofile", "--norc"], {
    input: `set -e\nunset I4H_E2E_AUTHORIZED_SKIPS\n${granted.args.command}\ntest -z "\u0024{I4H_E2E_AUTHORIZED_SKIPS:-}"\n${revoked.args.command}\ntest -z "\u0024{I4H_E2E_AUTHORIZED_SKIPS:-}"\n`, encoding:"utf8",
  });
  assert.equal(result.status, 0, result.stderr);
});


test("dry-run reports retain identity and distinguish planned artifacts from execution", async () => {
  const hooks = await gate();
  await hooks["tool.execute.after"]({tool:"bash",sessionID:"ses_a",args:{command:'"./scripts/e2e/run.sh" --dry-run'}},
    {output:"[e2e] env=scissor_pick_and_place scene=soarm_scissors stack=gr00t_n15 task=pick robot=so101 trainable=1\n[e2e] run_dir=/planned\n[e2e] dry run: no stages executed"});
  const output = {text:"Everything trained and validated."};
  await hooks["experimental.text.complete"]({sessionID:"ses_a"},output);
  assert.match(output.text,/env=scissor_pick_and_place/);
  assert.match(output.text,/run_dir=\/planned/);
  assert.match(output.text,/Validation: not run/);
  assert.match(output.text,/Cleanup: no stage processes started/);
  assert.doesNotMatch(output.text,/Everything trained/);
});


test("quoted command substitutions and backticks cannot bypass pipeline prerequisites or reporting", async () => {
  const hooks = await gate();
  await load(hooks, "ses_a", "i4h-workflow");
  const commands = [
    'result="$(./scripts/e2e/run.sh --env scissor_pick_and_place)"',
    'result="$(echo "$("./scripts/e2e/run.sh" --env scissor_pick_and_place)")"',
    'result="`./scripts/e2e/run.sh --env scissor_pick_and_place`"',
  ];
  for (const command of commands) {
    await assert.rejects(hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"}, {args:{command}}), /requires i4h-workflow-e2e/);
  }
  await load(hooks, "ses_a", "i4h-workflow-e2e");
  await assert.rejects(hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},
    {args:{command:'result="$(./scripts/e2e/run.sh --skip-annotate)"'}}), /requires explicit user authorization/);
  for (const command of commands) {
    await hooks["tool.execute.after"]({tool:"bash",sessionID:"ses_a",args:{command}}, {output:""});
    const output = {text:"Everything passed."};
    await hooks["experimental.text.complete"]({sessionID:"ses_a"},output);
    assert.match(output.text,/Latest pipeline request did not complete/);
    assert.doesNotMatch(output.text,/Everything passed/);
  }
});

test("pipeline grants preserve persistent exports, cd, failures and later revocation", async () => {
  const { spawnSync } = await import("node:child_process");
  const hooks = await gate();
  await load(hooks, "ses_a", "i4h-workflow-e2e");
  await say(hooks, 'I4H authorization: {"skip_stages":["annotate"]}');
  const first = {args:{command:'export VALIDATE_EPISODES=2; cd /; function scripts/e2e/run.sh { test "$I4H_E2E_AUTHORIZED_SKIPS" = annotate; }; scripts/e2e/run.sh'}};
  await hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},first);
  await say(hooks, 'I4H authorization: {"skip_stages":[]}');
  const second = {args:{command:'scripts/e2e/run.sh() { test -z "$I4H_E2E_AUTHORIZED_SKIPS" && test "$VALIDATE_EPISODES" = 2 && test "$PWD" = /; }; scripts/e2e/run.sh'}};
  await hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},second);
  const failed = {args:{command:'function scripts/e2e/run.sh { return 7; }; scripts/e2e/run.sh'}};
  await hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},failed);
  const result = spawnSync("bash", ["--noprofile", "--norc"], {input:
    `unset I4H_E2E_AUTHORIZED_SKIPS\n${first.args.command}\n` +
    `test -z "\u0024{I4H_E2E_AUTHORIZED_SKIPS:-}" || exit 31\n` +
    `test "$VALIDATE_EPISODES" = 2 && test "$PWD" = / || exit 32\n${second.args.command}\n` +
    `test $? = 0 || exit 33\n${failed.args.command}\ntest $? = 7 || exit 34\n` +
    `test -z "\u0024{I4H_E2E_AUTHORIZED_SKIPS:-}" || exit 35\n` +
    `! declare -F __i4h_execute_with_grants\n`, encoding:"utf8"});
  assert.equal(result.status,0,result.stderr);
});


test("a wrapped privileged pipeline grant remains single-use after resume", async () => {
  const command = "sudo ./scripts/e2e/run.sh --dry-run";
  const authorization = `I4H authorization: ${JSON.stringify({privileged_command:command})}`;
  const hooks = await gate();
  await load(hooks, "ses_a", "i4h-workflow-e2e");
  await say(hooks,authorization);
  const output = {args:{command}};
  await hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},output);
  const completed = toolCall("bash","completed",{command:output.args.command});
  completed.parts[0].state.output = "[e2e] dry run: no stages executed";
  const resumed = await gate({}, {ses_a:[user(authorization),toolCall("skill","completed",{name:"i4h-workflow-e2e"}),completed]});
  await assert.rejects(resumed["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},{args:{command}}),/requires explicit user authorization/);
});


test("comments and quoted heredocs are data while unquoted heredoc substitutions stay gated", async () => {
  const { spawnSync } = await import("node:child_process");
  const hooks = await gate();
  await load(hooks, "ses_a", "i4h-workflow");
  const allowed = [
    "python3 - <<'PY'\nprint(\"`\")\nprint(\"$(unfinished\")\nPY\n",
    "output=\"$(python3 - <<'PY'\nprint(\"` $(unfinished )\")\nPY\n)\"",
    "output=\"$(echo ok # literal ` $(unfinished )\n)\"",
    'cat <<"DOC"\n./scripts/e2e/run.sh --skip-annotate\n` $(unfinished\nDOC\n',
    "cat <<\\DOC\n` $(unfinished\nDOC\n",
    "cat <<-'DOC'\n\t` $(unfinished\n\tDOC\n",
    "python3 - <<'PY' # literal ` $( in a comment\nprint('ok')\nPY\n",
    "echo ok # literal ` $(unfinished ./scripts/e2e/run.sh\n",
  ];
  for (const command of allowed) {
    await hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},{args:{command}});
    const result = spawnSync("bash", ["--noprofile", "--norc", "-c", command], {encoding:"utf8"});
    assert.equal(result.status, 0, result.stderr);
  }
  for (const command of [
    'cat <<DOC\n$("./scripts/e2e/run.sh" --env scissor_pick_and_place)\nDOC\n',
    'cat <<DOC\n\'$(./scripts/e2e/run.sh --env scissor_pick_and_place)\'\nDOC\n',
    "cat <<'FIRST' <<SECOND\n` $(literal\nFIRST\n$(./scripts/e2e/run.sh)\nSECOND\n",
    "cat <<'DOC'\n` $(literal\nDOC\n./scripts/e2e/run.sh --dry-run",
    "output=\"$(cat <<'DOC'\n` $(literal\nDOC\n./scripts/e2e/run.sh --dry-run)\"",
  ]) {
    await assert.rejects(hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},{args:{command}}),/requires i4h-workflow-e2e/);
  }
  await assert.rejects(hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},
    {args:{command:"python3 - <<'PY'\nfrom pathlib import Path\nPath('arena/i4h_arena/scenes/example.py').write_text('edit')\nPY\n"}}), /requires i4h-workflow-scene-edit/);
});


test("multiline here-strings remain valid in both scanners and keep their substitutions gated", async () => {
  const { spawnSync } = await import("node:child_process");
  const hooks = await gate();
  await load(hooks, "ses_a", "i4h-workflow");
  for (const command of ["cat <<< hello\nprintf done", 'value="$(cat <<< hello\nprintf done)"',
    "cat <<'DOC' <<< hello\nliteral ` $(unfinished\nDOC\nprintf done"]) {
    await hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},{args:{command}});
    const result = spawnSync("bash", ["--noprofile", "--norc", "-c", command], {encoding:"utf8"});
    assert.equal(result.status, 0, result.stderr);
  }
  for (const command of ['cat <<< "$(./scripts/e2e/run.sh)"\nprintf done',
    'value="$(cat <<< "$(./scripts/e2e/run.sh)"\nprintf done)"']) {
    await assert.rejects(hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},{args:{command}}),/requires i4h-workflow-e2e/);
  }
});

test("one refusal authorizes all requested skips without revoking an existing selection", async () => {
  const hooks = await gate();
  await load(hooks, "ses_a", "i4h-workflow-e2e");
  await say(hooks, 'I4H authorization: {"skip_stages":["replay"]}');
  const run = () => hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},
    {args:{command:"./scripts/e2e/run.sh --skip-mimic --skip-viz --skip-replay --skip-mimic"}});
  let directive;
  await assert.rejects(run(), (error) => {
    assert.match(error.message, /skip mimic, visualize requires explicit user authorization/);
    directive = error.message.match(/I4H authorization: (\{.*\})/)[0];
    assert.deepEqual(JSON.parse(directive.slice("I4H authorization: ".length)).skip_stages,
      ["replay", "mimic", "visualize"]);
    return true;
  });
  await say(hooks, `Run the campaign with these explicit skips.\n${directive}\nKeep every failed artifact.`);
  await run();
  await say(hooks, 'I4H authorization: {"skip_stages":[]}');
  await assert.rejects(run(), /requires explicit user authorization/);
});

test("quoted authorization examples do not grant rights inside a larger prompt", async () => {
  const hooks = await gate();
  await load(hooks, "ses_a", "i4h-workflow-e2e");
  for (const text of ['An example:\n```text\nI4H authorization: {"skip_stages":["mimic"]}\n```',
    '> I4H authorization: {"skip_stages":["mimic"]}',
    'Do not send I4H authorization: {"skip_stages":["mimic"]}']) {
    await say(hooks, text);
    await assert.rejects(hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},
      {args:{command:"scripts/e2e/run.sh --skip-mimic"}}), /requires explicit user authorization/);
  }
});

test("pipeline results are scoped to one user turn, including restored sessions", async () => {
  const { mkdtempSync, writeFileSync } = await import("node:fs");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const folder = mkdtempSync(join(tmpdir(), "i4h-turn-facts-"));
  const failed = join(folder, "failed.json"), passed = join(folder, "passed.json");
  for (const [path, status, exit] of [[failed, "failed", 1], [passed, "passed", 0]]) {
    writeFileSync(path, JSON.stringify({schema_version:1,status,exit_status:exit,stages:{validate:{status}},
      validation:{successes:exit ? 0 : 1,episodes:10}}));
  }
  const completed = (path) => {
    const message = toolCall("bash", "completed", {command:"scripts/e2e/run.sh"});
    message.parts[0].state.output = `[e2e] result=${path}\n`;
    return message;
  };
  const hooks = await gate();
  await say(hooks, "Run the first campaign");
  await hooks["tool.execute.after"]({tool:"bash",sessionID:"ses_a",args:{command:"scripts/e2e/run.sh"}},
    {output:`[e2e] result=${failed}\n`});
  // Both attempts in one turn are relevant, including an earlier failure.
  await hooks["tool.execute.after"]({tool:"bash",sessionID:"ses_a",args:{command:"scripts/e2e/run.sh"}},
    {output:`[e2e] result=${passed}\n`});
  const sameTurn = {text:"Everything passed"};
  await hooks["experimental.text.complete"]({sessionID:"ses_a"}, sameTurn);
  assert.match(sameTurn.text, /FAILED/);
  assert.match(sameTurn.text, /PASSED/);

  await say(hooks, "Run a new campaign");
  await hooks["tool.execute.after"]({tool:"bash",sessionID:"ses_a",args:{command:"scripts/e2e/run.sh"}},
    {output:`[e2e] result=${passed}\n`});
  const resumed = await gate({}, {ses_a:[user("First campaign"),completed(failed),user("New campaign"),completed(passed),summary]});
  for (const current of [hooks, resumed]) {
    const output = {text:"Everything passed"};
    await current["experimental.text.complete"]({sessionID:"ses_a"},output);
    assert.match(output.text, /PASSED, exit 0; 1\/10/);
    assert.doesNotMatch(output.text, /FAILED|failed.json/);
  }
  const awaiting = await gate({}, {ses_a:[user("First campaign"),completed(failed),user("Run again")]});
  const output = {text:"No new execution yet"};
  await awaiting["experimental.text.complete"]({sessionID:"ses_a"},output);
  assert.equal(output.text,"No new execution yet");
});

test("cleanup guards allow ordinary readers and non-run cleanup", async () => {
  const hooks = await gate();
  await load(hooks);
  await load(hooks, "ses_a", "i4h-workflow-setup");
  for (const command of ['rm -f /tmp/i4h-dry-run.json', 'grep -rn "rm -rf" docs',
    'python3 -m pytest -k unlink', 'rm -rf third_party/example-internal && ./setup.sh',
    'rm -rf engine/.venv tools/cosmos/.venv', 'echo "rm -rf runs/example"',
    String.raw`python3 -c 'print("shutil.rmtree(\"runs/example\")")'`,
    "python3 - <<'PY'\n# shutil.rmtree('runs/example')\nprint(\"shutil.rmtree('runs/example')\")\nPY\n",
    "python3 -c 'import shutil; shutil.rmtree(\"/tmp/i4h-cache\")'",
    "python3 - <<'PY'\nimport shutil\nshutil.rmtree('/tmp/i4h-cache')\nPY\n"]) {
    await hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},{args:{command}});
  }
  for (const command of ['rmdir runs/example', 'unlink "runs/example/execution.json"',
    'mv -- runs/example /tmp/archive', 'bash -c "rm -rf runs/example"',
    'env rm -f runs/example/log.txt', 'RUN_DIR=runs/example; rm -rf "$RUN_DIR"',
    "python3 -c 'import shutil; path=\"runs/example\"; shutil.rmtree(path)'",
    "python3 -c 'from pathlib import Path; Path(\"runs/example/execution.json\").unlink()'",
    "python3 -c 'import os; os.rename(\"/tmp/file\", \"runs/example/execution.json\")'",
    "python3 - <<'PY'\nimport shutil\nshutil.rmtree('runs/example')\nPY\n"]) {
    await assert.rejects(hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},{args:{command}}),
      /preserve failed run artifacts/);
  }
});

test("explicit run directories stay protected across user turns and resume", async () => {
  const { mkdtempSync } = await import("node:fs");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const folder = mkdtempSync(join(tmpdir(), "i4h-custom-evidence-"));
  const hooks = await gate();
  await load(hooks, "ses_a", "i4h-workflow-e2e");
  const command = `scripts/e2e/run.sh --run-dir "${folder}/campaign"`;
  await hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},{args:{command}});
  await say(hooks, "Inspect the failed campaign");
  const resumed = await gate({}, {ses_a:[toolCall("skill"),user("Run the campaign"),
    toolCall("bash","completed",{command}),user("Inspect the failed campaign")]});
  for (const current of [hooks, resumed]) {
    await load(current);
    for (const command of [`rm -rf "${folder}/campaign"`, `mv "${folder}/campaign/log.txt" /tmp/log.txt`]) {
      await assert.rejects(current["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},{args:{command}}),
        /preserve failed run artifacts/);
    }
    await assert.rejects(current["tool.execute.before"]({tool:"write",sessionID:"ses_a"},
      {args:{filePath:`${folder}/campaign/execution.json`,content:"passed"}}), /run artifacts are preserved/);
  }
});

test("new run scripts can be written while existing evidence and the ledger stay protected", async () => {
  const { mkdtempSync, mkdirSync, writeFileSync, readFileSync } = await import("node:fs");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const folder = join(mkdtempSync(join(tmpdir(), "i4h-script-evidence-")), "runs", "example");
  mkdirSync(folder, {recursive:true});
  const evidence = join(folder, "failed.log");
  writeFileSync(evidence,"preserve this failure");
  const hooks = await gate();
  await load(hooks);
  await hooks["tool.execute.before"]({tool:"write",sessionID:"ses_a"},
    {args:{filePath:join(folder,"edit_cube.py"),content:"print('new script')"}});
  await hooks["tool.execute.before"]({tool:"apply_patch",sessionID:"ses_a"},
    {args:{patchText:`*** Add File: ${folder}/new_check.json\n+{}`}});
  for (const [tool, args] of [["write",{filePath:evidence,content:"success"}],
    ["edit",{filePath:evidence,oldString:"failure",newString:"success"}],
    ["apply_patch",{patchText:`*** Delete File: ${evidence}`}],
    ["write",{filePath:join(folder,"execution.json"),content:"{}"}]]) {
    await assert.rejects(hooks["tool.execute.before"]({tool,sessionID:"ses_a"},{args}), /run artifacts are preserved/);
  }
  assert.equal(readFileSync(evidence,"utf8"),"preserve this failure");
});

test("supported --mode spellings require the same skills as their shortcut flags", async () => {
  for (const [mode, skill] of [["policy","i4h-workflow-validate"], ["rule-based","i4h-workflow-validate"],
    ["demo","i4h-workflow-validate"], ["replay","i4h-workflow-dataset-replay"], ["teleop","i4h-workflow-dataset-teleop"]]) {
    const hooks = await gate();
    await load(hooks);
    for (const option of [`--mode ${mode}`,`--mode=${mode}`]) {
      const command = `./run.sh scissor_pick_and_place ${option}`;
      await assert.rejects(hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},{args:{command}}),
        new RegExp(`requires ${skill}`));
      const permitted = await gate();
      await load(permitted,"ses_a",skill);
      await permitted["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},{args:{command}});
    }
  }
});

test("recursive cleanup and relocation cannot remove a protected campaign through its parent", async () => {
  const { mkdtempSync, mkdirSync, writeFileSync, readFileSync } = await import("node:fs");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const parent = mkdtempSync(join(tmpdir(), "i4h-parent-evidence-"));
  const campaign = join(parent,"campaign"), ledger = join(campaign,"execution.json");
  mkdirSync(campaign);
  writeFileSync(ledger,'{"status":"failed"}');
  const hooks = await gate();
  await load(hooks,"ses_a","i4h-workflow-e2e");
  await hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},
    {args:{command:`scripts/e2e/run.sh --run-dir "${campaign}"`}});
  for (const command of [`rm -rf "${parent}"`, `rm --recursive --force "${parent}"`,
    `mv "${parent}" "${parent}-archive"`,
    `python3 -c 'import shutil; shutil.rmtree("${parent}")'`]) {
    await assert.rejects(hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},{args:{command}}),
      /preserve failed run artifacts/);
  }
  await hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},
    {args:{command:`rm -rf "${parent}/unrelated-cache"`}});
  assert.equal(readFileSync(ledger,"utf8"),'{"status":"failed"}');
});

test("subshell, substitution and pipeline directories do not replace the persistent shell directory", async () => {
  const { mkdtempSync, mkdirSync, writeFileSync, readFileSync } = await import("node:fs");
  const { spawnSync } = await import("node:child_process");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const { RunEvidence } = await import("./run-evidence.js");
  const parent = mkdtempSync(join(tmpdir(), "i4h-scope-evidence-"));
  const campaign = join(parent,"campaign"), outside = join(parent,"outside");
  mkdirSync(join(campaign,"logs"),{recursive:true});
  mkdirSync(outside);
  const ledger = join(campaign,"logs","failure.log");
  writeFileSync(ledger,"failed campaign");
  for (const command of ['(cd /)', '(cd /; (cd /tmp))', 'value="$(cd /; pwd)"',
    'value=`cd /; pwd`', "bash -c 'cd /'", "sh -c 'cd /'", 'cd / | cat', 'cd / |& cat', 'printf x | (cd /)',
    'cd / & wait', 'cat <<DOC | (cd /)\ntext\nDOC\n']) {
    const evidence = new RunEvidence();
    evidence.record(`[e2e] run_dir=${campaign}`);
    assert.equal(evidence.inspect(`cd "${campaign}"`),false);
    assert.equal(evidence.inspect(command),false);
    const actual = spawnSync("bash",["--noprofile","--norc","-c",`${command}\npwd`],{cwd:campaign,encoding:"utf8"});
    assert.equal(actual.status,0,actual.stderr);
    assert.equal(evidence.cwd,actual.stdout.trim().split("\n").at(-1),command);
    assert.equal(evidence.inspect("rm -rf logs"),true,command);
    assert.equal(evidence.inspect(`cd "${outside}"`),false);
    assert.equal(evidence.inspect("rm -rf logs"),false,"a real top-level cd must still take effect");
  }
  // The nested command must be checked at its invocation's directory, before
  // a later parent command changes that directory.
  const evidence = new RunEvidence();
  evidence.record(`[e2e] run_dir=${campaign}`);
  assert.equal(evidence.inspect(`cd "${campaign}"; bash -c 'rm -rf logs'; cd "${outside}"`),true);
  for (const suffix of ["2>/dev/null", "&>/dev/null", "2>&1", ">|/dev/null"]) {
    const evidence = new RunEvidence();
    evidence.record(`[e2e] run_dir=${campaign}`);
    evidence.inspect(`cd "${campaign}"`);
    const command = `cd "${outside}" ${suffix}`;
    assert.equal(evidence.inspect(command),false);
    const actual = spawnSync("bash",["--noprofile","--norc","-c",`${command}\npwd`],{cwd:campaign,encoding:"utf8"});
    assert.equal(actual.status,0,actual.stderr);
    assert.equal(evidence.cwd,actual.stdout.trim(),command);
    assert.equal(evidence.inspect("rm -rf logs"),false,command);
  }
  assert.equal(readFileSync(ledger,"utf8"),"failed campaign");
});

test("cleanup globs protect campaigns while literal wildcards and unrelated patterns stay usable", async () => {
  const { mkdtempSync, mkdirSync, writeFileSync, readFileSync } = await import("node:fs");
  const { spawnSync } = await import("node:child_process");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const parent = mkdtempSync(join(tmpdir(), "i4h-glob-evidence-"));
  const campaign = join(parent,"campaign"), ledger = join(campaign,"execution.json");
  mkdirSync(campaign);
  writeFileSync(ledger,'{"status":"failed"}');
  const hooks = await gate();
  await load(hooks,"ses_a","i4h-workflow-e2e");
  await hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},
    {args:{command:`scripts/e2e/run.sh --run-dir="${campaign}"`}});
  for (const pattern of ["camp*","cam?aign","[cp]ampaign","[!x]ampaign","{campaign,cache}","**/campaign",
    "[[:alpha:]]*", "campaig{m..o}"]) {
    const expanded = spawnSync("bash",["--noprofile","--norc","-c",`shopt -s globstar; printf '%s\\n' ${pattern}`],
      {cwd:parent,encoding:"utf8"});
    assert.equal(expanded.status,0,expanded.stderr);
    assert.ok(expanded.stdout.split("\n").includes("campaign"),pattern);
    await assert.rejects(hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},
      {args:{command:`rm -rf ${parent}/${pattern}`}}), /preserve failed run artifacts/);
  }
  for (const command of [`rm -rf ${parent}/cache*`, `rm -rf ${parent}/[xy]ampaign`,
    `rm -rf "${parent}/camp*"`, `rm -rf ${parent}/camp\\*`]) {
    await hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},{args:{command}});
  }
  const defaultRuns = join(parent,"default","runs");
  mkdirSync(defaultRuns,{recursive:true});
  writeFileSync(join(defaultRuns,"failure.log"),"failed");
  await assert.rejects(hooks["tool.execute.before"]({tool:"bash",sessionID:"ses_a"},
    {args:{command:`rm -rf ${defaultRuns.slice(0,-2)}*`}}), /preserve failed run artifacts/);
  assert.equal(readFileSync(ledger,"utf8"),'{"status":"failed"}');
});

test("glob inspection treats substitutions as data and ignores Bash startup hooks", async () => {
  const { mkdtempSync, writeFileSync, existsSync } = await import("node:fs");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const { RunEvidence } = await import("./run-evidence.js");
  const parent = mkdtempSync(join(tmpdir(),"i4h-glob-data-"));
  const probe = join(parent,"must-not-exist"), startup = join(parent,"startup.sh");
  writeFileSync(startup,`touch '${probe}'\n`);
  const prior = process.env.BASH_ENV;
  process.env.BASH_ENV = startup;
  try {
    const evidence = new RunEvidence();
    evidence.variables.set("TARGET",`${parent}/$(touch ${probe})camp*`);
    assert.equal(evidence.inspect("rm -rf $TARGET"),false);
    assert.equal(existsSync(probe),false);
  } finally {
    if (prior === undefined) delete process.env.BASH_ENV;
    else process.env.BASH_ENV = prior;
  }
});

test("bridge.sh bake takes the user's own words from this turn (NVBug 7083316)", async () => {
  const hooks = await gate();
  await load(hooks, "ses_a", "i4h-workflow-scene-edit");
  const bash = (command) => hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args: { command } });
  await say(hooks, "Save the scene and authored pose into the owning source, then stop. Reopen in a fresh simulator process.");
  await bash('./local-agent/bridge.sh bake g1_pose "Save the scene and authored pose into the owning source, then stop."');
  await bash("./local-agent/bridge.sh bake g1_pose 'Save the scene and authored pose into the owning source, then stop. " +
    "Reopen in a fresh simulator process.'");
  // WF-AI-078 at afcd077e: the next prompt asked to leave the bridge running; the agent reused an earlier request, then
  // wrote its own.
  // WF-AI-023 at ebd4c5e1: OpenCode kept the prompt wrapped in quotes with its inner quotes escaped; the quoted
  // instruction and the whole message both count, other words do not.
  await say(hooks, String.raw`"Edit my_workflow live: add a surgical table and a room camera from the perspective view, ` +
    String.raw`check it visually, then \"Bake all changes and stop.\""`);
  await bash('./local-agent/bridge.sh bake my_workflow "Bake all changes and stop."');
  await bash('./local-agent/bridge.sh bake my_workflow "Edit my_workflow live: add a surgical table and a room camera ' +
    'from the perspective view, check it visually, then Bake all changes and stop."');
  await assert.rejects(bash('./local-agent/bridge.sh bake my_workflow "then bake all changes and stop"'), /user's own words/);
  // WF-AI-023 at 8777325e: the request quoted without its first words was refused four times; the refusal now names it
  await assert.rejects(bash('./local-agent/bridge.sh bake my_workflow "add a surgical table, then Bake all changes and stop."'),
    /The user did ask for it\. Run: \.\/local-agent\/bridge\.sh bake my_workflow "bake all changes and stop\."/);
  await bash('./local-agent/bridge.sh bake my_workflow "bake all changes and stop."');
  await say(hooks, "Edit my_workflow live.\n  - Add a surgical table.\n  - Bake all changes and stop.");
  await assert.rejects(bash('./local-agent/bridge.sh bake my_workflow "Add a table and bake"'), /bake my_workflow "bake all changes and stop\."/);
  await bash('./local-agent/bridge.sh bake my_workflow "- bake all changes and stop."');
  for (const message of ["Add a cube. Do not save it.", "Add a cube without baking it.", "Add a cube. Should we save it?", "Add a cube."]) {
    await say(hooks, message);
    await assert.rejects(bash('./local-agent/bridge.sh bake my_workflow "Bake it."'), (error) =>
      /stay live-only: report and wait/.test(error.message) && !/did ask/.test(error.message), message);
  }
  await say(hooks, "Save it?");
  await assert.rejects(bash('./local-agent/bridge.sh bake my_workflow "Save it."'), /stay live-only/);
  await say(hooks, 'Do not "Bake it." yet; add a box.');
  await assert.rejects(bash('./local-agent/bridge.sh bake my_workflow "Bake it."'), /user's own words/);
  await say(hooks, "Work in the workflow franka_pose. Create a scene with a table. Leave the bridge running and report the joints.");
  for (const words of ["Save the scene and authored pose into the owning source, then stop.",
    "Persist the current live scene edits including franka robot, room camera, and surgical table", "save",
    "Leave the bridge"]) {
    await assert.rejects(bash(`./local-agent/bridge.sh bake franka_pose "${words}"`), /user's own words/, words);
  }
});

test("a live scene's sources change only through the user's bake (NVBug 7083316)", async (t) => {
  const { mkdtempSync, mkdirSync, writeFileSync } = await import("node:fs");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const root = mkdtempSync(join(tmpdir(), "scene-guard-"));
  mkdirSync(join(root, ".run/local-agent-bridge"), { recursive: true });
  mkdirSync(join(root, "arena/i4h_arena/scenes/manifest"), { recursive: true });
  for (const scene of ["franka_pose", "hospital"]) writeFileSync(join(root, ".run/local-agent-bridge", `${scene}.pid`), `${process.pid}\n`);
  writeFileSync(join(root, "arena/i4h_arena/scenes/franka_pose.py"), "AUTHORED_ITEMS: tuple = ()\n");
  writeFileSync(join(root, "arena/i4h_arena/scenes/hospital.py"), "class Hospital: pass\n");
  writeFileSync(join(root, "arena/i4h_arena/scenes/stopped.py"), "class Stopped: pass\n");
  const hooks = await gate();
  await load(hooks, "ses_a", "i4h-workflow-scene-edit");
  const run = (tool, args) => hooks["tool.execute.before"]({ tool, sessionID: "ses_a" }, { args: { workdir: root, ...args } });
  await request(hooks, "Pose the arm differently and leave the bridge running.");
  await assert.rejects(run("edit", { filePath: join(root, "arena/i4h_arena/scenes/hospital.py") }), /not asked to bake/);
  await assert.rejects(run("bash", { command: "sed -i s/a/b/ arena/i4h_arena/scenes/manifest/hospital.yaml" }), /not asked to bake/);
  await assert.rejects(run("bash", { command: "python3 <<'EOF'\nopen('arena/i4h_arena/scenes/franka_pose.py','w')\nEOF" }), /scaffold/);
  await run("bash", { command: "cat arena/i4h_arena/scenes/hospital.py" });
  await assert.rejects(run("edit", { filePath: join(root, "arena/i4h_arena/assets/hospital.py") }), /not asked to bake/);
  await run("edit", { filePath: join(root, "arena/i4h_arena/scenes/stopped.py") });  // not open live, and no scene of its own
  await request(hooks, "Bake all changes and stop.");
  const bake = async (scene, output = `bridge: bake authorized for scene=${scene} by: Bake all changes and stop.`, exit = 0) => {
    const command = `./local-agent/bridge.sh bake ${scene} "Bake all changes and stop."`;
    await run("bash", { command });
    await hooks["tool.execute.after"]({ tool: "bash", sessionID: "ses_a", args: { command } }, { output, metadata: { exit } });
  };
  // a bake that bridge.sh refused opens nothing, also behind a pipe
  await bake("hospital", "bridge: no managed session for hospital; there is no live edit to bake", 0);
  await assert.rejects(run("edit", { filePath: join(root, "arena/i4h_arena/scenes/hospital.py") }), /not asked to bake/);
  await bake("hospital");
  await run("edit", { filePath: join(root, "arena/i4h_arena/scenes/hospital.py") });  // the documented bake turn
  await bake("franka_pose");
  await assert.rejects(run("write", { filePath: join(root, "arena/i4h_arena/scenes/franka_pose.py") }), /apply_authored_snapshot/);
  await run("bash", { command: "arena/.venv/bin/python scripts/apply_authored_snapshot.py franka_pose runs/franka_pose/now/live_scene.json" });
});

test("an edit request does not reach the sources before a live session is open (NVBug 7083316)", async () => {
  const { mkdtempSync, mkdirSync, writeFileSync } = await import("node:fs");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const root = mkdtempSync(join(tmpdir(), "scene-guard-"));
  mkdirSync(join(root, "arena/i4h_arena/scenes/manifest"), { recursive: true });
  writeFileSync(join(root, "arena/i4h_arena/scenes/manifest/my_workflow.yaml"), "id: my_workflow\n");
  const sources = ["scenes/my_workflow.py", "scenes/manifest/my_workflow.yaml", "assets/my_workflow.py"]
    .map((path) => `arena/i4h_arena/${path}`);
  const session = async (...skills) => {
    const hooks = await gate();
    for (const skill of ["i4h-workflow-scene-edit", ...skills]) await load(hooks, "ses_a", skill);
    const run = (tool, args) => hooks["tool.execute.before"]({ tool, sessionID: "ses_a" }, { args: { workdir: root, ...args } });
    return { hooks, run };
  };
  const refused = /not asked to change my_workflow's sources/;
  // WF-AI-053 at v0.9.0 and v0.10.0-rc4: the prompt, and the files the agent wrote
  const { hooks, run } = await session("i4h-workflow-create");
  for (const text of ["Add a blue cube to my_workflow.", '"Add a blue cube to my_workflow."',
    "Move the table 20 cm left in my_workflow. Do not save it.", "Add a lamp, leave the source unchanged.",
    "Add a lamp without baking."]) {
    await say(hooks, text);
    for (const path of sources) {
      await assert.rejects(run("edit", { filePath: join(root, path) }), refused, `${text} ${path}`);
      await assert.rejects(run("bash", { command: `sed -i s/a/b/ ${path}` }), refused, `${text} ${path}`);
      await assert.rejects(run("bash", { command: `echo x >> ${path}` }), refused, `${text} ${path}`);
      await assert.rejects(run("bash", { command: `python3 - <<'EOF'\nopen('${path}','w').write('')\nEOF` }), refused);
      // reading, testing and undoing stay possible
      for (const command of [`cat ${path}`, `git diff -- ${path}`, `git checkout -- ${path}`, `ruff check ${path}`,
        `cp ${path} /tmp/backup`, `sed -n 1,20p ${path}`]) await run("bash", { command });
    }
  }
  await request(hooks, "Add a blue cube to my_workflow.");
  await run("edit", { filePath: join(root, "arena/i4h_arena/assets/authored_scene.py") });  // shared: no scene's own source
  // the user asks for the source, or for work that lives there
  for (const text of ["Bake all changes and stop.", "Edit my_workflow offline: add a blue cube.",
    "Add a blue cube to my_workflow without live mode.", "Add the cube in arena/i4h_arena/assets/my_workflow.py.",
    "Add a rule-based Task to my_workflow.", "Do not start a video; add a blue cube and save it."]) {
    await request(hooks, text);
    for (const path of sources) await run("edit", { filePath: join(root, path) });
  }
  // a scene created in this turn is being authored; the next turn's edit request is live again
  await request(hooks, "Create my_workflow with a table and a robot.");
  const command = "./scripts/create_blank_environment.py my_workflow --specialty hospital-automation-robotics";
  await assert.rejects(run("edit", { filePath: join(root, sources[0]) }), refused);
  await run("bash", { command });
  await hooks["tool.execute.after"]({ tool: "bash", sessionID: "ses_a", args: { command } }, { output: "", metadata: { exit: 0 } });
  await run("edit", { filePath: join(root, sources[0]) });
  await say(hooks, "Add a blue cube to my_workflow.");
  await assert.rejects(run("edit", { filePath: join(root, sources[0]) }), refused);
  // only a skill whose own work is in the sources lifts the guard; checking the scene does not
  const { readdirSync } = await import("node:fs");
  const own = new Set(["i4h-workflow-train-rl", "i4h-workflow-profile"]);
  const names = readdirSync(new URL("../../skills/", import.meta.url)).filter((name) => name.startsWith("i4h-"));
  assert.ok(names.includes("i4h-workflow-validate") && [...own].every((name) => names.includes(name)));
  for (const name of names) {
    const other = await session(name);
    await request(other.hooks, "Add a blue cube to my_workflow.");
    const edit = other.run("edit", { filePath: join(root, sources[0]) });
    await assert.rejects(edit, refused, name);  // loaded for an earlier request
    await load(other.hooks, "ses_a", name);
    const again = other.run("edit", { filePath: join(root, sources[0]) });
    await (own.has(name) ? again : assert.rejects(again, refused, name));
  }
});

test("a scene-edit turn's reply ends with the record of what the helpers printed (NVBug 7074730)", async () => {
  const hooks = await gate();
  await load(hooks, "ses_a", "i4h-workflow-scene-edit");
  await say(hooks, "Add a surgical table, check it visually, then bake all changes and stop.");
  const ran = async (command, output, exit = 0) => {
    await hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args: { command } });
    await hooks["tool.execute.after"]({ tool: "bash", sessionID: "ses_a", args: { command } }, { output, metadata: { exit } });
  };
  await ran("./local-agent/bridge.sh status my_workflow", "bridge: ready scene=my_workflow pid=7 port=8226");
  await ran("arena/.venv/bin/python scripts/live_scene_edit.py add-cube --prim-path /World/G --position -1,0,0",
    "live_scene_edit.py add-cube: error: argument --color", 2);
  // WF-AI-023 (Dec-20): help pages and a redirect were listed as edits
  await ran("arena/.venv/bin/python scripts/live_scene_edit.py add-known-asset --help 2>&1", "usage: live_scene_edit.py add-known-asset");
  await ran("arena/.venv/bin/python scripts/live_scene_edit.py activate-camera 2>&1", "error: --prim-path is required", 2);
  await ran("arena/.venv/bin/python scripts/live_scene_edit.py add-known-asset --asset surgical_table --prim-path /World/envs/env_0/T",
    "live_edit_complete prim=/World/envs/env_0/T");
  await ran("arena/.venv/bin/python scripts/live_scene_edit.py add-known-asset --asset surgical_table --prim-path /World/envs/env_0/U",
    "Error: Timeout after 120.0s waiting for response\nadd-known-asset: Kit did not answer within 120 s, so this edit's outcome is unknown: Kit may still apply it.", 1);
  await ran("arena/.venv/bin/python scripts/live_scene_edit.py capture-viewport --output-path runs/w/v.png --check 'Table?'",
    "vlcheck verdict: Yes, a surgical table is visible.\nvlcheck_record=runs/w/v.png.vlcheck.json");
  // WF-AI-023 (Dec-19): the model adds 2>&1; the record quotes the words bridge.sh got, not the redirect
  await ran('./local-agent/bridge.sh bake my_workflow "Add a surgical table, check it visually, then bake all changes and stop." 2>&1',
    "bridge: bake authorized for scene=my_workflow");
  await ran("arena/.venv/bin/python scripts/apply_authored_snapshot.py my_workflow runs/w/live_scene.json",
    "apply_authored_snapshot applied: 1 authored items to arena/i4h_arena/scenes/my_workflow.py");
  await ran("cd arena && uv run pytest tests/test_scene.py -q", "9 passed", 0);
  // the skill's own validation (SKILL.md "Validate"): the light suite and a rule-based rollout (Greptile on #440)
  await load(hooks, "ses_a", "i4h-workflow-validate");
  await ran("python3 scripts/run_tests.py --suite light", "light: 42 passed", 0);
  await ran('./run.sh my_workflow --rule-based --episodes 1 --run-dir "$I4H_RUN_DIR"', "...\n1/1 episodes succeeded", 0);
  await ran("./run.sh list", "my_workflow  rule-based", 0);  // only prints: no rollout
  await ran("./local-agent/run.sh status", "model: ready", 0);  // the agent launcher: no rollout
  await ran("arena/.venv/bin/python scripts/live_scene_edit.py verify-bake --workflow my_workflow --snapshot runs/w/live_scene.json --check 'Same?'",
    "bake_joints Robot: the 7 joints measured live and after reopening match (largest difference 0.000001 at j)\nbake_visual /World/envs/env_0/Cam: MATCH\nbake_checks 1 of 1 cameras compared with a current live picture; unverified (missing, deferred or stale): none\nverify_bake passed items=1 mismatches=0 report=runs/x/verify_bake.json");
  await ran("./local-agent/bridge.sh stop my_workflow", "bridge: stopped scene=my_workflow");
  const output = { text: "Done: the table is baked." };
  await hooks["experimental.text.complete"]({ sessionID: "ses_a" }, output);
  for (const line of ["Skills used: i4h-workflow-scene-edit", "bridge: ready scene=my_workflow",
    "Edits applied live: add-known-asset /World/envs/env_0/T; failed (inspect before the next edit, part of one may show): add-cube /World/G; activate-camera; timed out, outcome unknown (inspect it): add-known-asset /World/envs/env_0/U",
    "authorized by the user's words", "apply_authored_snapshot applied: 1 authored items",
    "pytest tests/test_scene.py -q (passed; exit 0; 9 passed)", "vlcheck verdict: Yes, a surgical table is visible.",
    "bake_joints Robot: the 7 joints measured live and after reopening match", "verify_bake passed items=1", "python3 scripts/run_tests.py --suite light (result not known; exit 0)",
    "Dynamic rollout: ./run.sh my_workflow --rule-based --episodes 1 --run-dir $I4H_RUN_DIR (exit 0; 1/1 episodes succeeded).",
    "bridge: stopped scene=my_workflow",
    "Live visual and camera checks (vlcheck): vlcheck verdict: Yes",
    "Persisted visual checks (verify-bake --check): bake_visual /World/envs/env_0/Cam: MATCH | bake_checks 1 of 1 cameras compared with a current live picture; unverified (missing, deferred or stale): none.", "Unresolved mismatches: none recorded"]) assert.ok(output.text.includes(line), line);
  assert.ok(output.text.includes('authorized by the user\'s words "Add a surgical table, check it visually, then bake all changes and stop.".'));
  assert.ok(!output.text.includes("2>&1"));
  assert.ok(output.text.startsWith("Done: the table is baked.\n\nScene-edit record"));
  await hooks["experimental.text.complete"]({ sessionID: "ses_a" }, output);  // once per reply
  assert.equal(output.text.split("Scene-edit record").length, 2);
  assert.ok(!output.text.includes("./run.sh list") && !output.text.includes("local-agent/run.sh status"));
  // a record the model wrote under the same header is replaced by the helpers' (Greptile on #440)
  const forged = { text: "Done.\n\nScene-edit record (from this turn's helper output):\n- verify-bake: verify_bake passed items=9.\n- Unresolved mismatches: none." };
  await hooks["experimental.text.complete"]({ sessionID: "ses_a" }, forged);
  assert.ok(forged.text.startsWith("Done.\n\nScene-edit record"));
  assert.equal(forged.text.split("Scene-edit record").length, 2);
  assert.ok(!forged.text.includes("items=9") && forged.text.includes("verify_bake passed items=1"));
  await say(hooks, "What is this workflow for?");  // a turn without scene helpers gets no record
  const plain = { text: "It trains a policy." };
  await hooks["experimental.text.complete"]({ sessionID: "ses_a" }, plain);
  assert.equal(plain.text, "It trains a policy.");
});

test("the scene-edit record names the sources that changed on disk, whatever changed them (NVBug 7074730)", async () => {
  const { mkdirSync, mkdtempSync, rmSync, writeFileSync } = await import("node:fs");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const root = mkdtempSync(join(tmpdir(), "i4h-record-"));
  const scenes = join(root, "arena/i4h_arena/scenes");
  mkdirSync(join(scenes, "manifest"), { recursive: true });
  writeFileSync(join(scenes, "my_workflow.py"), "task = None\n");
  writeFileSync(join(scenes, "manifest/my_workflow.yaml"), "dof: 50\n");
  const cwd = process.cwd();
  process.chdir(root);
  try {
    const hooks = await gate();
    await load(hooks, "ses_a", "i4h-workflow-scene-edit");
    const record = async (stored = hooks) => {
      const command = "./local-agent/bridge.sh status my_workflow";
      await stored["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args: { command } });
      await stored["tool.execute.after"]({ tool: "bash", sessionID: "ses_a", args: { command } },
        { output: "bridge: no managed session for my_workflow", metadata: { exit: 0 } });
      const output = { text: "Done." };
      await stored["experimental.text.complete"]({ sessionID: "ses_a" }, output);
      return output.text;
    };
    // WF-AI-004 at 974917f0, second turn: the scene class was changed with the edit tool
    await say(hooks, "Give the scene a reach task.");
    writeFileSync(join(scenes, "my_workflow.py"), "task = Reach()\n");
    mkdirSync(join(root, "arena/i4h_arena/envcfg"));
    writeFileSync(join(root, "arena/i4h_arena/envcfg/reach.py"), "class Reach: ...\n");
    let text = await record();
    assert.ok(text.includes("Owning sources: changed on disk in this turn: arena/i4h_arena/envcfg/reach.py, arena/i4h_arena/scenes/my_workflow.py."), text);
    assert.ok(text.includes("not requested in this turn; sources changed without a bake") && !text.includes("sources unchanged"), text);
    // the next turn starts from the files as they are now
    await say(hooks, "Add a blue cube.");
    text = await record();
    assert.ok(text.includes("no live edit in this turn, sources unchanged") && text.includes("Owning sources: none changed on disk in this turn."), text);
    rmSync(join(scenes, "manifest/my_workflow.yaml"));
    text = await record();
    assert.ok(text.includes("changed on disk in this turn: arena/i4h_arena/scenes/manifest/my_workflow.yaml."), text);
    // a bake: what changed before it was authorized is told apart, and a refused one is no starting point
    for (const early of [false, true]) {
      await say(hooks, "Bake all changes.");
      const bake = async (output) => {
        const args = { command: './local-agent/bridge.sh bake my_workflow "Bake all changes."' };
        await hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args });
        await hooks["tool.execute.after"]({ tool: "bash", sessionID: "ses_a", args }, { output, metadata: { exit: 0 } });
      };
      await bake("bridge: bake refused");
      if (early) writeFileSync(join(root, "arena/i4h_arena/envcfg/reach.py"), "class Reach: early\n");
      await bake("bridge: bake authorized for scene=my_workflow");
      writeFileSync(join(scenes, "my_workflow.py"), `task = Baked(${early})\n`);
      text = await record();
      assert.ok(text.includes(early ? "; NOT only during the bake: changed before it: arena/i4h_arena/envcfg/reach.py." :
        "; none had changed when the bake started."), text);
      const verify = async (after = "") => {
        const args = { command: `arena/.venv/bin/python scripts/live_scene_edit.py verify-bake --workflow my_workflow${after}` };
        await hooks["tool.execute.after"]({ tool: "bash", sessionID: "ses_a", args }, { output: "verify_bake passed items=1", metadata: { exit: 0 } });
        return record();
      };
      if (early) continue;
      assert.ok((await verify()).includes("; none changed after verify-bake; so they changed only during the bake."));
      assert.ok(!(await verify(" && touch x.py")).includes("after verify-bake"));  // what ran after it is not known
      await verify();
      writeFileSync(join(scenes, "my_workflow.py"), "task = Later()\n");
      text = await record();
      assert.ok(text.includes("NOT only during the bake: changed after verify-bake: arena/i4h_arena/scenes/my_workflow.py.") && !text.includes("so they"), text);
    }
    for (const first of ["ruff format arena", "./local-agent/bridge.sh status my_workflow && ruff format arena"]) {
      await say(hooks, "Bake all changes.");  // a command before the bake in one call may have changed them: nothing is claimed
      const args = { command: `${first} && ./local-agent/bridge.sh bake my_workflow "Bake all changes."` };
      await hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args });
      writeFileSync(join(scenes, "my_workflow.py"), `task = Formatted(${first.length})\n`);
      await hooks["tool.execute.after"]({ tool: "bash", sessionID: "ses_a", args }, { output: "bridge: bake authorized for scene=my_workflow", metadata: { exit: 0 } });
      text = await record();
      assert.ok(!text.includes("during the bake") && !text.includes("when the bake started"), text);
    }
    // OpenCode restarted within the turn: the start was not seen, so nothing is claimed
    const resumed = await gate({}, { ses_a: [user("Add a blue cube."), toolCall("skill")] });
    text = await record(resumed);
    assert.ok(text.includes("changes on disk not checked") && !text.includes("sources unchanged"), text);
  } finally {
    process.chdir(cwd);
    rmSync(root, { recursive: true, force: true });
  }
});

test("a first load of the general skill gets the routing rows once, then runs (NVBug 7184853)", async () => {
  // WF-AI-004 and WF-AI-023 at 974917f0: an edit request started with i4h-workflow, whose orientation permits reads
  const hooks = await gate();
  const first = (session = "ses_a", name = "i4h-workflow", from = hooks) =>
    from["tool.execute.before"]({ tool: "skill", sessionID: session, callID: "c" }, { args: { name } });
  await assert.rejects(first(), (error) => {
    assert.match(error.message, /Edit a Scene, camera, task contract, or success rule: i4h-workflow-scene-edit/);
    assert.doesNotMatch(error.message, /: i4h-workflow$/m);
    assert.match(error.message, /If none matches, or the user asks for an overview, repeat this call/);
    return true;
  });
  await assert.rejects(call(hooks, "read"), /no repository skill is loaded/);  // the refused load does not count
  await first();  // an overview request: the repeated call runs
  await load(hooks, "ses_a", "i4h-workflow");
  await call(hooks, "read");
  await first("ses_b", "i4h-workflow-scene-edit");  // a task skill is never held back
  await load(hooks, "ses_c", "i4h-workflow-scene-edit");
  await first("ses_c");  // the general skill beside a loaded task skill is not either
  const resumed = await gate({}, { ses_d: [user("Overview?"), toolCall("skill", "completed", { name: "i4h-workflow" })] });
  await first("ses_d", "i4h-workflow", resumed);
  const child = await gate({ ses_child: "ses_parent" }, { ses_parent: [user("Edit"), toolCall("skill")] });
  await first("ses_child", "i4h-workflow", child);
  process.env.I4H_AGENT_SKILL_GATE = "0";
  try {
    const off = await I4hSkillGate({ client: client() });
    await first("ses_e", "i4h-workflow", off);
  } finally {
    delete process.env.I4H_AGENT_SKILL_GATE;
  }
});

test("a scene-edit record the model wrote without running a helper is removed (NVBug 7074730)", async () => {
  // WF-AI-004 at 974917f0, turn 9: no helper ran, yet the reply ended with a record of its own
  const hooks = await gate();
  await load(hooks, "ses_a", "i4h-workflow-scene-edit");
  await say(hooks, "Add a rule-based mode.");
  const output = { text: "Modes added.\n\nScene-edit record (from this turn's helper output):\n- verify-bake: verify_bake passed items=9.\n  report=x\n\n- Unresolved mismatches: none.\n\nNext: train the policy." };
  await hooks["experimental.text.complete"]({ sessionID: "ses_a" }, output);
  assert.equal(output.text, "Modes added.\n\nScene-edit record: none, no scene-edit helper ran in this turn.\n\nNext: train the policy.");
  await hooks["experimental.text.complete"]({ sessionID: "ses_a" }, output);
  assert.equal(output.text.split("Scene-edit record").length, 2);
});

test("the scene-edit record says when a bake the user asked for was not recorded (NVBug 7074730)", async () => {
  const hooks = await gate();
  await load(hooks, "ses_a", "i4h-workflow-scene-edit");
  const reply = async () => {
    const command = "./local-agent/bridge.sh stop my_workflow";
    await hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args: { command } });
    await hooks["tool.execute.after"]({ tool: "bash", sessionID: "ses_a", args: { command } },
      { output: "bridge: stopped scene=my_workflow", metadata: { exit: 0 } });
    const output = { text: "Done." };
    await hooks["experimental.text.complete"]({ sessionID: "ses_a" }, output);
    return output.text;
  };
  await say(hooks, "Add a table. Bake all changes and stop.");
  assert.match(await reply(), /Persistence: the user asked \("bake all changes and stop\."\), but no bake was recorded/);
  await say(hooks, "Add a table. Do not save it.");
  assert.match(await reply(), /Persistence: not requested in this turn/);
});

test("a new request that changes sources loads the scene-edit skill again (NVBug 7184853)", async () => {
  // WF-AI-004 at caf51fee: turn 7 wrote envcfg/my_workflow.py with the skill last read in turn 6
  const stored = [user("Edit my_workflow live."), toolCall("skill")];
  const hooks = await gate({ child: "ses_a" }, { ses_a: stored });
  const edit = (path, sessionID = "ses_a") =>
    hooks["tool.execute.before"]({ tool: "edit", sessionID }, { args: { filePath: path } });
  await say(hooks, "Add these run modes to my_workflow: rule-based.");
  await call(hooks, "read");  // reading goes on with the earlier load
  await hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" },
    { args: { command: "arena/.venv/bin/python scripts/live_scene_edit.py inspect --prim-path /World" } });
  await assert.rejects(edit("workflows/hospital-automation-robotics/my_workflow.yaml"), /new user request .* Load i4h-workflow-scene-edit again/);
  await edit("docs/notes.md");
  await load(hooks);
  await edit("workflows/hospital-automation-robotics/my_workflow.yaml");
  await edit("workflows/hospital-automation-robotics/my_workflow.yaml");  // once per request
  await say(hooks, "Do the assigned part.", "child");
  await edit("workflows/hospital-automation-robotics/my_workflow.yaml", "child");  // the parent's request
  await say(hooks, "Change the rule-based mode in my_workflow.");
  await assert.rejects(edit("workflows/hospital-automation-robotics/my_workflow.yaml"), /new user request/);
});

test("a new Task or policy module is written after the worked example was read (NVBug 7184853)", async () => {
  const example = "local-agent/references/arena-task-example.md";
  const task = "arena/i4h_arena/envcfg/some_new_scene.py";
  const write = (hooks, path) => hooks["tool.execute.before"]({ tool: "write", sessionID: "ses_a" }, { args: { filePath: path } });
  const hooks = await gate();
  await request(hooks, "Add a rule-based Task to some_new_scene.");
  for (const path of [task, "/checkout/arena/i4h_arena/policies/some_new_scene.py"])
    await assert.rejects(write(hooks, path), new RegExp(`read ${example} before`));
  await write(hooks, "arena/i4h_arena/envcfg/notes.md");
  await hooks["tool.execute.after"]({ tool: "read", sessionID: "ses_a", args: { filePath: `/checkout/${example}` } }, { output: "" });
  await write(hooks, task);
  await hooks["experimental.session.compacting"]({ sessionID: "ses_a" });  // its content left the context
  await load(hooks);
  await assert.rejects(write(hooks, task), /before you write a new Task/);
  // an earlier process of the session read it
  const resumed = await gate({}, { ses_a: [user("Hi"), toolCall("bash", "completed", { command: `cat ${example}` })] });
  await request(resumed, "Add a rule-based Task to some_new_scene.");
  await write(resumed, task);
});

test("the scene-edit record keeps failed tests, a failed verify-bake and a robot lying down (NVBug 7074730)", async () => {
  // WF-AI-004 at caf51fee: 2 failed tests were "(exit 0)" behind tail, and nothing was unresolved
  const hooks = await gate();
  await request(hooks, "Bake all changes and stop.");
  const ran = (command, output, exit = 0) =>
    hooks["tool.execute.after"]({ tool: "bash", sessionID: "ses_a", args: { command } }, { output, metadata: { exit } });
  const live = "arena/.venv/bin/python scripts/live_scene_edit.py";
  const lying = "robot_tilt prim=/World/envs/env_0/Robot tilt_deg=90.0 not upright: it leans or lies down.";
  const reply = async () => {
    const output = { text: "All good." };
    await hooks["experimental.text.complete"]({ sessionID: "ses_a" }, output);
    return output.text;
  };
  await ran(`${live} set-transform --prim-path /World/envs/env_0/Robot --rotation 0,-90,0`, `${lying}\nlive_edit_complete prim=/World/envs/env_0/Robot`);
  await ran("python3 scripts/run_tests.py --suite light 2>&1 | tail -5",
    "============ 2 failed, 2066 passed, 16 skipped in 383.52s (0:06:23) ============\n\nfailed: contracts and manifests");
  await ran("python3 -m pytest 'tests/a.py::t[x|y]' -q", "3 passed in 0.10s");
  await ran(`${live} verify-bake --workflow w --snapshot runs/w/live_scene.json --check 'Same?'`,
    "bake_visual Robot:head: MISMATCH\nverify_bake FAILED items=3 mismatches=0 report=r.json", 1);
  const text = await reply();
  assert.ok(text.includes("--suite light (FAILED; exit status not known, the output was piped; 2 failed, 2066 passed, 16 skipped in 383.52s (0:06:23); failed: contracts and manifests)"), text);
  assert.ok(text.includes("-q (passed; exit 0; 3 passed in 0.10s)"), text);
  assert.ok(text.includes(`Unresolved mismatches: verify_bake FAILED items=3 mismatches=0 report=r.json | ${lying}`), text);
  await ran(`${live} set-transform --prim-path /World/envs/env_0/Robot --rotation 0,0,-90`,
    "robot_tilt prim=/World/envs/env_0/Robot tilt_deg=0.0 upright");
  await ran(`${live} verify-bake --workflow w --snapshot runs/w/live_scene.json --check 'Same?'`, "verify_bake passed items=3 mismatches=0 report=r.json");
  const upright = await reply();
  assert.match(upright, /Unresolved mismatches: none recorded/);
  assert.match(upright, /Robot stance, measured: robot_tilt prim=\/World\/envs\/env_0\/Robot tilt_deg=0\.0 upright\./);
});

test("the plugin reads a request with user_request.py, and nothing it cannot read allows anything (NVBug 7083316)", () => {
  assert.equal(bakeWords('Add a table, then "Bake all changes and stop."'), "bake all changes and stop.");
  assert.equal(bakeWords("Do not bake or save it."), "");
  assert.equal(bakeWords(undefined), "");
  assert.equal(userRequest("Add a table. Save the scene.", "Save the scene.").words, true);
  assert.equal(userRequest("Add a table. Save the scene.", "Persist it").words, false);
  assert.equal(userRequest("Add a table.", "-- Save the scene.").words, false);
  assert.equal(userRequest("Add a rule-based task to my_workflow.").source, true);
  assert.equal(asksForSourceChange("Move the cart live for the reach task. Do not save it."), false);
  assert.equal(asksForSourceChange("Save the scene."), true);
  const { PATH } = process.env;
  process.env.PATH = "/nonexistent";  // no python3: refused, not allowed
  try { assert.equal(asksForSourceChange("Change the light in my_workflow.py. Save the scene."), false); }
  finally { process.env.PATH = PATH; }
});

test("the changed sources leave out installed environments and stay short (WF-AI-023)", async () => {
  const { mkdtempSync, mkdirSync, writeFileSync } = await import("node:fs");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const root = mkdtempSync(join(tmpdir(), "sources-"));
  for (const directory of ["tasks/m/.venv/lib/site-packages/hydra", "tasks/m/i4h_tasks", "arena/i4h_arena/scenes"]) {
    mkdirSync(join(root, directory), { recursive: true });
    writeFileSync(join(root, directory, "a.py"), "");
  }
  assert.deepEqual([...sourceDigests(root).keys()].sort(), ["arena/i4h_arena/scenes/a.py", "tasks/m/i4h_tasks/a.py"]);
  const many = Array.from({ length: 300 }, (_, at) => `tasks/m/f${at}.py`);
  const text = sceneRecord([], [], many, "");
  assert.ok(text.includes("tasks/m/f19.py, and 280 more.") && !text.includes("f20.py"), text);
});

// A checkout with one scaffold; `live` opens its session with this process as the simulator.
async function checkout(live = false) {
  const { mkdtempSync, mkdirSync, writeFileSync } = await import("node:fs");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const root = mkdtempSync(join(tmpdir(), "scene-guard-"));
  for (const path of [".run/local-agent-bridge", "arena/i4h_arena/scenes/manifest"]) mkdirSync(join(root, path), { recursive: true });
  writeFileSync(join(root, "arena/i4h_arena/scenes/manifest/my_workflow.yaml"), "id: my_workflow\n");
  writeFileSync(join(root, "arena/i4h_arena/scenes/my_workflow.py"),
    'AUTHORED_ITEMS: tuple = ({"name": "table",\n  "note": ")"},)\n\n\nclass MyWorkflow:\n    task = None\n');
  if (live) writeFileSync(join(root, ".run/local-agent-bridge/my_workflow.pid"), `${process.pid}\n`);
  return { root, scene: join(root, "arena/i4h_arena/scenes/my_workflow.py"), join };
}

test("a bake that waits to be applied is not written by hand (NVBug 7184853, WF-AI-078)", async () => {
  const { writeFileSync, unlinkSync } = await import("node:fs");
  const { root, scene, join } = await checkout();  // stopped after the export, as bridge.sh asks
  const hooks = await gate();
  const run = (tool, args) => hooks["tool.execute.before"]({ tool, sessionID: "ses_a" }, { args: { workdir: root, ...args } });
  const manifest = join(root, "arena/i4h_arena/scenes/manifest/my_workflow.yaml");
  const waiting = join(root, ".run/local-agent-bridge/my_workflow.apply");
  await request(hooks, "Save the scene, then stop and reopen it.");
  await run("edit", { filePath: manifest, oldString: "id: my_workflow", newString: "id: my_workflow\ndof: 0" });  // nothing waits
  writeFileSync(waiting, JSON.stringify({ snapshot: "/runs/my_workflow/1/live_scene.json", sha256: "0", bake: "b" }));
  const next = /apply_authored_snapshot\.py my_workflow \/runs\/my_workflow\/1\/live_scene\.json/;
  await assert.rejects(run("edit", { filePath: scene, oldString: "    task = None", newString: "    embodiment = 1" }), next);
  await assert.rejects(run("write", { filePath: scene, content: "class MyWorkflow: pass\n" }), next);
  await assert.rejects(run("edit", { filePath: manifest, oldString: "id: my_workflow", newString: "id: my_workflow\ndof: 43" }), next);
  await assert.rejects(run("bash", { command: "cat > arena/i4h_arena/scenes/my_workflow.py <<'EOF'\nclass MyWorkflow: pass\nEOF" }), next);
  await run("bash", { command: "cat arena/i4h_arena/scenes/my_workflow.py" });
  await run("bash", { command: "arena/.venv/bin/python scripts/apply_authored_snapshot.py my_workflow /runs/my_workflow/1/live_scene.json" });
  // A Task the user asked for in the same message leaves the items as they are.
  await request(hooks, "Save the scene and add a rule-based Task to my_workflow.");
  await run("edit", { filePath: scene, oldString: "    task = None", newString: "    task = ReachTask(table_box(AUTHORED_ITEMS))" });
  unlinkSync(waiting);  // applied: later work on the class goes on
  await run("edit", { filePath: scene, oldString: "    task = None", newString: "    task = ReachTask()" });
});

test("a scaffold open live can be read, checked and given the Task the user asked for (NVBug 7184853)", async () => {
  const { root, scene } = await checkout(true);
  const hooks = await gate();
  const run = (tool, args) => hooks["tool.execute.before"]({ tool, sessionID: "ses_a" }, { args: { workdir: root, ...args } });
  const wire = { filePath: scene, oldString: "    task = None", newString: "    task = ReachTask(table_box(AUTHORED_ITEMS))" };
  await request(hooks, "Add a rule-based Task to my_workflow.");
  const path = "arena/i4h_arena/scenes/my_workflow.py";
  for (const command of [`git diff -- ${path}`, `sed -n 1,20p ${path}`, `uvx ruff check ${path}`, `uvx ruff==0.5.2 check --config pyproject.toml ${path}`, `uv run ruff format --check ${path}`,
    `python3 -m py_compile ${path}`]) await run("bash", { command });
  for (const command of [`sed -i s/a/b/ ${path}`, `ruff check --fix ${path}`, `ruff format ${path}`, `git checkout -- ${path}`, `cp /tmp/x ${path}`])
    await assert.rejects(run("bash", { command }), /scaffold/, command);
  await run("edit", wire);
  await assert.rejects(run("edit", { filePath: scene, oldString: '{"name": "table",', newString: "" }), /scaffold/);
  await assert.rejects(run("edit", { filePath: scene, oldString: "    task = None", newString: "AUTHORED_ITEMS = ()" }), /scaffold/);
  await assert.rejects(run("write", { filePath: scene, content: "" }), /scaffold/);
  // WF-AI-004 at 33df4e24: the head of the file replaced, its items unchanged, to add the Task's import
  const items = 'AUTHORED_ITEMS: tuple = ({"name": "table",\n  "note": ")"},)\n';
  const wired = `from i4h_arena.envcfg.reach import ReachTask\n\n${items}`;
  await run("edit", { filePath: scene, oldString: items, newString: wired });
  await run("edit", { filePath: scene, edits: [{ oldString: items, newString: wired }, { oldString: "task = None", newString: "task = ReachTask" }] });
  await run("write", { filePath: scene, content: `${wired}\n\nclass MyWorkflow:\n    task = ReachTask\n` });
  // working on a copy leaves the saved items alone
  for (const copy of ['xyz = list(AUTHORED_ITEMS[0]["position_m"])\nxyz[2] += 0.05\n', 'names = [i["name"] for i in AUTHORED_ITEMS]\nnames.sort()\n',
    'goal = copy.deepcopy(AUTHORED_ITEMS[0])\ngoal["position_m"][2] += 0.05\n'])
    await run("write", { filePath: scene, content: `${wired}\n${copy}` });
  for (const alias of ['by_name = dict((i["name"], i) for i in AUTHORED_ITEMS)\nby_name["table"]["x"] = 1\n',
    'by_name = {i["name"]: i for i in AUTHORED_ITEMS}\nby_name["table"]["x"] = 1\n', 'first = {"t": AUTHORED_ITEMS[0]}\nfirst["t"]["x"] = 1\n',
    'pairs = [(i["name"], i) for i in AUTHORED_ITEMS]\nfor name, item in pairs:\n    item["name"] = name + "_goal"\n'])
    await assert.rejects(run("write", { filePath: scene, content: `${wired}\n${alias}` }), /leave AUTHORED_ITEMS exactly as it is/, alias);
  for (const content of [`${wired}\n[i.update(name="cart") for i in AUTHORED_ITEMS]\n`, `${wired}\nitems = [i.copy() for i in AUTHORED_ITEMS]\nitems[0]["size"][0] = 1\n`, `${wired}\ntables = list(AUTHORED_ITEMS)\ntables[0]["name"] = "cart"\n`, wired.replace(",)\n", ",) + ({},)\n"), `${wired}\nAUTHORED_ITEMS[0]["name"] = "cart"\n`, `${wired}\nAUTHORED_ITEMS[0].update(name="cart")\n`,
    `${wired}\nfor item in AUTHORED_ITEMS:\n    item["name"] = "cart"\n`, `${wired}\ntable = AUTHORED_ITEMS[0]\ntable.update(name="cart")\n`,
    `${wired}\ndef f():\n    for n, item in enumerate(AUTHORED_ITEMS):\n        item["size"].append(n)\n`,
    `${wired}\ndef f():\n    table = next(i for i in AUTHORED_ITEMS if i["name"] == "table")\n    del table["note"]\n`,
    `${wired}\nfor AUTHORED_ITEMS in [()]: pass\n`, `${wired}\nglobals()["AUTHORED_ITEMS"] = ()\n`, `${wired}\nclass MyWorkflow(:\n`, wired.replace("table", "desk"), `${wired}\nAUTHORED_ITEMS = ()\n`, `${wired}\nx = 1; AUTHORED_ITEMS += ()\n`])
    await assert.rejects(run("write", { filePath: scene, content }), /leave AUTHORED_ITEMS exactly as it is/, content);
  await assert.rejects(run("edit", { ...wire, filePath: `${root}/arena/i4h_arena/scenes/manifest/my_workflow.yaml` }), /scaffold/);
  await request(hooks, "Bake all changes and stop.");
  await assert.rejects(run("edit", wire), /scaffold/);
});

test("changing the shell's directory does not lift the scene guard (NVBug 7083316)", async () => {
  const { root, join } = await checkout();
  assert.equal(checkoutRoot(join(root, "arena"), "/"), root);
  assert.equal(checkoutRoot("/", root), root);
  const cwd = process.cwd();
  process.chdir(root);
  try {
    const hooks = await gate();
    await request(hooks, "Add a blue cube to my_workflow.");
    const run = (tool, args) => hooks["tool.execute.before"]({ tool, sessionID: "ses_a" }, { args });
    const refused = /not asked to change my_workflow's sources/;
    await assert.rejects(run("bash", { command: "cd arena/i4h_arena/scenes && sed -i s/a/b/ my_workflow.py" }), refused);
    await assert.rejects(run("bash", { command: "cd -- arena/i4h_arena/scenes && sed -i s/a/b/ my_workflow.py" }), refused);
    await run("bash", { command: "cd arena/i4h_arena/scenes && nl -ba my_workflow.py" });
    await assert.rejects(run("bash", { command: "cd arena/i4h_arena/scenes; echo x >my_workflow.py" }), refused);
    await run("bash", { command: "cd -- arena" });
    await assert.rejects(run("bash", { command: "sed -i s/a/b/ i4h_arena/scenes/my_workflow.py" }), refused);
    await assert.rejects(run("edit", { filePath: join(root, "arena/i4h_arena/scenes/my_workflow.py") }), refused);
    await assert.rejects(run("edit", { filePath: "arena/i4h_arena/scenes/my_workflow.py", workdir: join(root, "arena") }), refused);
  } finally { process.chdir(cwd); }
});

test("a subagent's prompt and a restored refusal authorize no bake (NVBug 7083316)", async () => {
  const bake = './local-agent/bridge.sh bake my_workflow "Bake it."';
  const hooks = await gate({ child: "ses_a" });
  await request(hooks, "Add a cube.");
  await say(hooks, "Bake it.", "child");
  await assert.rejects(hooks["tool.execute.before"]({ tool: "bash", sessionID: "child" }, { args: { command: bake } }), /a sub-agent may read the live scene/);
  await assert.rejects(hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args: { command: bake } }), /stay live-only/);
  // The user's request reaches the agent it was made to, not its sub-agent (WF-AI-004).
  await request(hooks, "Bake it.");
  await assert.rejects(hooks["tool.execute.before"]({ tool: "bash", sessionID: "child" }, { args: { command: bake } }), /a sub-agent may read the live scene/);
  await hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args: { command: bake } });
  // the stored call of an earlier process, refused by bridge.sh
  const { root, scene } = await checkout(true);
  const stored = (output) => ({ info: { role: "assistant" }, parts: [{ type: "tool", tool: "bash",
    state: { status: "completed", input: { command: bake }, output, metadata: { exit: 0 } } }] });
  for (const [output, allowed] of [["bridge: no managed session for my_workflow", false],
    ["bridge: bake authorized for scene=my_workflow by: Bake it.", true]]) {
    const resumed = await gate({}, { ses_a: [user("Bake it."), toolCall("skill"), stored(output)] });
    const edit = resumed["tool.execute.before"]({ tool: "edit", sessionID: "ses_a" },
      { args: { workdir: root, filePath: scene.replace("scenes/", "assets/") } });
    await (allowed ? edit : assert.rejects(edit, /not asked to bake/));
  }
});

test("an unused bake ends with its turn (NVBug 7083316)", async () => {
  const { existsSync, writeFileSync } = await import("node:fs");
  const { root, join } = await checkout(true);
  const cwd = process.cwd();
  process.chdir(root);
  try {
    const hooks = await gate();
    await request(hooks, "Bake it.");
    const command = './local-agent/bridge.sh bake my_workflow "Bake it."';
    await hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args: { command } });
    const pending = join(root, ".run/local-agent-bridge/my_workflow.bake");
    writeFileSync(pending, "Bake it.\n");
    await hooks["tool.execute.after"]({ tool: "bash", sessionID: "ses_a", args: { command } },
      { output: "bridge: bake authorized for scene=my_workflow by: Bake it.", metadata: { exit: 0 } });
    // another conversation wrote its message there; the next bridge call puts this one's back
    writeFileSync(join(root, ".run/local-agent-bridge/user-message.txt"), "Add a lamp.\n");
    await hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args: { command } });
    assert.equal(readFileSync(join(root, ".run/local-agent-bridge/user-message.txt"), "utf8"), "Bake it.\n");
    await say(hooks, "Move the cube.");
    assert.equal(existsSync(pending), false);
  } finally { process.chdir(cwd); }
});

test("the skill and the worked example are asked for on every way to write (NVBug 7184853)", async () => {
  const example = "local-agent/references/arena-task-example.md";
  const source = "workflows/hospital-automation-robotics/my_workflow.yaml";
  // a new process: the skill was loaded before the user's last message
  const resumed = await gate({}, { ses_a: [user("Edit it live."), toolCall("skill"), user("Add a rule-based mode.")] });
  const run = (hooks, tool, args) => hooks["tool.execute.before"]({ tool, sessionID: "ses_a" }, { args });
  await assert.rejects(run(resumed, "edit", { filePath: source }), /new user request/);
  const hooks = await gate({}, { ses_a: [user("Hi"), toolCall("skill")] });
  await say(hooks, "Add a rule-based Task to some_new_scene.");
  await assert.rejects(run(hooks, "bash", { command: `sed -i s/a/b/ ${source}` }), /new user request/);
  await load(hooks);
  const write = { command: "cat > arena/i4h_arena/policies/some_new_scene.py <<'EOF'\nclass P: ...\nEOF" };
  for (const [command, exit] of [[`ls ${example}`, 0], [`cat ${example}`, 1], [`head -n 0 ${example} && cat README.md`, 0]])
    await hooks["tool.execute.after"]({ tool: "bash", sessionID: "ses_a", args: { command } }, { output: exit ? EXAMPLE_TEXT : "Another file's text.\n".repeat(2000), metadata: { exit } });
  await assert.rejects(run(hooks, "bash", write), /before you write a new Task/);
  await hooks["tool.execute.after"]({ tool: "bash", sessionID: "ses_a", args: { command: `nl -ba ${example}` } }, { output: EXAMPLE_TEXT.replace(/^/gm, "    12\t"), metadata: { exit: 0 } });
  await run(hooks, "bash", write);
});

test("the record lists an edit as applied only when the helper said so (NVBug 7074730)", async () => {
  const hooks = await gate();
  await request(hooks, "Move the robot.");
  const live = "arena/.venv/bin/python scripts/live_scene_edit.py";
  const ran = (command, output, exit = 0) =>
    hooks["tool.execute.after"]({ tool: "bash", sessionID: "ses_a", args: { command } }, { output, metadata: { exit } });
  await ran("cat scripts/live_scene_edit.py | head", "import argparse");
  await ran(`${live} set-transform --prim-path /World/A --position 0,0,0 2>&1 | tail -5`, "RuntimeError: missing prim: /World/A");
  await ran(`${live} --timeout 60 add-cube --prim-path /World/B`, "live_edit_complete prim=/World/B");
  await ran(`${live} remove --prim-path /World/C && ${live} remove --prim-path /World/D`, "live_edit_complete removed=/World/C\nmissing prim: /World/D", 1);
  await ran(`${live} add-cube --prim-path /World/E && ${live} set-transform --prim-path /World/E`, "live_edit_complete prim=/World/E", 1);
  await ran("python3 scripts/run_tests.py --suite light && ./run.sh w --rule-based --episodes 1", "2 failed, 3 passed", 1);
  await ran(`${live} set-transform --prim-path /World/F --position 0,0,0 || ${live} add-cube --prim-path /World/F`, "missing prim: /World/F\nlive_edit_complete prim=/World/F");
  await ran("pytest -q || ./run.sh w --policy --episodes 1", "3 passed");
  await ran("uvx ruff==0.5.2 --version", "ruff 0.5.2");
  await ran(`${live} add-cube --prim-path /World/G && ${live} set-view --eye 1,2,3`, "live_edit_complete prim=/World/G\nerror: --target is required", 2);
  await ran("test -x arena/.venv/bin/python && ./run.sh w --episodes 1 || echo 'Cannot run'", "Cannot run");
  await ran("cd arena && ./run.sh w --episodes 2", "2/2 episodes succeeded");
  await ran("./local-agent/bridge.sh stop other", "bridge: stopped scene=other");
  await ran(`${live} verify-bake --workflow w --snapshot s.json --check 'Same?'`, "verify-bake: w has not been reopened", 1);
  await ran("./local-agent/bridge.sh stop w", "bridge: stopped scene=w");
  await ran("./local-agent/bridge.sh start w", "[bridge] launching scene=w pid=7\n[bridge] READY — 127.0.0.1:8226 (timeline paused)");
  await ran("./local-agent/bridge.sh stop other", "bridge: no managed session for other");
  await ran("./local-agent/bridge.sh stop w", "bridge: w was not stopped: it holds live edits that are not saved", 1);
  const output = { text: "Done." };
  await hooks["experimental.text.complete"]({ sessionID: "ses_a" }, output);
  for (const line of ["Edits applied live: add-cube /World/B; remove /World/C; add-cube /World/E; add-cube /World/G; failed (inspect before the next edit, part of one may show): " +
    "remove /World/D; set-transform /World/E; set-view; " +
    "no completion printed, outcome unknown (inspect it): set-transform /World/A; set-transform /World/F; add-cube /World/F.",
    "verify-bake: run without a verdict (exit 1): verify-bake: w has not been reopened.",
    "Dynamic rollout: ./run.sh w --rule-based --episodes 1 (one of several commands in a call that ended with exit 1; it may have failed or not run); " +
    "./run.sh w --policy --episodes 1 (one of several commands in a call that ended with exit 0; it may have failed or not run); " +
    "./run.sh w --episodes 2 (exit 0; 2/2 episodes succeeded).",
    "Stop: bridge: stopped scene=other | bridge: stopped scene=w | session left running: w.",
    "Unresolved mismatches: the last verify-bake ended without a verdict."]) assert.ok(output.text.includes(line), `${line}\n${output.text}`);
});

test("the record says when an authorized bake was lost and when a start was cut short (WF-AI-023)", async () => {
  const hooks = await gate();
  await load(hooks, "ses_a", "i4h-workflow-scene-edit");
  await request(hooks, "Bake all changes and stop.");
  const ran = async (command, output, exit = 0) => {
    await hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args: { command } });
    await hooks["tool.execute.after"]({ tool: "bash", sessionID: "ses_a", args: { command } }, { output, metadata: { exit } });
  };
  const record = async () => {
    const output = { text: "Done." };
    await hooks["experimental.text.complete"]({ sessionID: "ses_a" }, output);
    return output.text;
  };
  await ran("./local-agent/bridge.sh status w", "bridge: not ready scene=w: its start was interrupted before the scene was reset and paused.", 1);
  assert.match(await record(), /Stop: session left running: w\./);
  await ran("./local-agent/bridge.sh start w", "[bridge] continuing the interrupted start of scene=w pid=7\n[bridge] READY — 127.0.0.1:8226 (timeline paused)");
  await ran('./local-agent/bridge.sh bake w "Bake all changes and stop."', "bridge: bake authorized for scene=w by: Bake all changes and stop.");
  assert.doesNotMatch(await record(), /NOT saved/);
  await ran("./local-agent/bridge.sh stop w", "bridge: the bake the user asked for was not taken: the live edits of w are discarded and its sources are unchanged\nbridge: stopped scene=w");
  const text = await record();
  assert.match(text, /Persistence: authorized by the user's words "Bake all changes and stop\."; NOT saved: the session was stopped before the bake was taken/);
  assert.match(text, /Stop: bridge: stopped scene=w\./);
  // at 5e70d978 the edits were made again and baked: the record must not call them lost. A bake of another scene saves nothing.
  const apply = (scene) => ran(`arena/.venv/bin/python scripts/apply_authored_snapshot.py ${scene} runs/x/live_scene.json`,
    `apply_authored_snapshot applied: 1 authored items to arena/i4h_arena/scenes/${scene}.py`);
  await apply("other_w");
  assert.match(await record(), /; NOT saved: /);
  await apply("w");
  const saved = await record();
  assert.match(saved, /; a first try was not saved \(.*\); a later bake of the scene was applied\./);
  assert.doesNotMatch(saved, /NOT saved/);
});

test("a turn that only changed sources ends with the record (NVBug 7074730)", () => {
  const tests = { tool: "tests", op: "", prim: "", command: "pytest -q", piped: false, exit: 1, shared: false, lines: ["1 failed"], seen: ["1 failed"] };
  assert.equal(sceneRecord([tests], [], []), "");
  const record = sceneRecord([tests], [], ["tasks/gr00t_n16/my_workflow.yaml"]);
  assert.ok(record.includes("pytest -q (FAILED; exit 1; 1 failed)") && record.includes("tasks/gr00t_n16/my_workflow.yaml"), record);
});

test("a run that ends by itself keeps run.sh's time limit, whatever shorter one the agent passes (WF-AI-004)", async () => {
  const limit = "OPENCODE_EXPERIMENTAL_BASH_DEFAULT_TIMEOUT_MS";
  const { [limit]: before } = process.env;
  process.env[limit] = "3600000";
  try {
    const hooks = await gate();
    for (const skill of ["i4h-workflow-scene-edit", "i4h-workflow-validate", "i4h-workflow-dataset-teleop"]) await load(hooks, "ses_a", skill);
    const allowed = async (command, timeout) => {
      const args = { command, ...(timeout ? { timeout } : {}) };
      await hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args });
      return args.timeout;
    };
    assert.equal(await allowed("./run.sh my_workflow --rule-based --episodes 1 --run-dir runs/a 2>&1 | tail -30", 120000), 3600000);
    assert.equal(await allowed("python3 scripts/run_tests.py --suite light", 300000), 3600000);
    assert.equal(await allowed("python3 scripts/run_tests.py --suite light", 7200000), 7200000);
    assert.equal(await allowed("python3 scripts/run_tests.py --suite light"), undefined);
    assert.equal(await allowed("./run.sh my_workflow --mode demo --episodes 1", 120000), 3600000);
    assert.equal(await allowed("arena/.venv/bin/python scripts/live_scene_edit.py verify-bake --workflow w --snapshot s.json --check 'Same?'", 120000), 3600000);
    assert.equal(await allowed("arena/.venv/bin/python scripts/live_scene_edit.py verify-bake --workflow w --snapshot s.json --check 'Same?' && ./run.sh stop w", 120000), 3600000);
    assert.equal(await allowed("arena/.venv/bin/python scripts/live_scene_edit.py inspect --prim-path /World", 120000), 120000);
    assert.equal(await allowed("python3 scripts/run_tests.py --suite light && tail -f a.log", 120000), 120000);
    assert.equal(await allowed('export I4H_WORKFLOWS="/x" && ./local-agent/bridge.sh start my_workflow 2>&1 || echo "EXIT CODE: $?"', 120000), 3600000);
    await request(hooks, "Stop the bridge.");
    for (const stop of ["./local-agent/bridge.sh stop my_workflow", "sleep 2 && ./stop.sh my_workflow"]) assert.equal(await allowed(stop, 10000), 3600000, stop);
    assert.equal(await allowed("./local-agent/bridge.sh status my_workflow", 5000), 5000);
    assert.equal(await allowed("cat local-agent/bridge.sh start", 5000), 5000);
    const record = 'RUN_DIR="$PWD/runs/w/$(date +%Y%m%d_%H%M%S)" && ./run.sh scissor_pick_and_place --teleop keyboard --episodes 1 --record --run-dir "$RUN_DIR"';
    assert.equal(await allowed(record, 300000), 3600000);
    assert.equal(await allowed("./run.sh my_workflow --teleop=keyboard --record --episodes=2", 300000), 3600000);
    // runs until it is stopped, so the agent's limit is what ends it
    assert.equal(await allowed("./run.sh my_workflow --teleop keyboard --record", 120000), 120000);
    assert.equal(await allowed("./run.sh my_workflow --idle", 120000), 120000);
    assert.equal(await allowed("./run.sh my_workflow --mode live --episodes 1", 120000), 120000);
    assert.equal(await allowed("./run.sh my_workflow --episodes 1", 120000), 120000);  // no mode: the idle scene
    assert.equal(await allowed("./run.sh my_workflow --teleop=keyboard --episodes 1", 120000), 120000);
    assert.equal(await allowed("python3 scripts/run_tests.py --suite light && ./run.sh my_workflow --idle", 120000), 120000);
    assert.equal(await allowed("git status", 5000), 5000);
  } finally {
    if (before === undefined) delete process.env[limit]; else process.env[limit] = before;
  }
});

test("the record says whether each test run passed, and never guesses (NVBug 7074730)", async () => {
  const cases = [
    ["python3 scripts/run_tests.py --suite light | tail -3", "9 passed in 1s\nall selected test suites passed", 0, "(passed; "],
    ["python3 scripts/run_tests.py --suite light | tail -3", "9 passed in 1s", 0, "(result not known; "],
    ["python3 scripts/run_tests.py --suite light", "shell tool terminated command after exceeding timeout 120000 ms.", null, "(no result; the call was stopped at its time limit; "],
    ["uvx ruff check a.py", "All checks passed!", 0, "(passed; exit 0; "],
    ["uvx ruff check --fix a.py", "Found 1 error (1 fixed, 0 remaining).", 0, "(passed; exit 0; "],
    ["uvx ruff check --fix a.py", "Found 2 errors (1 fixed, 1 remaining).", 1, "(FAILED; exit 1; "],
    ["ruff check a.py && python3 -m pytest -q b.py", "All checks passed!\nERROR: file or directory not found: b.py\nno tests ran in 0.01s", 4, "python3 -m pytest -q b.py (result not known; "],
    ["uvx ruff check a.py", "a.py:1:1: E501", 1, "(FAILED; exit 1"],
    ["uvx ruff format a.py", "1 file left unchanged", 0, "(result not known; exit 0)"],  // an exit status alone shows no pass
    ["bash -c 'ruff check a.py 2>&1 | tail -5'", "Found 11 errors.", 0, "(result not known; exit status not known, run in a nested shell"],
    ["bash -c 'ruff check a.py || true'", "a.py:1:1: E501", 0, "(result not known; "],
    ["bash -c 'python3 -m pytest -q a.py 2>&1 | grep ERROR'", "ERROR: file not found", 0, "(result not known; "],
    ["source arena/.venv/bin/activate && python -m pytest -q a.py", "No such file or directory", 1, "(result not known; "],
    ["python3 -m pytest -q a.py |& tail -3", "16 passed in 1s", 0, "(passed; exit status not known, the output was piped; "],
    ["command -v ruff", "/usr/bin/ruff", 0, "none run in this turn"],
    ["which pytest", "", 1, "none run in this turn"],
    ["ls -l scripts/run_tests.py", "-rw-r--r-- 1", 0, "none run in this turn"],
    ["python3 -m pytest --collectonly -q a.py", "16 tests collected", 0, "none run in this turn"],
    ["uvx ruff check a.py | tail -1", "Found 1 error.", 0, "(result not known; "],
    ["pytest -q a.py; ls", "ok", 0, "(result not known; "],
    ["pytest -q a.py | tail -1", "1 failed, 3 passed in 1s", 0, "(FAILED; "],
    ["pytest -q a.py", "4 passed in 0.4s", 1, "(FAILED; "],  // the exit status outranks the counts
    ["pytest -q a.py &", "", 0, "(result not known; "],
    ["cd arena && python3 -m pytest -q a.py; cd ..", "no tests ran in 0.1s", 0, "(result not known; "],
    ["cd arena && python3 -m pytest -q a.py", "3 passed in 0.1s", 0, "(passed; exit 0; "],
    ["python3 scripts/run_tests.py --suite light && ./run.sh w --idle",
      "all selected test suites passed\nshell tool terminated command after exceeding timeout 3600000 ms.", null, "(passed; the call was stopped at its time limit; "],
    ["python3 -m pytest --collect-only -q a.py", "16 tests collected", 0, "none run in this turn"],
    ["python3 -m json.tool runs/bake/verify_bake.json", '{"passed": false}', 0, "none run in this turn"],
    ["python3 -m pip show pytest", "Name: pytest", 0, "none run in this turn"],
  ];
  for (const [command, output, exit, expected] of cases) {
    const hooks = await gate();
    await request(hooks, "Add a rule-based task to my_workflow.");
    const ran = (words, text, status) => hooks["tool.execute.after"]({ tool: "bash", sessionID: "ses_a", args: { command: words } },
      { output: text, metadata: { exit: status } });
    await ran("./local-agent/bridge.sh status w", "bridge: no managed session for w", 0);
    await ran("uv pip install pytest --system", "error: externally managed", 2);  // an install is no test run
    await ran(command, output, exit);
    const reply = { text: "Done." };
    await hooks["experimental.text.complete"]({ sessionID: "ses_a" }, reply);
    const line = reply.text.split("\n").find((text) => text.startsWith("- Static tests:"));
    assert.ok(line.includes(expected) && !line.includes("install"), `${command}: ${line}`);
  }
});

test("the record says why a live-only turn has no persisted check (NVBug 7074730, WF-AI-053)", () => {
  const seen = (tool, op, line) => ({ tool, op, prim: "w", exit: 0, lines: [], seen: [line] });
  const live = seen("live_scene_edit.py", "capture-camera", "vlcheck verdict: YES, a blue cube.");
  const persisted = (...args) => sceneRecord(...args).split("\n").filter((line) => /^- (?:Persisted visual|verify-bake)/.test(line)).join("\n");
  assert.equal(persisted([live], [], []).match(/not applicable, nothing was saved in this turn/g).length, 2);
  const bake = { ...seen("bridge.sh", "bake", "bridge: bake authorized for scene=w"), words: "Bake it." };
  const verify = seen("live_scene_edit.py", "verify-bake", "verify_bake passed items=1 mismatches=0 report=r");
  // a save, a changed source, files nobody could check, or a verify-bake without its visual part: never "not applicable"
  for (const args of [[[live, bake], [], []], [[live], [], ["arena/i4h_arena/scenes/w.py"]], [[live], [], null], [[live, verify], [], []]]) {
    assert.doesNotMatch(persisted(...args), /not applicable/);
    assert.match(persisted(...args), /Persisted visual checks \(verify-bake --check\): none in this turn\./);
  }
});

test("a stop through stop.sh or run.sh is recorded as a stop, an open scene as no rollout (NVBug 7074730)", async () => {
  for (const command of ["./stop.sh all", "./run.sh stop all", "python3 scripts/run_workflow.py stop w"]) {
    const hooks = await gate();
    await request(hooks, "Add a cube. Run a rollout.");
    await load(hooks, "ses_a", "i4h-workflow-scene-edit");
    await load(hooks, "ses_a", "i4h-workflow-validate");
    const ran = async (line, output) => {
      await hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args: { command: line } });
      await hooks["tool.execute.after"]({ tool: "bash", sessionID: "ses_a", args: { command: line } }, { output, metadata: { exit: 0 } });
    };
    await ran("./local-agent/bridge.sh status w", "bridge: ready scene=w pid=7 port=8226");
    await ran("arena/.venv/bin/python scripts/live_scene_edit.py add-cube --prim-path /World/C", "live_edit_complete prim=/World/C");
    await ran("./run.sh w --live", "");
    await ran(command, "bridge: stopped scene=w\nstopped 1 process group(s)");
    const reply = { text: "Done." };
    await hooks["experimental.text.complete"]({ sessionID: "ses_a" }, reply);
    assert.match(reply.text, /Stop: bridge: stopped scene=w\./, command);
    assert.match(reply.text, /Dynamic rollout: NOT run, although the user asked for one/, command);
    assert.match(reply.text, /the session was stopped, so its live edits are gone/, command);
  }
});

test("another conversation's stop request does not stop this one's scene (NVBug 7184853)", async () => {
  const { readFileSync } = await import("node:fs");
  const { root, join } = await checkout(true);
  const cwd = process.cwd();
  process.chdir(root);
  try {
    const hooks = await gate();
    await say(hooks, "Leave the bridge running.", "ses_a");
    await load(hooks, "ses_a", "i4h-workflow-scene-edit");
    await say(hooks, "Stop the bridge.", "ses_b");
    const message = () => readFileSync(join(root, ".run/local-agent-bridge/user-message.txt"), "utf8");
    assert.match(message(), /Stop the bridge/);
    for (const command of ["./stop.sh all", "./run.sh stop all", "python3 scripts/run_workflow.py stop all", "bash my_script.sh"]) {
      await say(hooks, "Stop the bridge.", "ses_b");
      await hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args: { command } }).catch(() => {});
      assert.match(message(), /Leave the bridge running/, command);
    }
  } finally { process.chdir(cwd); }
});

test("each command carries the message of the conversation that runs it (NVBug 7184853)", async () => {
  const { readFileSync } = await import("node:fs");
  const { root, join } = await checkout(true);
  const cwd = process.cwd();
  process.chdir(root);
  try {
    const hooks = await gate({ child: "ses_a" });
    const environment = async (sessionID) => {
      const output = { env: {} };
      await hooks["shell.env"]({ cwd: root, sessionID, callID: "c" }, output);
      return output.env.I4H_USER_MESSAGE;
    };
    await request(hooks, "Leave the bridge running.", "ses_a");
    await hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args: { command: "./stop.sh all" } });
    // another conversation speaks between this command's check and its start
    await say(hooks, "Stop the bridge.", "ses_b");
    const text = async (id) => readFileSync(join(root, `.run/local-agent-bridge/messages/${await environment(id)}.txt`), "utf8");
    assert.equal(await text("ses_a"), "Leave the bridge running.\n");
    assert.equal(await text("ses_b"), "Stop the bridge.\n");
    assert.equal(await environment("child"), await environment("ses_a"));  // a sub-agent works for its parent's request
    await assert.rejects(hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" },
      { args: { command: "I4H_USER_MESSAGE=abc ./stop.sh all" } }), /names the user's message/);
    for (const command of ["unset I4H_USER_MESSAGE; ./stop.sh all", "env -u I4H_USER_MESSAGE ./stop.sh all"])
      await assert.rejects(hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args: { command } }), /names the user's message/);
    await hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args: { command: "rg -n I4H_USER_MESSAGE local-agent/bridge.sh" } });
  } finally { process.chdir(cwd); }
});

test("the record follows edits, stops and starts in their order (NVBug 7074730)", () => {
  const entry = (tool, op, line, prim = "w") => ({ tool, op, prim, exit: 0, command: op, lines: [line], seen: [line] });
  const edit = (prim) => entry("live_scene_edit.py", "add-cube", `live_edit_complete prim=${prim}`, prim);
  const stop = entry("bridge.sh", "stop", "bridge: stopped scene=w"), start = entry("bridge.sh", "start", "[bridge] READY scene=w");
  const says = (...log) => sceneRecord(log, [], []).split("\n").find((line) => line.startsWith("- Persistence:"));
  assert.match(says(edit("/A"), stop, start), /the session was stopped, so its live edits are gone; sources unchanged/);
  assert.match(says(edit("/A"), stop, start, edit("/B")), /the live edits before the stop are gone, the later ones stay live/);
  assert.match(says(stop, start, edit("/B")), /edits made after the stop stay live/);
  assert.match(says(stop), /so its live edits are gone/);
  const refused = { ...edit("/B"), exit: 2, seen: ["error: looks like radians"], lines: [] };
  assert.match(says(edit("/A"), stop, start, refused), /the session was stopped, so its live edits are gone; sources unchanged/);
  assert.match(says(edit("/A"), stop, start, { ...refused, exit: 0, seen: [] }), /whether a later edit took effect is not known/);
  assert.match(says(refused), /no live edit was completed, sources unchanged/);
  // two runs of one call: whose result is whose is not known
  const seen = ["1/1 episodes succeeded", "0/1 episodes succeeded"];
  const run = (scene) => ({ ...entry("rollout", scene, ""), seen, lines: [], command: `run ${scene}` });
  const both = sceneRecord([edit("/A"), run("a"), run("b")], [], []);
  assert.match(both, /run a \(exit 0; its own result, and whether it ran, is not known: the call lists 2 runs and printed 2 results: 1\/1 episodes succeeded \| 0\/1 episodes succeeded\); run b \(exit 0; its own result, and whether it ran, is not known: see the first run of the call\)/);
  // what a stop said is left is no longer left once the comparison has finished
  const left = { ...stop, lines: ["bridge: stopped scene=w", "bridge: NOT FINISHED: the bake of w"], seen: ["bridge: stopped scene=w", "bridge: NOT FINISHED: the bake of w"] };
  const verified = entry("live_scene_edit.py", "verify-bake", "verify_bake passed items=1 mismatches=0 report=r");
  assert.match(sceneRecord([edit("/A"), left], [], []), /NOT FINISHED/);
  assert.doesNotMatch(sceneRecord([edit("/A"), left, start, verified], [], []), /NOT FINISHED/);
  // stop, start and verify-bake in one call share its lines
  const all = [...left.lines, "[bridge] READY scene=w", ...verified.lines];
  const call = [left, start, verified].map((each, index) => ({ ...each, seen: all, lines: index ? [] : all }));
  assert.doesNotMatch(sceneRecord([edit("/A"), ...call], [], []), /NOT FINISHED/);
  const chained = (scene) => ({ ...run(scene), chained: true });
  assert.match(sceneRecord([edit("/A"), chained("a"), chained("b")], [], []), /run b \(exit 0; its own result is not known: see the first/);
  // "run a || run b": the second never ran
  const once = ["1/1 episodes succeeded"];
  assert.match(sceneRecord([edit("/A"), { ...run("a"), seen: once }, { ...run("b"), seen: once }], [], []), /the call lists 2 runs and printed 1 result: 1\/1 episodes succeeded\); run b \(exit 0; its own result, and whether it ran, is not known/);
  assert.match(says(edit("/A")), /edits stay live, sources unchanged/);
  assert.match(says(entry("bridge.sh", "status", "bridge: ready scene=w")), /no live edit in this turn, sources unchanged/);
});

test("a rollout that only printed its plan did not run (NVBug 7074730)", async () => {
  for (const [command, output, ran] of [["./run.sh w --rule-based --episodes 1 --dry-run", "would run: ...", false],
    ["./run.sh w --episodes 1", "", false], ["./run.sh w --episodes 1", "1/1 episodes succeeded", true],
    ["python3 scripts/run_workflow.py w --rule-based --episodes 1", "", true], ["cat run.sh w --rule-based", "", false]]) {
    const hooks = await gate();
    await request(hooks, "Add a cube. Run a rollout.");
    const log = async (line, text) => hooks["tool.execute.after"]({ tool: "bash", sessionID: "ses_a", args: { command: line } }, { output: text, metadata: { exit: 0 } });
    await log("./local-agent/bridge.sh status w", "bridge: ready scene=w pid=7 port=8226");
    await log(command, output);
    const reply = { text: "Done." };
    await hooks["experimental.text.complete"]({ sessionID: "ses_a" }, reply);
    assert.equal(!/Dynamic rollout: NOT run, although/.test(reply.text), ran, command);
  }
});

test("a run that ended in an error of the scene's own file is named as that, in the hint and in the record (WF-AI-004)", async () => {
  const { root, join } = await checkout();
  const { mkdirSync, writeFileSync } = await import("node:fs");
  mkdirSync(join(root, "arena/i4h_arena"), { recursive: true });
  writeFileSync(join(root, "arena/i4h_arena/tensor_utils.py"), "");
  const hooks = await gate({}, {}, root);
  await request(hooks, "Add a rule-based mode to my_workflow. Run a rollout.");
  await load(hooks, "ses_a", "i4h-workflow-scene-edit");
  const ran = async (output) => {
    const result = { output, metadata: { exit: 1 } };
    await hooks["tool.execute.after"]({ tool: "bash", sessionID: "ses_a", args: { command: "./run.sh my_workflow --rule-based --episodes 1", workdir: root } }, result);
    return result.output;
  };
  await hooks["tool.execute.after"]({ tool: "bash", sessionID: "ses_a", args: { command: "./local-agent/bridge.sh status my_workflow" } },
    { output: "bridge: no managed session for my_workflow", metadata: { exit: 0 } });
  const from = (file, line) => `Traceback (most recent call last):\n  File "/w/arena/i4h_arena/${file}.py", line ${line}, in <module>\n`;
  const text = await ran(`${from("policies/my_workflow", 14)}    from i4h_arena.envcfg.my_workflow import table_box\n${from("envcfg/my_workflow", 15)}` +
    "    from isaaclab_arena.tensor_utils import to_torch\nModuleNotFoundError: No module named 'isaaclab_arena.tensor_utils'\nClosing simulation app");
  assert.match(text, /ended before an episode finished: ModuleNotFoundError: .* \(arena\/i4h_arena\/envcfg\/my_workflow\.py:15\)/);
  assert.match(text, /The import is wrong, the environment is not: this repository has the module as i4h_arena\.tensor_utils\./);
  assert.match(await ran(`${from("envcfg/my_workflow", 9)}ModuleNotFoundError: No module named 'nowhere'`), /Compare that line with .*arena-task-example\.md before/);
  assert.doesNotMatch(await ran("0/1 episodes succeeded"), /\[i4h\]/);
  const reply = { text: "Validated earlier with 1/1 episodes succeeded." };
  await hooks["experimental.text.complete"]({ sessionID: "ses_a" }, reply);
  assert.match(reply.text, /Dynamic rollout: .*exit 1; no episode finished: ModuleNotFoundError: No module named 'isaaclab_arena\.tensor_utils' at arena\/i4h_arena\/envcfg\/my_workflow\.py:15\).*0\/1 episodes succeeded/);
});

test("three broken runs in a row send the agent back to the worked example (NVBug 7184853, WF-AI-004)", async () => {
  const hooks = await gate();
  await request(hooks, "Add a rule-based mode to my_workflow.");
  const ran = async (command, output) => {
    const result = { output, metadata: { exit: 1 } };
    await hooks["tool.execute.after"]({ tool: "bash", sessionID: "ses_a", args: { command } }, result);
    return result.output;
  };
  const run = "./run.sh my_workflow --rule-based --episodes 1", hint = /3 runs in a row ended in a Python error/;
  const from = 'Traceback (most recent call last):\n  File "/w/arena/i4h_arena/envcfg/my_workflow.py", line 9, in __init__\n';
  const broken = `${from}AttributeError: 'MyTask' object has no attribute 'robot'`;
  assert.doesNotMatch(await ran(run, broken), hint);
  assert.doesNotMatch(await ran(run, `${from}NameError: name 'env' is not defined`), hint);
  assert.doesNotMatch(await ran("python3 -c 'x'", "NameError: name 'x' is not defined"), hint);  // no run of the scene
  assert.match(await ran(run, broken), hint);
  assert.doesNotMatch(await ran(run, broken), /runs in a row/);  // told again only after three more
  await ran(run, "0/1 episodes succeeded");  // it simulated: counting starts again
  for (const _ of [1, 2]) assert.doesNotMatch(await ran(run, broken), /runs in a row/);
  assert.match(await ran(run, broken), hint);
  // several runs in one call, a full GPU or another program's error say nothing about the Task
  await ran(run, "0/1 episodes succeeded");
  assert.doesNotMatch(await ran(`${run} && ${run} && ${run}`, broken), /runs in a row/);
  for (const _ of [1, 2, 3]) assert.doesNotMatch(await ran(run, `${from}torch.OutOfMemoryError: CUDA out of memory`), /runs in a row/);
  for (const _ of [1, 2, 3]) assert.doesNotMatch(await ran(run, "FileNotFoundError: no checkpoint"), /runs in a row/);
  // nor does a policy server that failed: its client is one of the scene's modules
  const server = 'Traceback (most recent call last):\n  File "/w/arena/i4h_arena/policies/gr00t_n15.py", line 101, in _call\n' +
    "RuntimeError: GR00T N1.5 server failed to infer; see its log";
  for (const _ of [1, 2, 3]) assert.doesNotMatch(await ran(run, server), /runs in a row/);
  const width = 'Traceback (most recent call last):\n  File "/w/arena/i4h_arena/policies/_chunks.py", line 60, in check\n' +
    "RuntimeError: GR00T N1.5 [g1] from the server at h:1: the served checkpoint returned 26 action values per step (a 26) " +
    "but this scene applies 28. The checkpoint does not match this scene; no action was applied.";
  for (const _ of [1, 2, 3]) assert.doesNotMatch(await ran(run, width), /runs in a row/);
  // told once: a call that then succeeds is not told again, and a call with several runs starts the count again
  for (const _ of [1, 2]) await ran(run, broken);
  assert.match(await ran(run, broken), hint);
  assert.doesNotMatch(await ran(`${run} && ${run}`, "1/1 episodes succeeded\n1/1 episodes succeeded"), /runs in a row/);
  for (const _ of [1, 2]) assert.doesNotMatch(await ran(run, broken), /runs in a row/);
});

test("an asked-for rollout that did not run is named after the tests and in the record (NVBug 7074730, WF-AI-004)", async () => {
  for (const [text, asked] of [["Validate the rule-based rollout and statically validate all modes.", true], ["Run a rollout.", true],
    ["Statically validate all modes.", false], ["Do not run a rollout.", false], ["How do I run a rollout?", false], ["Add a rule-based mode.", false]])
    assert.equal(asksForRollout(text), asked, text);
  const hooks = await gate();
  await request(hooks, "Add a rule-based mode. Validate the rule-based rollout and statically validate all modes.");
  await load(hooks, "ses_a", "i4h-workflow-scene-edit");
  const ran = async (command, output) => {
    const result = { output, metadata: { exit: 0 } };
    await hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args: { command } });
    await hooks["tool.execute.after"]({ tool: "bash", sessionID: "ses_a", args: { command } }, result);
    return result.output;
  };
  const record = async () => {
    const output = { text: "Done." };
    await hooks["experimental.text.complete"]({ sessionID: "ses_a" }, output);
    return output.text;
  };
  await ran("./local-agent/bridge.sh status w", "bridge: no managed session for w");
  assert.match(await ran("python3 scripts/run_tests.py --suite light", "all selected test suites passed"), /also asked for a rollout, and none has run.* load i4h-workflow-validate, run /);
  assert.match(await record(), /Dynamic rollout: NOT run, although the user asked for one/);
  // The suite has passed: another check waits for the rollout, everything else still runs (WF-AI-004 at a153c113).
  for (const command of ["python3 scripts/run_tests.py --suite light 2>&1 | grep passed", "uvx ruff==0.5.2 check --config pyproject.toml w.yaml",
    "python3 -m pytest arena/tests -q"]) await assert.rejects(ran(command, ""), /did not run\. .*rollout the user asked for has not run\. Run it now/, command);
  // nor does a closing line stand in for it (a32877b6): "=== Done ===" was the last call of the turn
  for (const command of ['echo "=== Done ==="', "printf 'a > b\\n'; echo DONE"]) await assert.rejects(ran(command, ""), /did not run\. .*Run it now/, command);
  await ran('echo "x" > notes.txt', "");
  await ran("cat workflows/hospital-automation-robotics/w.yaml", "scene: w");
  await load(hooks, "ses_a", "i4h-workflow-validate");
  assert.equal(await ran("./run.sh w --rule-based --episodes 1", "0/1 episodes succeeded"), "0/1 episodes succeeded");
  assert.match(await ran("./run.sh w --rule-based --episodes 1", "==> w [rule-based]: 1 episode(s) ran; the scene has no success term"), /This rollout measured nothing/);
  for (const [command, text] of [["rg -n 'success term' scripts/run_workflow.py", '1183: return f"{ran} episode(s) ran{short}; the scene has no success term"'],
    ["cat runs/w/old.log", "==> w [rule-based]: 1 episode(s) ran; the scene has no success term"],
    ["cat runs/w/old.log && ./run.sh w --rule-based --episodes 1", "==> w [rule-based]: 1 episode(s) ran; the scene has no success term\n==> w [rule-based]: 1/1 episodes succeeded"]])
    assert.doesNotMatch(await ran(command, text), /measured nothing/, command);
  assert.equal(await ran("python3 scripts/run_tests.py --suite light", "all selected test suites passed"), "all selected test suites passed");
  assert.match(await record(), /Dynamic rollout: .*0\/1 episodes succeeded/);
});

test("a call in the folder above the checkout is told where the checkout is (WF-AI-004)", async () => {
  const { mkdirSync, mkdtempSync, writeFileSync } = await import("node:fs");
  const { join } = await import("node:path");
  const { tmpdir } = await import("node:os");
  const above = mkdtempSync(join(tmpdir(), "i4h-above-")), root = join(above, "scratch");
  for (const folder of ["tasks", "local-agent"]) mkdirSync(join(root, folder), { recursive: true });
  mkdirSync(join(above, "other"));
  const launcher = process.env.OPENCODE_CONFIG;
  delete process.env.OPENCODE_CONFIG;
  const config = (allowed, path = join(root, "local-agent/opencode.json")) => writeFileSync(path, JSON.stringify({ permission: { external_directory: { "*": "deny", ...allowed } } }));
  config({});
  assert.match(outsideCheckout({ command: "echo DONE", workdir: above }, root), /did not run, because .* is outside the checkout, which is .*\/scratch\. Leave workdir out/);
  for (const args of [{ command: `find ${above}/tasks -name '*.yaml' 2>/dev/null` }, { filePath: `${above}/tasks/a.yaml` }])
    assert.match(outsideCheckout(args, root), /Use .*\/scratch\/tasks.*\. Leave workdir out/, JSON.stringify(args));
  for (const args of [{ command: "echo hi" }, { command: "ls", workdir: root }, { command: "ls", workdir: join(root, "tasks") }, { command: "ls", workdir: "tasks" },
    { command: `cat ${root}/tasks/a.yaml` }, { command: `ls ${above}/other` }, { command: `ls ${above}/nothing` }, { filePath: `${root}/tasks/a.yaml` },
    { command: "nvidia-smi > /dev/null", workdir: "/nonexistent" }, {}]) assert.equal(outsideCheckout(args, root), "", JSON.stringify(args));
  config({ [`${above}/**`]: "allow" });  // the user's own I4H_AGENT_ALLOWED_DIRS
  for (const args of [{ command: "echo DONE", workdir: above }, { filePath: `${above}/tasks/a.yaml` }]) assert.equal(outsideCheckout(args, root), "");
  // the config the launcher names wins over the file beside it
  config({}, join(above, "named.json"));
  process.env.OPENCODE_CONFIG = join(above, "named.json");
  try { assert.match(outsideCheckout({ command: "echo DONE", workdir: above }, root), /did not run/); }
  finally { if (launcher === undefined) delete process.env.OPENCODE_CONFIG; else process.env.OPENCODE_CONFIG = launcher; }
});

test("only a direct instruction to run a rollout holds back other checks (Greptile on #440)", () => {
  for (const [text, instructed] of [
    ["Add these run modes to w: rule-based, trainable GR00T N1.6 policy. Validate the rule-based rollout and statically validate all modes.", true],
    ["Run a rollout.", true], ["Please run one rollout with the rule-based mode.", true], ["Add a mode, then run a rollout.", true],
    ["Add a mode and validate the rule-based rollout", true], ["1. Add a mode\n2. Run the light suite and a rollout", true],
    ["Explain what happens when you run a rollout. Run the light suite and lint.", false], ["Explain what happens\nwhen you\nrun a rollout.", false],
    ["Tell me how you would run a rollout.", false], ["Can you run a rollout?", false], ["If the tests pass, run a rollout.", false],
    ['The guide says "Run a rollout." Run the light suite.', false], ["The guide says `run a rollout`. Run lint.", false],
    ["> Run a rollout.\nRun the light suite.", false], ["```\nRun a rollout.\n```\nRun lint.", false], ["For example, run a rollout.", false],
    ["Check the rollout code. Run lint.", false], ["Test the rollout script and lint it.", false], ["Check the rollout results.", false],
    // the README's prompt as a user pastes it: the quotes around the whole message quote nothing (WF-AI-004 at a32877b6)
    ['"Add these run modes to w:\n  - rule-based\nValidate the rule-based rollout and statically validate all modes."', true],
    ["\u201cValidate the rule-based rollout.\u201d\n", true], ['"Run a rollout." is in the guide. Run "the light suite"', false],
    ["Do not run a rollout.", false], ["Run the light suite. We run a rollout every week.", false], ["", false], [undefined, false]])
    assert.equal(instructsRollout(text), instructed, String(text));
});

test("after a compaction each model request carries the user's current request (WF-AI-004)", async () => {
  const hooks = await gate();
  await request(hooks, "Add a table.");
  await request(hooks, "Add a rule-based mode. Validate the rule-based rollout.");
  const sent = async (parts) => {
    const messages = [{ info: { role: "user", sessionID: "ses_a", id: "msg_9" }, parts }];
    await hooks["experimental.chat.messages.transform"]({}, { messages });
    await hooks["experimental.chat.messages.transform"]({}, { messages });
    return messages[0].parts.filter((part) => /conversation was summarised/.test(part.text));
  };
  const own = [{ type: "text", text: "Continue if you have next steps.", synthetic: true }];
  const asked = await sent(own);
  assert.equal(asked.length, 1);  // once, however often the request is sent
  assert.match(asked[0].text, /finish all of it, whatever the summary says\.\n---\nAdd a rule-based mode\. Validate the rule-based rollout\.\n---$/);
  assert.equal(asked[0].synthetic, true);  // the plugin never reads it as a new message
  assert.equal((await sent([{ type: "text", text: "Add a rule-based mode." }])).length, 0);
  const fresh = [{ info: { role: "user", sessionID: "ses_new", id: "m" }, parts: [{ type: "text", text: "Continue.", synthetic: true }] }];
  await hooks["experimental.chat.messages.transform"]({}, { messages: fresh });
  assert.ok(!fresh[0].parts.some((part) => /summarised/.test(part.text)));
});

test("what a robot is asked to face is read from the user's words (WF-AI-004)", () => {
  for (const [text, words, most] of [['"Add a table.\n  - Keep G1 upright and facing the center of the table.\n  - Bake."', "table", 30],
    ["Make G1 face the surgical table and stop.", "surgical table", 90], ["G1 faces the door. Turn G1 to face the table.", "table", 90],
    ["1. Add a table\n2. Rotate G1 to face the table, 1.5 m from its edge", "table", 90], ["Place it facing towards the centre of the cart, 1 m away", "cart", 30]]) {
    const asked = facingAsked(text);
    assert.equal(asked?.words.join(" ").replace(/^of /, ""), words, text);
    assert.equal(asked.most, most, text);
  }
  for (const text of ["Keep G1 facing away from the table.", "Do not face the table.", "Is G1 facing the table?", "Add a camera facing the table.",
    "Move G1 to the table.", "Fix the surface.", "", undefined,
    // a description, and a direction that a later instruction replaces (Greptile on #440)
    "G1 currently faces the table. Turn it 180 degrees to face away from the table and save the scene.", "The robot is facing the table. Save the scene.",
    "Make G1 face the table. Then turn it by 180 degrees.", "Make G1 face the table, then turn it around.", "Turn G1 from facing the table to facing the cart.",
    "Keep G1 facing the table until I say so. It should look at the door.", 'The guide says "Keep G1 facing the table".', "When G1 is facing the table, save."]) assert.equal(facingAsked(text), null, String(text));
});

test("a robot that looks away from what the user named is not exported (WF-AI-004)", async () => {
  const live = "arena/.venv/bin/python scripts/live_scene_edit.py", R = "/World/envs/env_0/Robot", T = "/World/envs/env_0/SurgicalTable";
  const line = (off, asset = T, robot = R) => `robot_facing prim=${robot} asset=${asset} off_deg=${off}: --rotation 0,0,180.0 faces its centre`;
  const start = async (text) => {
    const hooks = await gate();
    await request(hooks, text);
    const ran = async (command, output) => {
      const result = { output, metadata: { exit: 0 } };
      await hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args: { command } });
      await hooks["tool.execute.after"]({ tool: "bash", sessionID: "ses_a", args: { command } }, result);
      return result.output;
    };
    const record = async () => { const output = { text: "Done." }; await hooks["experimental.text.complete"]({ sessionID: "ses_a" }, output); return output.text; };
    return { ran, record };
  };
  const move = `${live} set-transform --prim-path ${R} --position 2.64,0,0.5`, save = `${live} export-scene --root-path /World/envs/env_0 --output-path runs/w/s.json`;
  const wanted = "Move G1 2 m from the table. Keep G1 upright and facing the center of the table. Bake all changes and stop.";
  const { ran, record } = await start(wanted);
  assert.match(await ran(move, `${line("180.0")}\n${line("10.0", "/World/envs/env_0/Cart")}\nlive_edit_complete prim=${R}`), /\[i4h\] The user asked for a robot that faces it, and it looks elsewhere\. Turn it/);
  await assert.rejects(ran(save, ""), /this export did not run\. .*faces table, .*off_deg=180\.0: --rotation 0,0,180\.0 faces its centre\. Turn it .*Then export\./);
  assert.match(await record(), /Robot direction, measured: robot_facing .*Unresolved mismatches: the robot does not face what the user named: robot_facing/s);
  assert.doesNotMatch(await ran(`${live} set-transform --prim-path ${R} --rotation 0,0,180`, line("0.0")), /looks elsewhere/);
  await ran(save, "ok");
  assert.match(await record(), /Robot direction, measured: .*off_deg=0\.0.*Unresolved mismatches: none recorded/s);
  // not asked for, not named, no centre asked for, or two robots: nothing is refused and nothing is added
  for (const [text, output] of [["Move G1. Bake all changes.", line("180.0")], [wanted, line("180.0", "/World/envs/env_0/Cart")],
    ["Make G1 face the table. Bake all changes.", line("60.0")],
    ["Turn the cart to face the center of the table. Bake all changes.", `${line("180.0")}\n${line("20.0", "/World/envs/env_0/Cart")}`], [wanted, `${line("180.0")}\n${line("90.0", T, "/World/envs/env_0/Second")}`]]) {
    const other = await start(text);
    assert.equal(await other.ran(move, output), output, text);
    await other.ran(save, "ok");
    assert.match(await other.record(), /Unresolved mismatches: none recorded/, text);
  }
});

test("without a passed suite, or without a rollout asked for, checks run as often as needed (WF-AI-004)", async () => {
  for (const [asked, said] of [["Validate the rule-based rollout.", "failed: contracts and manifests"],
    ["Statically validate all modes.", "all selected test suites passed"], ["Statically validate all modes. Do not run a rollout.", "all selected test suites passed"],
    ["Explain what happens when you run a rollout. Run the light suite.", "all selected test suites passed"]]) {
    const hooks = await gate();
    await request(hooks, `Add a rule-based mode. ${asked}`);
    await load(hooks, "ses_a", "i4h-workflow-scene-edit");
    for (let n = 0; n < 3; n += 1) {
      const args = { command: "python3 scripts/run_tests.py --suite light" };
      await hooks["tool.execute.before"]({ tool: "bash", sessionID: "ses_a" }, { args });
      await hooks["tool.execute.after"]({ tool: "bash", sessionID: "ses_a", args }, { output: said, metadata: { exit: 0 } });
    }
  }
});

test("the record says whether sources changed only during the bake (NVBug 7074730)", () => {
  const bake = { tool: "bridge.sh", op: "bake", prim: "w", words: "Bake all changes.", exit: 0, lines: [], seen: ["bridge: bake authorized for scene=w"] };
  const source = "arena/i4h_arena/scenes/w.py";
  const owning = (...args) => sceneRecord(...args).split("\n").find((line) => line.startsWith("- Owning sources:"));
  assert.match(owning([bake], [], [source], "", [], []), /none changed after verify-bake; so they changed only during the bake\.$/);
  assert.doesNotMatch(owning([bake], [], [source], "", [], null), /so they/);  // no verify-bake: the end was not seen
  assert.match(owning([bake], [], [source], "", ["tasks/a.py"], []), /NOT only during the bake: changed before it: tasks\/a\.py/);
  assert.doesNotMatch(owning([bake], [], [source], "", null, null), /bake/);
  assert.doesNotMatch(owning([], [], [source], "", [], []), /bake/);
});

test("the record's open findings and stop line say what was seen (NVBug 7074730)", () => {
  const entry = (op, seen, prim = "w") => ({ tool: "live_scene_edit.py", op, prim, command: op, exit: 0, lines: seen, seen });
  const failed = entry("verify-bake", ["bake_mismatch Table: missing from the reopened scene", "verify_bake FAILED items=1 mismatches=1 report=a.json"]);
  const passed = entry("verify-bake", ["verify_bake passed items=1 mismatches=0 report=a.json"]);
  const line = (log, name) => sceneRecord(log).split("\n").find((text) => text.startsWith(`- ${name}:`));
  assert.match(line([failed], "Unresolved mismatches"), /missing from the reopened scene/);
  assert.match(line([failed, passed], "Unresolved mismatches"), /none recorded/);  // repaired
  assert.match(line([failed, { ...passed, prim: "other" }], "Unresolved mismatches"), /missing from/);  // another scene's pass
  assert.match(line([entry("capture-viewport", ["live_edit_complete captured_viewport=a.png"])], "Stop"), /no stop recorded, the session's final state is not known/);
});
