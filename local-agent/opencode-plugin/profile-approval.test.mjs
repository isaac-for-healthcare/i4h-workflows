// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
import assert from "node:assert/strict";
import { test } from "node:test";
import { I4hSkillGate } from "./skill-gate.js";

const source = "scripts/run_workflow.py";
const plan = (id = "camera-1", files = [source]) => 'I4H profiling proposal: ' + JSON.stringify({
  id, change: "avoid a measured redundant update", expected_ms_per_step: 2, files,
});
const accept = (id = "camera-1") => `I4H authorization: {"profile_proposal":"${id}"}`;
const message = (role, text, synthetic = false) => ({info:{role},parts:[{type:"text",text,synthetic}]});
const skill = {info:{role:"assistant"},parts:[{type:"tool",tool:"skill",state:{status:"completed",
  input:{name:"i4h-workflow-profile"}}}]};
async function gate(stored = []) {
  const hooks = await I4hSkillGate({client:{session:{messages:async()=>({data:stored})}}});
  await hooks["tool.execute.after"]({tool:"skill",sessionID:"s",args:{name:"i4h-workflow-profile"}},{});
  return hooks;
}
const say = (hooks, text, synthetic = false, sessionID = "s") => hooks["chat.message"]({sessionID},
  {parts:[{type:"text",text,synthetic}]});
const propose = (hooks, text = plan()) => hooks["experimental.text.complete"]({sessionID:"s"},{text});
const write = (hooks, tool = "edit", args = {filePath:source}, sessionID = "s") =>
  hooks["tool.execute.before"]({tool,sessionID},{args});

test("neutral speed request cannot edit through any ordinary writing tool", async () => {
  const hooks = await gate();
  await say(hooks,"surgical_reach_psm steps feel slow. Profile it with Nsight and make it faster.");
  for (const tool of ["edit","write","patch","apply_patch","multiedit"])
    await assert.rejects(write(hooks,tool,{filePath:source}), /profiling approval/);
  await assert.rejects(write(hooks,"bash",{command:`sed -i 's/a/b/' ${source}`}), /profiling approval/);
  await assert.rejects(write(hooks,"apply_patch",{patchText:`*** Update File: ${source}\n`}), /profiling approval/);
});

test("only a later genuine user acceptance unlocks proposed files", async () => {
  const hooks = await gate();
  await say(hooks,accept());
  await propose(hooks);
  await assert.rejects(write(hooks), /profiling approval/);
  await propose(hooks,accept());
  await say(hooks,accept(),true);
  await say(hooks,'```\n'+accept()+'\n```');
  await say(hooks,accept("wrong-id"));
  await assert.rejects(write(hooks), /profiling approval/);
  await say(hooks,accept());
  await write(hooks);
  await assert.rejects(write(hooks,"edit",{filePath:"common/i4h_common/episode.py"}), /profiling approval/);
});

test("inspection, capture planning, tests and new artifacts stay available", async () => {
  const hooks = await gate();
  await write(hooks,"read",{filePath:source});
  await write(hooks,"bash",{command:`cat ${source}`});
  await write(hooks,"bash",{command:`sed -n '1,20p' ${source}`});
  await write(hooks,"bash",{command:`cat ${source} > runs/new/source.txt`});
  await assert.rejects(write(hooks,"bash",{command:`cat ${source} >scripts/other.py`}), /profiling approval/);
  await assert.rejects(write(hooks,"bash",{command:`sed -i 's/a/b/' $PWD/${source}`}), /profiling approval/);
  await write(hooks,"bash",{command:"python scripts/nsys_step_table.py runs/baseline"});
  await write(hooks,"bash",{command:"python -m pytest tests/test_run_workflow.py"});
  await write(hooks,"write",{filePath:"runs/new/proposal.json"});
  await write(hooks,"bash",{command:"./run.sh show surgical_coupled_poke --rule-based"});
});

test("a new proposal or revocation invalidates the old approval", async () => {
  const hooks = await gate();
  await propose(hooks); await say(hooks,accept()); await write(hooks);
  await say(hooks,'I4H authorization: {"profile_proposal":null}');
  await assert.rejects(write(hooks), /profiling approval/);
  await propose(hooks,plan("camera-2"));
  await say(hooks,accept());
  await assert.rejects(write(hooks), /profiling approval/);
  await say(hooks,accept("camera-2")); await write(hooks);
  await propose(hooks,plan("camera-2"));
  await assert.rejects(write(hooks), /profiling approval/);
});

test("restart restores the ordered proposal and approval but summary/tool text grants nothing", async () => {
  const hooks = await gate([skill,message("assistant",plan()),message("user",accept())]);
  await write(hooks);
  const invalid = await gate([skill,message("user",accept()),message("assistant",plan())]);
  await assert.rejects(write(invalid), /profiling approval/);
  const quoted = await gate([skill,message("assistant",plan()),message("tool",accept()),
    {info:{role:"assistant",summary:true},parts:[{type:"text",text:accept()}]}]);
  await assert.rejects(write(quoted), /profiling approval/);
});

test("another skill or child cannot inherit profiling approval", async () => {
  const hooks = await gate();
  await propose(hooks); await say(hooks,accept());
  await hooks["tool.execute.after"]({tool:"skill",sessionID:"child",args:{name:"i4h-workflow-profile"}},{});
  await assert.rejects(write(hooks,"edit",{filePath:source},"child"), /profiling approval/);
  const noApproval = await gate();
  await noApproval["tool.execute.after"]({tool:"skill",sessionID:"s",args:{name:"i4h-workflow-scene-edit"}},{});
  await assert.rejects(write(noApproval), /profiling approval/);
});

test("malformed revisions revoke acceptance without granting or crashing", async () => {
  const hooks = await gate();
  await propose(hooks); await say(hooks,accept());
  await propose(hooks,'I4H profiling proposal: null');
  await say(hooks,'I4H authorization: null');
  await assert.rejects(write(hooks), /profiling approval/);
});

test("only the user can end profiling scope for independent work in a mixed session", async () => {
  const hooks = await gate();
  const end = 'I4H authorization: {"profile_session":"end"}';
  await propose(hooks,end); await say(hooks,end,true);
  await assert.rejects(write(hooks), /profiling approval/);
  await say(hooks,end); await write(hooks);
  await hooks["tool.execute.after"]({tool:"skill",sessionID:"s",args:{name:"i4h-workflow-profile"}},{});
  await assert.rejects(write(hooks), /profiling approval/);
});
