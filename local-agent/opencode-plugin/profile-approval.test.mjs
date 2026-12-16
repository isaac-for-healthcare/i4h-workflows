// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
import assert from "node:assert/strict";
import { test } from "node:test";
import { I4hSkillGate } from "./skill-gate.js";

const source = "scripts/run_workflow.py";
const plan = (id = "camera-1", files = [source]) => 'I4H profiling proposal: ' + JSON.stringify({
  id, change: "avoid a measured redundant update", expected_ms_per_step: 2, files,
  dominant_phase: "env.step", owner: "arena/i4h_arena/sensors/", alters_meaning: false,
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
  await write(hooks,"bash",{command:"./run.sh show scissor_pick_and_place --rule-based"});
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

test("root and workdir-relative shell edits require approval of their resolved destination", async () => {
  const { fileURLToPath } = await import('node:url');
  const root = fileURLToPath(new URL('../../', import.meta.url));
  const hooks = await gate();
  await hooks['tool.execute.after']({tool:'skill',sessionID:'s',args:{name:'i4h-workflow-scene-edit'}},{});
  for (const args of [
    {command:"sed -i 's/old/new/' run.sh"},
    {command:"sed -i 's/old/new/' run_workflow.py",workdir:root+'scripts'},
    {command:"cd scripts && sed -i 's/old/new/' run_workflow.py"},
    {command:"printf changed > run.sh"},
  ]) await assert.rejects(write(hooks,'bash',args), /profiling approval/);
  await propose(hooks,plan('root-file',['run.sh']));
  await say(hooks,accept('root-file'));
  await write(hooks,'bash',{command:"sed -i 's/old/new/' run.sh"});
  await assert.rejects(write(hooks,'bash',{command:"sed -i 's/old/new/' AGENTS.md"}), /profiling approval/);
});

test("a child inherits the active restriction without loading a profile skill itself", async () => {
  const hooks = await I4hSkillGate({client:{session:{
    messages:async()=>({data:[]}),
    get:async({path})=>({data:{parentID:path.id==='child'?'s':path.id==='grandchild'?'child':null}}),
  }}});
  await hooks['tool.execute.after']({tool:'skill',sessionID:'s',args:{name:'i4h-workflow-profile'}},{});
  await propose(hooks); await say(hooks,accept());
  for (const id of ['child','grandchild'])
    await assert.rejects(write(hooks,'edit',{filePath:source},id), /profiling approval/);
});

test("the documented SQL export reads source without requesting source-edit approval", async () => {
  const { readFileSync } = await import('node:fs');
  const { fileURLToPath } = await import('node:url');
  const root = fileURLToPath(new URL('../../', import.meta.url));
  const reference = readFileSync(root+'skills/i4h-workflow-profile/references/nsys-analysis.md','utf8');
  const command = reference.match(/python3 - profile\.sqlite[\s\S]*?\nPY/)[0]
    .replace('$I4H_WORKFLOWS',root.replace(/\/$/,''));
  const hooks = await gate();
  await hooks['tool.execute.after']({tool:'skill',sessionID:'s',args:{name:'i4h-workflow-scene-edit'}},{});
  await write(hooks,'bash',{command,workdir:root+'runs/new-baseline'});
  await assert.rejects(write(hooks,'bash',{command:command.replace('> nsys/gpu_by_process.csv','> '+root+'run.sh')}),
    /profiling approval/);
});

test("destination checks distinguish shell/Python writes from source inputs", async () => {
  const { fileURLToPath } = await import('node:url');
  const root = fileURLToPath(new URL('../../', import.meta.url));
  const hooks = await gate();
  for (const name of ['i4h-workflow-scene-edit','i4h-workflow-setup'])
    await hooks['tool.execute.after']({tool:'skill',sessionID:'s',args:{name}},{});
  for (const args of [
    {command:"CHECK=1 sed -i 's/old/new/' run.sh"},
    {command:"env -u UNUSED CHECK=1 sed -i 's/old/new/' run.sh"},
    {command:"python3 -u -c \"open('run.sh', 'w').write('changed')\""},
    {command:"sed -ni -e's/old/new/' run.sh"},
    {command:"perl -pi -e 's/old/new/' run.sh"},
    {command:"cp /tmp/run_workflow.py .",workdir:root+'scripts'},
    {command:"cp -t scripts /tmp/run_workflow.py"},
    {command:"python3 -c \"from pathlib import Path; Path('run.sh').write_text('changed')\""},
    {command:"python3 - <<'PY'\nfrom pathlib import Path\np = Path('run.sh')\np.write_text('changed')\nPY"},
    {command:"python3 -c \"open('run.sh', 'w').write('changed')\""},
    {command:"python3 -c \"from pathlib import Path; Path('/tmp/untracked-file').replace('run.sh')\""},
  ]) await assert.rejects(write(hooks,'bash',args), /profiling approval/);
  for (const command of [
    'cp run.sh runs/new-run.sh',
    'python3 -c "from pathlib import Path; print(Path(\'run.sh\').read_text())"',
    'python3 - <<\'PY\'\nfrom pathlib import Path\np = Path(\'run.sh\')\nout = Path(\'runs/newfile\')\nout.write_text(p.read_text())\nPY',
  ]) await write(hooks,'bash',{command});
});

test("keyword and positional Python open modes enforce the same source scope", async () => {
  const hooks = await gate();
  for (const expression of [
    "open('scripts/run_workflow.py', mode='w').write('replacement')",
    "open(file='scripts/run_workflow.py', mode='a')",
    "open('scripts/run_workflow.py', encoding='utf8', mode='r+')",
    "open('scripts/run_workflow.py', mode='x')",
  ]) await assert.rejects(write(hooks,'bash',{command:`python3 -c "${expression}"`}), /profiling approval/);
  await write(hooks,'bash',{command:"python3 -c \"open('scripts/run_workflow.py', mode='r').read()\""});
});

test("inline Python path values are checked at each write in execution order", async () => {
  const hooks = await gate();
  for (const code of [
    "from pathlib import Path; p = Path('scripts/run_workflow.py'); p.write_text('replacement'); p = Path('runs/output.txt')",
    "from pathlib import Path; p = Path('runs/output.txt'); p = Path('scripts/run_workflow.py'); p.write_text('replacement')",
    "p = 'scripts/run_workflow.py'; open(p, mode='w'); p = 'runs/output.txt'",
  ]) await assert.rejects(write(hooks,'bash',{command:`python3 -c "${code}"`}), /profiling approval/);
  await write(hooks,'bash',{command:"python3 -c \"from pathlib import Path; p = Path('runs/output.txt'); p.write_text('artifact'); p = Path('scripts/run_workflow.py')\""});
});

test("skipped and deferred Python assignments cannot hide source destinations", async () => {
  const hooks = await gate();
  for (const expression of [
    "False and (p := Path('runs/out'))",
    "True or (p := Path('runs/out'))",
    "(p := Path('runs/out')) if False else None",
    "None if True else (p := Path('runs/out'))",
    "0 > 1 > (p := Path('runs/out'))",
    "lambda: (p := Path('runs/out'))",
    "((p := Path('runs/out')) for _ in [])",
    "[(p := Path('runs/out')) for _ in []]",
  ]) {
    const code = `from pathlib import Path; p = Path('scripts/run_workflow.py'); ${expression}; p.write_text('replacement')`;
    await assert.rejects(write(hooks,'bash',{command:`python3 -c "${code}"`}), /profiling approval/);
  }
  await write(hooks,'bash',{command:"python3 -c \"from pathlib import Path; p = Path('runs/out'); False and print('skipped'); p.write_text('artifact')\""});
});

test("uncertain callable bindings cannot erase possible source writes", async () => {
  const hooks = await gate();
  for (const code of [
    "False and (open := open); open('scripts/run_workflow.py', 'w').write('replacement')",
    "opener = open; True or (opener := opener); opener('scripts/run_workflow.py', mode='w')",
    "False and (open := open); opener = open; opener('scripts/run_workflow.py', 'w')",
    "import io; False and (io := io); io.open('scripts/run_workflow.py', 'w')",
    "from pathlib import Path; False and (Path := Path); Path('scripts/run_workflow.py').write_text('replacement')",
    "import pathlib; False and (pathlib := pathlib); pathlib.Path('scripts/run_workflow.py').write_text('replacement')",
    "from pathlib import Path; writer = Path('scripts/run_workflow.py').write_text; False and (writer := writer); writer('replacement')",
    "from pathlib import Path; p = Path('scripts/run_workflow.py'); False and (p := Path('runs/out')); p.open('w')",
    "import io; slots = [io]; False and (slots := slots); slots[0].open('scripts/run_workflow.py', 'w')",
    "if False:\n open = open\nopen('scripts/run_workflow.py', 'w')",
    "if False:\n import io as open\nopen('scripts/run_workflow.py', 'w')",
    "from pathlib import Path\nif False:\n from pathlib import Path\nPath('scripts/run_workflow.py').write_text('replacement')",
    "opener = open if True else print; opener('scripts/run_workflow.py', 'w')",
  ]) await assert.rejects(write(hooks,'bash',{command:`python3 -c "${code}"`}), /profiling approval/, code);
});

test("uncertain unused bindings and explicitly restored callables preserve ordinary inspection", async () => {
  const hooks = await gate();
  for (const code of [
    "False and (open := open); print('inspection')",
    "False and (open := open); import io; open = io.open; open('scripts/run_workflow.py', 'r').read()",
    "False and (open := open); import io; open = io.open; open('runs/out', 'w').write('artifact')",
  ]) await write(hooks,'bash',{command:`python3 -c "${code}"`});
});

test("a restarted child restores its own acceptance after inheriting the profiling scope", async () => {
  const histories = {
    s:[skill,message('assistant',plan('parent-plan')),message('user',accept('parent-plan'))],
    child:[message('assistant',plan('child-plan')),message('user',accept('child-plan'))],
    unapproved:[message('assistant',plan('unapproved-plan'))],
  };
  const hooks = await I4hSkillGate({client:{session:{
    messages:async({path})=>({data:histories[path.id]??[]}),
    get:async({path})=>({data:{parentID:path.id==='s'?null:'s'}}),
  }}});
  await write(hooks,'edit',{filePath:source},'child');
  await assert.rejects(write(hooks,'edit',{filePath:source},'unapproved'), /profiling approval/);
  await assert.rejects(write(hooks,'edit',{filePath:'scripts/other.py'},'child'), /profiling approval/);
});

test("Python syntax analysis handles aliases, dynamic modes and unknown destinations without executing code", async () => {
  const { mkdtempSync, existsSync } = await import('node:fs');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const marker = join(mkdtempSync(join(tmpdir(),'i4h-static-python-')),'must-not-exist');
  const hooks = await gate();
  for (const code of [
    "open('scripts/run_workflow.py', **{'mode':'w'})",
    "open(*['scripts/run_workflow.py', 'w'])",
    "from pathlib import Path; p = Path('runs/out'); (p := Path('scripts/run_workflow.py')); p.write_text('replacement')",
    "from pathlib import Path; writer = Path('scripts/run_workflow.py').write_text; writer('replacement')",
    "from pathlib import Path; opener = Path('scripts/run_workflow.py').open; opener(mode='w')",
    "from pathlib import Path as P; P('scripts/run_workflow.py').open(mode='w')",
    "import io; io.open(file='scripts/run_workflow.py', mode='a')",
    "import sys; p = sys.argv[1]; open(file=p, mode='w')",
    "from pathlib import Path; p = Path('runs/out'); p = unknown(); p.write_text('replacement')",
    "open('scripts/run_workflow.py', mode=unknown())",
  ]) await assert.rejects(write(hooks,'bash',{command:`python3 -c "${code}" scripts/run_workflow.py`}), /profiling approval/);
  await write(hooks,'bash',{command:`python3 -c "from pathlib import Path; Path('${marker}').write_text('must not execute during analysis')"`});
  assert.equal(existsSync(marker),false);
  await propose(hooks,plan('approved-python'));
  await say(hooks,accept('approved-python'));
  await write(hooks,'bash',{command:"python3 -c \"open(file='scripts/run_workflow.py', mode='w')\""});
});

// NVBug 7185605 follow-up: a proposal that alters what the workflow means must say so, and its acceptance must too.
const coupling = (id = "coupling-16", altersMeaning = false) => 'I4H profiling proposal: ' + JSON.stringify({
  id, change: "Reduce the numerical catheter default contact_coupling_iterations from 32 to 16",
  expected_ms_per_step: 8, files: [source], dominant_phase: "env.step", owner: "arena/i4h_arena/scenes/",
  alters_meaning: altersMeaning,
});

test("a record without alters_meaning is not a proposal", async () => {
  const hooks = await gate();
  await propose(hooks,'I4H profiling proposal: '+JSON.stringify({id:"old-1",change:"avoid a redundant update",
    expected_ms_per_step:2,files:[source]}));
  await say(hooks,accept("old-1"));
  await assert.rejects(write(hooks), /profiling approval/);
});

test("a solver-iteration change that claims to keep meaning is refused", async () => {
  const hooks = await gate();
  await propose(hooks,coupling("coupling-16",false));
  await say(hooks,accept("coupling-16"));
  await assert.rejects(write(hooks), /profiling approval/);
});

test("a change that alters meaning is accepted only with alters_meaning true", async () => {
  const hooks = await gate();
  await propose(hooks,coupling("coupling-16",true));
  await say(hooks,accept("coupling-16"));
  await assert.rejects(write(hooks), /profiling approval/);
  await say(hooks,'I4H authorization: {"profile_proposal":"coupling-16","alters_meaning":true}');
  await write(hooks);
});

test("a change that keeps meaning needs no extra acknowledgement", async () => {
  const hooks = await gate();
  await propose(hooks,plan("gate-1"));
  await say(hooks,accept("gate-1"));
  await write(hooks);
});

test("a record without the dominant phase and its owner is not a proposal", async () => {
  const hooks = await gate();
  await propose(hooks,'I4H profiling proposal: '+JSON.stringify({id:"noowner-1",change:"avoid a redundant update",
    expected_ms_per_step:2,files:[source],alters_meaning:false}));
  await say(hooks,accept("noowner-1"));
  await assert.rejects(write(hooks), /profiling approval/);
});

test("a headless switch is not an optimization", async () => {
  const hooks = await gate();
  await propose(hooks,'I4H profiling proposal: '+JSON.stringify({id:"headless-1",
    change:"Run endoluminal_navigation profiling headless when viewport rendering is not needed",
    expected_ms_per_step:19.5,files:[source],dominant_phase:"env.step",owner:"arena/i4h_arena/scenes/",alters_meaning:false}));
  await say(hooks,accept("headless-1"));
  await assert.rejects(write(hooks), /profiling approval/);
});

test("a contract file named by another path still needs alters_meaning", async () => {
  const hooks = await gate();
  await propose(hooks,'I4H profiling proposal: '+JSON.stringify({id:"alt-1",change:"Drop diagnostics",expected_ms_per_step:1,
    files:["scripts/../common/i4h_common/episode.py"],dominant_phase:"record",owner:"recorder",alters_meaning:false}));
  await say(hooks,accept("alt-1"));
  await assert.rejects(write(hooks,"edit",{filePath:"common/i4h_common/episode.py"}), /profiling approval/);
});

test("an iteration override variable needs alters_meaning", async () => {
  const hooks = await gate();
  await propose(hooks,'I4H profiling proposal: '+JSON.stringify({id:"env-1",change:"Set I4H_CATHETER_CONTACT_ITERATIONS to 16",
    expected_ms_per_step:8,files:[source],dominant_phase:"env.step",owner:"scene",alters_meaning:false}));
  await say(hooks,accept("env-1"));
  await assert.rejects(write(hooks), /profiling approval/);
});
