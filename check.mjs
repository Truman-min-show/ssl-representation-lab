import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {execFileSync, spawnSync} from 'node:child_process';
import assert from 'node:assert/strict';
process.chdir(path.dirname(fileURLToPath(import.meta.url)));
const read = f => JSON.parse(fs.readFileSync(f,'utf8').replace(/^\uFEFF/,''));
const plan=read('packets.json'), ids=Object.values(plan).flatMap(p=>p.runs);
assert.equal(ids.length,18);
assert.equal(new Set(ids).size,18);
const roles=Array.from({length:11},(_,i)=>String(i+1).padStart(2,'0'));
const packetPlot=/^evidence\/\w+\/\w+\/(tsne|umap)\.png$/;
const contributionPlot=/^contributions\/(0[1-9]|1[01])\/(?:[A-Za-z0-9_-]+\/)*(tsne|umap|curve|spectrum|stats|head_spectrum)\.png$/;
for(const id of roles)assert(fs.existsSync('tasks/'+id+'.md'),'Missing task '+id);
const files=execFileSync('git',['ls-files','--cached','--others','--exclude-standard','-z'],{encoding:'utf8'}).split('\0').filter(Boolean);
for(const f of files){
  if(!fs.existsSync(f))continue;
  const stat=fs.lstatSync(f);
  assert(stat.isFile()&&stat.size<=5*1024*1024,'Only regular files under 5 MiB: '+f);
  assert(!/(^|\/)(\.env[^/]*|private|\.venv|\.ssh|datasets?|weights|checkpoints|logs|runs|outputs|summary)(\/|$)|\.(pdf|docx?|pptx?|zip|tar|gz|pth?|ckpt|safetensors|np[yz]|pkl|bin|key|pem|log|xlsx)$/i.test(f),'Keep private: '+f);
  if(/\.png$/i.test(f)){
    assert(packetPlot.test(f)||contributionPlot.test(f),'Unexpected plot '+f);
  }else{
    const s=fs.readFileSync(f,'utf8');
    assert(!/\x00|[A-Z]:[\\/]Users[\\/]|\/home\/[\w.-]+\/|\/Users\/[\w.-]+\/|github_pat_[\w]{20,}|gh[pousr]_[\w]{25,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|[\w.+-]+@[\w.-]+\.[a-z]{2,}/i.test(s),'Check for private paths or identifiers in '+f);
  }
}
const hasText=f=>fs.existsSync(f)&&fs.statSync(f).isFile()&&fs.readFileSync(f,'utf8').replace(/^\uFEFF/,'').trim().length>0;
for(const folder of ['notes','findings','status']){
  const allowed=folder==='findings'?Object.values(plan).map(v=>v.owner):roles;
  if(fs.existsSync(folder))for(const name of fs.readdirSync(folder)){
    if(name==='.gitkeep')continue;
    assert(allowed.some(id=>name===id+'.md')&&hasText(folder+'/'+name),'Expected a non-empty numbered file: '+folder+'/'+name);
  }
}
const inbox=fs.existsSync('inbox')?fs.readdirSync('inbox').filter(f=>f!=='.gitkeep'):[];
const present=Object.keys(plan).filter(p=>inbox.includes(p+'.json'));
assert.equal(inbox.length,present.length,'Unexpected filename in inbox');
if(fs.existsSync('evidence'))for(const p of fs.readdirSync('evidence'))if(p!=='.gitkeep')assert(present.includes(p),'Missing result for evidence/'+p);
const frozen=fs.existsSync('lock.json');
if(frozen){
  const l=read('lock.json');
  assert(l.protocol==='pr1-v1'&&l.seed===42,'Unexpected protocol');
  for(const f of ['assets.py','analysis.py','train.py','hypotheses.md','docs/run.md','docs/sources.md','docs/metrics.md'])assert(fs.existsSync(f)&&fs.statSync(f).size>0,'Missing prerequisite '+f);
  for(const v of [l.release_sha256,l.formula_sha256,l.weights.simclr,l.weights.mae,l.datasets.im.split_sha256,l.datasets.cf.split_sha256])assert(typeof v==='string'&&/^[a-f0-9]{64}$/.test(v),'Invalid lock digest');
  for(const d of ['im','cf'])assert(Number.isSafeInteger(l.datasets[d].n_val)&&l.datasets[d].n_val>0,'Invalid validation size');
}
for(const [p,{owner}] of Object.entries(plan)){
  assert.equal(hasText('findings/'+owner+'.md'),present.includes(p),'Submit inbox/'+p+'.json and findings/'+owner+'.md together');
}
const complete=present.length===Object.keys(plan).length;
const missingNotes=roles.filter(id=>!hasText('notes/'+id+'.md'));
const contributors=roles.filter(id=>files.some(f=>f.startsWith('contributions/'+id+'/')));
const progress=['## 实验进度','',
  '独立成果目录编号 '+(contributors.join('、')||'暂无')+'。另查 status/ 与 [#13 协调表](https://github.com/Truman-min-show/ssl-representation-lab/issues/13#issuecomment-8174194735)。',
  '下列统计只含统一汇总包。未交包不能推断未开跑。01 可协助实验，请在 #13 按运行 ID 登记和交接。','',
  frozen?'已收到版本锁':'等待正式版本锁','',...Object.entries(plan).map(([p,v])=>'- '+v.owner+' · '+p+' · '+(present.includes(p)?'已提交':'待提交')),'','已收到 '+present.length+'/5 包，文献笔记 '+(roles.length-missingNotes.length)+'/11。','待交短稿编号 '+(missingNotes.join('、')||'无'),'','以下仅表示文件已存在，内容须复核。',...['hypotheses.md','docs/sources.md','docs/metrics.md','docs/run.md','review/literature.md','report/experiment.md','audit/validation.md'].map(f=>'- '+(hasText(f)?'已收 ':'待交 ')+f),''];
console.log(progress.join('\n'));
if(process.env.GITHUB_STEP_SUMMARY)fs.appendFileSync(process.env.GITHUB_STEP_SUMMARY,progress.join('\n'));
assert(!present.length||frozen,'Missing lock.json');
for(const args of complete?[[]]:present.map(p=>['--only',p])){
  const result=spawnSync(process.execPath,['merge.mjs',...args],{stdio:'inherit'});
  if(result.status!==0)process.exit(1);
}
if(process.env.GITHUB_OUTPUT)fs.appendFileSync(process.env.GITHUB_OUTPUT,'complete='+complete+'\n');
