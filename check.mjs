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
for(const id of roles)assert(fs.existsSync('tasks/'+id+'.md'),'Missing task '+id);
const files=execFileSync('git',['ls-files','--cached','--others','--exclude-standard','-z'],{encoding:'utf8'}).split('\0').filter(Boolean);
for(const f of files){
  if(!fs.existsSync(f))continue;
  const stat=fs.lstatSync(f);
  assert(stat.isFile()&&stat.size<=5*1024*1024,'Only regular files under 5 MiB: '+f);
  assert(!/(^|\/)(\.env[^/]*|private|\.venv|\.ssh|datasets?|weights|checkpoints|logs|runs|outputs|summary)(\/|$)|\.(pdf|docx?|pptx?|zip|tar|gz|pth?|ckpt|safetensors|np[yz]|pkl|bin|key|pem|log|xlsx)$/i.test(f),'Keep private: '+f);
  if(f.endsWith('.png')) assert(/^evidence\/[\w]+\/[\w]+\/(tsne|umap)\.png$/.test(f),'Unexpected plot '+f);
  if(!f.endsWith('.png')){
    const s=fs.readFileSync(f,'utf8');
    assert(!/\x00|[A-Z]:[\\/]Users[\\/]|\/home\/[\w.-]+\/|\/Users\/[\w.-]+\/|github_pat_[\w]{20,}|gh[pousr]_[\w]{25,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|[\w.+-]+@[\w.-]+\.[a-z]{2,}/i.test(s),'Check for private paths or identifiers in '+f);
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
  for(const f of ['assets.py','analysis.py','train.py','hypotheses.md','docs/run.md'])assert(fs.existsSync(f)&&fs.statSync(f).size>0,'Missing prerequisite '+f);
  for(const v of [l.release_sha256,l.formula_sha256,l.weights.simclr,l.weights.mae,l.datasets.im.split_sha256,l.datasets.cf.split_sha256])assert(typeof v==='string'&&/^[a-f0-9]{64}$/.test(v),'Invalid lock digest');
  for(const d of ['im','cf'])assert(Number.isSafeInteger(l.datasets[d].n_val)&&l.datasets[d].n_val>0,'Invalid validation size');
}
const complete=present.length===Object.keys(plan).length;
const progress=['## 实验进度','',frozen?'已收到版本锁':'等待正式版本锁','',...Object.entries(plan).map(([p,v])=>'- '+v.owner+' · '+p+' · '+(present.includes(p)?'已提交':'待提交')),'','已收到 '+present.length+'/5 包，文献笔记 '+roles.filter(id=>fs.existsSync('notes/'+id+'.md')).length+'/11。',''];
console.log(progress.join('\n'));
if(process.env.GITHUB_STEP_SUMMARY)fs.appendFileSync(process.env.GITHUB_STEP_SUMMARY,progress.join('\n'));
assert(!present.length||frozen,'Missing lock.json');
for(const args of complete?[[]]:present.map(p=>['--only',p])){
  const result=spawnSync(process.execPath,['merge.mjs',...args],{stdio:'inherit'});
  if(result.status!==0)process.exit(1);
}
if(process.env.GITHUB_OUTPUT)fs.appendFileSync(process.env.GITHUB_OUTPUT,'complete='+complete+'\n');
