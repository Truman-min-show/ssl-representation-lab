import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import {fileURLToPath} from 'node:url';
import {spawnSync,execFileSync} from 'node:child_process';

test('Empty, one packet, all packets, missing proof and incompatible versions',async t=>{
  const src=fileURLToPath(new URL('../',import.meta.url));
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),'ssl-lab-test-'));
  t.after(()=>fs.rmSync(dir,{recursive:true,force:true}));
  const put=(f,x)=>{const dest=path.join(dir,f);fs.mkdirSync(path.dirname(dest),{recursive:true});fs.writeFileSync(dest,JSON.stringify(x));};
  for(const f of ['.gitignore','check.mjs','packets.json','packet.example.json','merge.mjs'])fs.copyFileSync(path.join(src,f),path.join(dir,f));
  const env={...process.env};for(const k of ['GITHUB_OUTPUT','GITHUB_STEP_SUMMARY','GIT_DIR','GIT_WORK_TREE','GIT_INDEX_FILE'])delete env[k];
  execFileSync('git',['init','--quiet'],{cwd:dir,env});
  for(let i=1;i<=11;i++)put('tasks/'+String(i).padStart(2,'0')+'.md','test');
  const run=(ok=true)=>{const r=spawnSync(process.execPath,['check.mjs'],{cwd:dir,env,encoding:'utf8'});assert.equal(r.status,ok?0:1,r.stdout+r.stderr);return r.stdout;};
  run();
  await t.test('Independent plots remain separate from packet evidence',()=>{
    const git=(...args)=>execFileSync('git',args,{cwd:dir,env,encoding:'utf8'});
    const names=['tsne','umap','curve','spectrum','stats','head_spectrum'];
    const plots=names.map(name=>'contributions/01/'+name+'.png');
    plots.push('contributions/09/im-04/R8_trial/curve.png',
               'contributions/10/stats.png','contributions/11/umap.png');
    for(const f of plots)put(f,'synthetic');
    const visible=git('ls-files','--others','--exclude-standard','-z','--','contributions').split('\0').filter(Boolean);
    assert.deepEqual(visible.sort(),plots.sort());
    const progress=run();
    assert.match(progress,/独立成果目录编号 01、09、10、11/);
    assert.match(progress,/已收到 0\/5 包/);
    for(const f of ['contributions/00/curve.png','contributions/12/curve.png',
                    'contributions/4/tsne.png','contributions/04/bad.dir/umap.png',
                    'contributions/04/private/curve.png','contributions/04/sample.png']){
      put(f,'synthetic');
      git('add','--force','--',f); // CI must reject even forcibly tracked files.
      run(false);
      git('rm','--cached','--quiet','--',f);
      fs.unlinkSync(path.join(dir,f));
    }
    const oversized=path.join(dir,plots[0]);
    fs.truncateSync(oversized,5*1024*1024+1);
    run(false);
    fs.unlinkSync(oversized);
    run();
  });
  put('notes/1.md','bad number');run(false);fs.unlinkSync(path.join(dir,'notes/1.md'));
  put('notes/01.md','valid');run();
  const hash='a'.repeat(64), ds={split_sha256:hash,n_val:128};
  const lock={protocol:'pr1-v1',seed:42,release_sha256:hash,formula_sha256:hash,weights:{mae:hash,simclr:hash},datasets:{im:ds,cf:ds}};
  for(const f of ['assets.py','analysis.py','train.py','hypotheses.md','docs/run.md','docs/sources.md','docs/metrics.md'])put(f,'test only');
  put('lock.json',lock);
  const plan=JSON.parse(fs.readFileSync(path.join(dir,'packets.json'),'utf8'));
  const docs=[];
  for(const [packet,spec] of Object.entries(plan)){
    const doc={packet,operator:spec.owner,lock,runs:[]};
    for(const id of spec.runs){
      const method=id.split('_').at(-1),train=method!=='raw',paired=train&&method!=='random';
      const metrics={norm_mean:1,intra_l2:1,inter_l2:2,intra_cos:0.2,inter_cos:0.6,alignment:1,uniformity:-1,feat_e10:0.4,feat_e50:0.8,top1:train?0.6:null,auc:train?0.7:null,f1:train?0.5:null,paired_cos:paired?(method==='lp'?1:method==='r8'?0.9:0.8):null,overlap10:paired?0.8:null,head_e10:method==='lp'?0.6:null};
      const evidence=['stats.csv','spectrum.csv','tsne.png','umap.png','run.json',...(train?['curve.csv']:[]),...(method==='lp'?['head_spectrum.csv']:[])].map(f=>'evidence/'+packet+'/'+id+'/'+f);
      for(const f of evidence)put(f,'synthetic');
      doc.runs.push({id,n_val:128,metrics,evidence,retained:'fixture'});
    }
    put('inbox/'+packet+'.json',doc);docs.push(doc);
    if(!docs.length)run(false); // The findings note must be in the same delivery.
    put('findings/'+spec.owner+'.md','synthetic results');
    if(docs.length===1)run();
  }
  run();
  const disallowed='evidence/'+docs[0].packet+'/'+docs[0].runs[0].id+'/curve.png';
  put(disallowed,'synthetic');run(false);fs.unlinkSync(path.join(dir,disallowed));
  // All six distinct pairs of the four unit vertices have squared distance 8/3.
  await t.test('Uniformity accepts a regular tetrahedron and both endpoints, rejects outliers',()=>{
    const points=[[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]].map(p=>p.map(v=>v/Math.sqrt(3)));
    const kernel=points.flatMap((p,i)=>points.slice(i+1).map(q=>
      Math.exp(-2*p.reduce((sum,x,j)=>sum+(x-q[j])**2,0))));
    assert.equal(kernel.length,6);
    const u=Math.log(kernel.reduce((a,b)=>a+b,0)/kernel.length);
    assert.ok(Math.abs(u+16/3)<1e-12);
    const doc=structuredClone(docs[0]),file='inbox/'+doc.packet+'.json';
    for(const [value,expected] of [[u,true],[-8,true],[0,true],[-8.001,false],[0.001,false]]){
      doc.runs[0].metrics.uniformity=value;
      put(file,doc);
      run(expected);
    }
    put(file,docs[0]);
    run();
  });
  const lines=f=>fs.readFileSync(path.join(dir,'summary',f),'utf8').trim().split('\n');
  assert.equal(lines('table.csv').length,19);
  assert.equal(lines('rank.csv').length,5);
  assert(Math.abs(Number(lines('rank.csv')[1].split(',').at(-1))-0.1)<1e-6);
  for(const mutate of [d=>d.lock.seed=1,d=>d.runs[0].evidence=[],d=>d.runs[1].id=d.runs[0].id,d=>d.runs[1].metrics.auc=10,d=>d.operator='name']){
    const doc=structuredClone(docs[0]);mutate(doc);put('inbox/'+doc.packet+'.json',doc);
    run(false);assert.equal(lines('table.csv').length,1);
  }
});
