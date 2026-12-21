// Local data-only preflight. No training, network or external commands.
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {isDeepStrictEqual} from 'node:util';
const root = path.dirname(fileURLToPath(import.meta.url));
process.chdir(root);
const read = p => JSON.parse(fs.readFileSync(p,'utf8').replace(/^\uFEFF/, ''));
const plan=read('packets.json'), template=read('packet.example.json');
const args=process.argv.slice(2), only=args[1];
if(args.length && (args.length!==2 || args[0]!=='--only' || !Object.hasOwn(plan,only))){
  console.error('Usage: node merge.mjs [--only cf_mae]');process.exit(2);
}
const errors=[], info=[], rows=[], pairs=[], slots=new Map();
const fail=(p,s)=>errors.push((Object.hasOwn(plan,p)?plan[p].owner+' '+p:p)+' | '+s);
const keys=Object.keys(template.runs[0].metrics);
const header=['packet','id','n_val',...keys,'ratio_l2','ratio_cos','drift'];
const rankHeader=['packet','drift_r8','drift_r16','delta_16_minus_8'];
const write=(f,cols,values)=>fs.writeFileSync('summary/'+f,'\uFEFF'+[cols,...values].map(a=>a.join(',')).join('\r\n')+'\r\n');
if(!only){
  fs.mkdirSync('summary',{recursive:true});
  write('table.csv',header,[]);write('rank.csv',rankHeader,[]);
  fs.writeFileSync('summary/check.txt','未完成，请检查输入。');
}
let lock;
try{
  lock=read('lock.json');
  if(lock?.protocol!=='pr1-v1'||lock.seed!==42)throw Error('协议或 seed 不符');
  const hashes=[lock.release_sha256,lock.formula_sha256,lock.weights.simclr,lock.weights.mae];
  for(const d of ['im','cf']){
    const {n_val,split_sha256}=lock.datasets[d]; hashes.push(split_sha256);
    if(!Number.isSafeInteger(n_val)||n_val<1)throw Error(d+' 样本数错误');
  }
  if(!hashes.every(h=>typeof h==='string'&&/^[a-f0-9]{64}$/.test(h)))throw Error('摘要缺失或格式错误');
}catch(e){fail('03','需要有效 lock.json。'+e.message);lock=null;}
for (const f of fs.existsSync('inbox')?fs.readdirSync('inbox').filter(n=>n.toLowerCase().endsWith('.json')):[]){
  if(only&&f!==only+'.json')continue;
  try{
    const p=f.slice(0,-5);
    if(!Object.hasOwn(plan,p))throw Error('陌生或重复的文件名，请仅保留指定包');
    const doc=read('inbox/'+f);
    if(doc?.packet!==p||slots.has(p))throw Error('文件名和包名不匹配，或重复提交');
    slots.set(p,doc);
  }catch(e){fail(f,e.message);}
}
function validFile(f){
  try{
    const file=fs.realpathSync(f),rel=path.relative(fs.realpathSync(root),file);
    if(rel.startsWith('..')||path.isAbsolute(rel))return false;
    const st=fs.statSync(file);return st.isFile()&&st.size>0;
  }catch{return false;}
}
for(const p of only?[only]:Object.keys(plan)){
  const doc=slots.get(p);
  if(!doc){fail(p,'缺少 inbox/'+p+'.json');continue;}
  if(!lock||!isDeepStrictEqual(doc.lock,lock))fail(p,'冻结配置不一致，核对版本、权重和划分');
  if(typeof doc.operator!=='string'||!/^(0[1-9]|1[01])$/.test(doc.operator))fail(p,'operator 只允许两位任务编号');
  else info.push(p+'  '+doc.operator.replace(/[\r\n]/g,' '));
  const ids=plan[p].runs;
  if(!Array.isArray(doc.runs)||doc.runs.length!==ids.length) {fail(p,'运行数量错误，应为 '+ids.length);continue;}
  const drift={};
  for(const id of ids){
    const matches=doc.runs.filter(r=>r?.id===id);
    const err=s=>fail(p,id+' '+s);
    if(matches.length!==1){err('缺失或重复');continue;}
    const r=matches[0],m=r.metrics,method=id.split('_').at(-1);
    const trained=method!=='raw',paired=trained&&method!=='random';
    if(!lock||r.n_val!==lock.datasets[id.split('_')[0]].n_val)err('验证样本数不符');
    if(typeof r.retained!=='string'||!/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}$/.test(r.retained))err('缺大文件归档索引');
    const files=['stats.csv','spectrum.csv','tsne.png','umap.png','run.json'];
    if(trained)files.push('curve.csv');
    if(method==='lp')files.push('head_spectrum.csv');
    for(const f of files){
      const full='evidence/'+p+'/'+id+'/'+f;
      if(!Array.isArray(r.evidence)||!r.evidence.includes(full)||!validFile(full))err('缺证据 '+full);
    }
    if(!m||typeof m!=='object'){err('缺指标');continue;}
    for(const k of keys){
      const v=m[k];
      const applicable=['top1','auc','f1'].includes(k)?trained:['paired_cos','overlap10'].includes(k)?paired:k==='head_e10'?method==='lp':true;
      if(!applicable){if(v!==null)err(k+' 应为 null');continue;}
      if(!Number.isFinite(v)){err(k+' 缺失或非有限数');continue;}
      const [lo,hi]=k==='uniformity'?[-4,0]:k==='alignment'?[0,4]:k==='paired_cos'?[-1,1]:k.endsWith('_cos')?[0,2]:(k.endsWith('_l2')||k==='norm_mean')?[0,Infinity]:[0,1];
      if(v<lo-1e-6||v>hi+1e-6)err(k+' 超出取值范围');
    }
    if(!(m.inter_l2>0&&m.inter_cos>0&&m.norm_mean>0))err('范数或类间距离异常');
    if(m.feat_e10>m.feat_e50+1e-6)err('累计能量非单调');
    if(!keys.every(k=>m[k]===null||Number.isFinite(m[k])))continue;
    drift[method]=paired?1-m.paired_cos:null;
    rows.push([p,id,r.n_val,...keys.map(k=>m[k]),m.intra_l2/m.inter_l2,m.intra_cos/m.inter_cos,drift[method]]);
  }
  if(p!=='random')pairs.push([p,drift.r8,drift.r16,drift.r16-drift.r8]);
}
const report=[errors.length?'未通过，禁止使用未核对汇总':'结构校验通过，仍需核对证据。共 '+rows.length+' 行。',...errors,...info].join('\n')+'\n';
if(!only){
  if(!errors.length){write('table.csv',header,rows);write('rank.csv',rankHeader,pairs);}
  fs.writeFileSync('summary/check.txt',report);
}
console.log(report);if(errors.length)process.exitCode=1;
