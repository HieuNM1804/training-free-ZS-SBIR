from pathlib import Path
import json,shutil,hashlib,sys,csv,subprocess as sp
import numpy as np
root=Path(__file__).resolve().parent
jobs=['cls-context-only','conditional-patch-context','frozen-word-contrast','cls-pair-effect','attention-odds','public-noun-control','word-localization','patch-release','position-leverage','head-conditional-null','word-path-intervention','text-mediation','semantic-patch-response','paired-affine-nuisance','content-multiplicity','controlled-vocabulary','nested-vocabulary','query-support-risk','role-exchange-control','exclusive-evidence','depth-evidence','depth-key-value','disjoint-support','word-channel-audit','grid-causal-audit','word-null-control','word-specificity','conditional-inflow','prefix-axial-bias','aligned-patch-readout','head-binding-ratio','inversion-loss-attribution','ordinal-reversal','referent-or-string','phase-information-flow','exchangeable-referents','cross-photo-word-audit','input-position-coupling','recovering-tail-evidence','cross-photo-precision','referent-ambiguity','photo-word-depth','bilateral-word-censoring','latent-description-likelihood','embedding-fisher-geometry','context-excluded-decoding','grammatical-number-invariance']
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
for i,name in enumerate(jobs,238):
 p=root/f'P{i}'; dest=root.parents[1]/'.method-worktrees'/name/'experiments'/name.replace('-','_');assert dest.is_dir()
 rows=[];tim=[]
 for f in sorted(p.glob('*/*/done.json')):
  if i==256 and f.parent.parent.name!='role256c':continue
  r=f.parent;ck=r/f'checks{i}.json';cs=r/'checksums.json'
  if not ck.exists() or not cs.exists():continue
  m=json.loads(f.read_text());c=json.loads(ck.read_text())[f'route{i}'];mf=json.loads(cs.read_text());xs=[];ys=[]
  for file,h in mf:
   a=r/file;assert sha(a)==h;z=np.load(a);xs.append(z['x']);ys.append(z['y'])
  x=np.concatenate(xs);y=np.concatenate(ys);assert len(x)==len(y)==m['nq'] and np.isfinite(x).all();k=int(r.name)+1
  for lab,n in enumerate(m['names']):rows.append([k,n,int(sum(y==lab)),*x[y==lab,:,0].astype(float).mean(0)*100])
  tim.append([k,len(y),m['n'],m['elapsed_p'],m['elapsed'],1000*(m['elapsed']-m['elapsed_p'])/len(y),m['alloc'],max(t['diff']for t in c.values()),max(t['rank']for t in c.values()),max(t['sets']for t in c.values()),max(t['ap']for t in c.values()),m['torch'],m['model']])
 if rows:
  for key,tab in [('class_ap',[['split','class','n',*range(x.shape[1])],*rows]),('runtime',[['split','nq','nphoto','index_s','elapsed_s','query_e2e_ms','alloc_bytes','maxdiff','moves','set_diff','max_dap','torch','checkpoint'],*tim])]:
   with (p/(key+'.csv')).open('w',newline='',encoding='utf8') as out:csv.writer(out).writerows(tab)
 for f in sorted(p.iterdir()):
  if f.is_file() and f.suffix in ['.md','.py','.csv'] and f.name not in ['status.py','checks.py']:shutil.copyfile(f,dest/f.name)
 print(i,len(rows),[a[:3] for a in tim])


