"""Evaluator-side audit of saved AP values. Never imported by the retriever."""
from pathlib import Path
import numpy as np, ast, csv, hashlib, json, sys
root=Path(__file__).resolve().parent
out=root/('sq_full08' if len(sys.argv)==1 else sys.argv[1])
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
pre=json.loads((root/'pre.json').read_bytes())
for f,h in pre.items():assert sha(f)==h, f
s=json.loads((out/'summary.json').read_bytes());a=json.loads((out/'audit.json').read_bytes())
assert a['rejected_two'] and all(x['passed'] for x in a['modes'].values())
assert sha(out/'paired.npz')==s['paired_sha256'] and sha(out/'audit.json')==s['audit_sha256']
assert all(pre[k]==v for k,v in s['code_sha256'].items())
z=np.load(out/'paired.npz',allow_pickle=False); names=z['classes'];c=z['class_ids'];m=list(z['modes']);ids=z['sketches']
assert len(set(ids))==len(ids)==14179 and s['full'] and s['split']=='sketchy_1'
assert hashlib.sha256('\n'.join(ids).encode()).hexdigest()==s['query_ids_sha256']
assert all(Path(x).parent.name==names[i] for x,i in zip(ids,c))
assert len(names)==25 and len(m)==49 and s['worker']['photos']==17100
assert all(np.isfinite(z[k]).all() for k in s['fields'])
assert np.array_equal(z['entered200']-z['left200'],z['hits200']-z['hits200'][:,[0]+[1+16*(j//16) for j in range(48)]])
suff=ast.literal_eval(next(n.value for n in ast.parse(Path('experiments/one_sketch/menu.py').read_bytes()).body if isinstance(n,ast.Assign) and n.targets[0].id=='SUFFIX'))
def desc(k):
    b,q,p=m[k].split(':')
    return dict(baseline=b,pair=q+':'+p,sketch='a drawing of a {word}'+suff[q][0],photo='a photo of the {word}'+suff[p][0])
def save(file,rows):
    with (out/file).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
D=np.stack([z[k].astype(float)*(100 if i<3 else 1) for i,k in enumerate(s['fields'])],-1)
A=np.stack([D[c==i].mean(0) for i in range(25)])
g=D.mean(0);wins=[];grid=[];fixed=[]
for j,b in enumerate(m):
 assert np.allclose(g[j,0],100*s['results'][b]['means']['ap_all'],atol=.0002)
 if j==0:continue
 lo=1+16*((j-1)//16)
 fixed.append(dict(**desc(j),**dict(zip(s['fields'],g[j])),delta=g[j,0]-g[lo,0]))
 for i,name in enumerate(names):
  row=dict(category=name,N=int((c==i).sum()),**desc(j),**dict(zip(s['fields'],A[i,j])),gain=A[i,j,0]-A[i,lo,0]);grid.append(row)
  if j==lo+np.argmax(A[i,lo:lo+16,0]):wins.append(row)
assert len(wins)==75 and len(grid)==1200
save('class_winners.csv',wins);save('all_pairs_by_class.csv',grid);save('fixed.csv',fixed)
for script in ['rank_errors','head_loss','zero_transfer']:
 import subprocess
 subprocess.run([sys.executable,str(root/(script+'.py')),out.name],check=True)
