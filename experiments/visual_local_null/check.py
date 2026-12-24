from pathlib import Path
import hashlib,json,numpy as np
D=Path('ket-qua/anh-anh/P130');R=D.parent/'P128';sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();rd=lambda p:json.loads(p.read_bytes());S=Path(__file__).parent
lock=rd(D/'pair_lock.json');assert lock['code']==hashlib.sha256((S/'compare.py').read_text().encode()).hexdigest() and lock['plan']==sha(D/'plan.md')
def load(p,name,k):
 v=[]
 for i in (0,1):
  f=p/f'{name}{i}.npz';m=rd(p/f"{'done' if name=='obs' else name}{i}.json");assert sha(f)==m['sha'];v.append(np.load(f)[k])
 return np.concatenate(v)
h=load(R,'obs','hist');links=load(R,'pair','links');rows=load(D,'pair','rows');ref=load(D.parent/'P129','pair','rows');y=h[:,0].astype(int);sel=links[:,0]!=links[:,1];assert sel.sum()==14178
np.testing.assert_allclose(rows[...,:2],ref[...,1:3],rtol=0,atol=1e-14)
assert np.isfinite(rows).all() and rows.min()>=0;t=np.stack([rows[sel&(y==i)].sum(0) for i in range(25)])
B=np.random.default_rng(42).multinomial(25,[.04]*25,10000)
def ci(x):return [x.mean(),*np.percentile(B@x/25,[2.5,97.5]),int((x>0).sum())]
out={};v={}
for j,name in enumerate(['Qfix','Pfix','FP']):
 for k,tag in enumerate(['same','other']):
  b,c=t[:,k,j,:2].T
  for m,side in [(2,'J'),(5,'I')]:
   bm,cm,em=t[:,k,j,m:m+3].T;assert (bm>0).all() and (bm<=b+1.e-9).all() and (cm<=c+1.e-9).all();s=name+'_'+tag+'_'+side;v[s]=(cm-em)/bm;out[s]=[ci(z) for z in [bm/b,cm/bm,em/bm,v[s],(cm-em)/b]]
   if k:print(s,np.round(np.array(out[s])[:,:3]*100,3).tolist())
for side in 'IJ':
 out['P-Q'+side]=ci(v['Pfix_other_'+side]-v['Qfix_other_'+side]);print(side,out['P-Q'+side])
out['pass']=all(out['Qfix_other_'+side][3][1]>0 and out['Qfix_other_'+side][0][1]>.5 for side in 'IJ');print('pass',out['pass']);out['byclass']=t.tolist();f=D/'decision.json';b=json.dumps(out,indent=1).encode();assert not f.exists() or f.read_bytes()==b;f.write_bytes(b)
