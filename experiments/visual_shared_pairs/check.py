from pathlib import Path
import hashlib,json,numpy as np
D=Path('ket-qua/anh-anh/P129');R=D.parent/'P128';sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();rd=lambda p:json.loads(p.read_bytes());S=Path(__file__).parent
lock=rd(D/'pair_lock.json');assert lock['code']==hashlib.sha256((S/'compare.py').read_text().encode()).hexdigest() and lock['plan']==sha(D/'plan.md')
def load(p,name,k):
 v=[]
 for i in (0,1):
  f=p/f'{name}{i}.npz';m=rd(p/f"{'done' if name=='obs' else name}{i}.json");assert sha(f)==m['sha'];v.append(np.load(f)[k])
 return np.concatenate(v)
h=load(R,'obs','hist');links=load(R,'pair','links');rows=load(D,'pair','rows');ref=load(R,'pair','rows')[:,0,:,0];y=h[:,0].astype(int);sel=links[:,0]!=links[:,1];assert sel.sum()==14178
for j in range(2):np.testing.assert_allclose(rows[:,j,:,0],ref,rtol=0,atol=1e-14)
assert np.isfinite(rows).all() and rows.min()>=0 and (np.diff(rows[...,:3],axis=3)<1.e-12).all();t=np.stack([rows[sel&(y==i)].sum(0) for i in range(25)])
B=np.random.default_rng(42).multinomial(25,[.04]*25,10000)
def ci(x):return [x.mean(),*np.percentile(B@x/25,[2.5,97.5]),int((x>0).sum())]
out={}
for j,name in enumerate(['Qfix','Pfix','FP']):
 data={}
 for k,tag in enumerate(['same','other']):
  a,b,c,e,n=t[:,k,j].T;assert (b>0).all();u=np.stack([c/a,b/a,c/b,e/b,(c-e)/b],1);data[tag]=[ci(v) for v in u.T];print(name,tag,np.round(np.array(data[tag])[:,:3]*100,3).tolist())
 data['source_diff']=ci(t[:,0,j,2]/t[:,0,j,0]-t[:,1,j,2]/t[:,1,j,0]);out[name]=data
x=out['Qfix']['other'];out['pass']=bool(x[0][1]>.5 and x[4][1]>0);out['byclass']=t.tolist();print('pass',out['pass'],out['Qfix']['source_diff']);f=D/'decision.json';b=json.dumps(out,indent=1).encode();assert not f.exists() or f.read_bytes()==b;f.write_bytes(b)
