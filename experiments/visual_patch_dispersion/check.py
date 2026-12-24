from fetch import *
import numpy as np
r=S.parents[2]/'visual-redraw/experiments/visual_redraw/redraw.py';src=r.read_text().split('values=[]')[0]+'''
F=Path('/kaggle/working/visual127');stat=np.concatenate([np.load(F/str(i)/'obs.npz')['stat'] for i in range(2)])
vals=[]
for c in range(25):
 mat=[]
 for s in np.unique(ids[Y==c]):
  j=ids==s;n=j.sum()
  if n<3:continue
  v=X[j,4];v=v/np.linalg.norm(v,axis=1)[:,None];b=np.einsum('id,jad->ija',v,X[j,:2]);L=np.zeros((n,2));
  for i in range(n):
   u=np.arange(n)!=i;w=b[i,u];L[u]+=((w[:,None]-w[None,:])**2).sum(1)/((n-2)*(n-1))
  np.testing.assert_allclose(L.mean(0),2*np.array([np.delete(b[i],i,axis=0).var(0,ddof=1) for i in range(n)]).mean(0),atol=1e-12)
  A=np.concatenate([stat[j,:,:3],L[:,:,None],H[j,3:5,None]],axis=2);A-=A.mean(axis=0);mat.extend(A)
 M=np.stack(mat);res=[np.corrcoef(m.T).tolist() for m in [M[:,0],M[:,1],M[:,1]-M[:,0]]];vals.append([len(M),res])
print(json.dumps(vals))
''';f=D/'corr.json';k=sha(src.encode())
for i in (0,1):
 m=rd(D/f'done{i}.json');assert m['sha']==sha((D/f'obs{i}.npz').read_bytes()) and m['vec']==rd(D.parent/f'P126/done{i}.json')['vec']
if not f.exists():
 t=get('exec('+repr(src)+',{})');assert len(t)==25;f.write_text(json.dumps([k,t]))
h,t=rd(f);assert h==k and sum(v[0] for v in t)==14164
B=np.random.default_rng(42).multinomial(25,[1/25]*25,10000)
def ci(x):return [x.mean(),*np.percentile(B@x/25,[2.5,97.5]),int((x>0).sum())]
out={}
for i,name in enumerate(['NP','Qfix','delta']):
 z=np.array([v[1][i] for v in t]);a,b,c=z[:,:3,3].T;w=z[:,:3,4];r={n:ci(v) for n,v in zip(('C','P','R','P-C','P-R','APC','APP','APR'),[a,b,c,b-a,b-c,*w.T])};out[name]=r;print(name,[(n,np.round(u[:3],4).tolist()) for n,u in r.items()]);
out['keep']=all(r[v][1]>0 for v in ('P','P-C','P-R')) and r['APP'][2]<0;print(out['keep']);z=D/'decision.json';buf=json.dumps(out,indent=2).encode();assert not z.exists() or z.read_bytes()==buf;z.write_bytes(buf)
