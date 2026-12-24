from fetch import *
import numpy as np
r=S/'redraw.py';f=D/'repeat.json';plan=D/'repeated_plan.md';assert sha(plan.read_bytes()).startswith('644ca52c0b78c231ff89');src=r.read_text().split('values=[]')[0]+'''
vals=[]
for c in range(25):
 x=X[Y==c];p=ids[Y==c];allv=[]
 for s in np.unique(p):
  xx=x[p==s];n=len(xx)
  if n<3:continue
  t=xx[:,4];w=xx[:,:2];norm=np.linalg.norm(t,axis=1);assert norm.min()>0
  a=np.einsum('id,jad->ija',t,w)[~np.eye(n,dtype=bool)].reshape(n,n-1,2)
  b=np.stack([a,a/norm[:,None,None]],1);z=b.var(2,ddof=1)
  pairs=np.triu_indices(n-1,1);u=((b[:,:,pairs[0]]-b[:,:,pairs[1]])**2).mean(2)/2
  assert np.max(abs(z-u))<1e-13
  allv.extend(np.stack([b.mean(2),z],axis=1))
 vals.append([len(allv),np.mean(allv,0).tolist()])
print(json.dumps(vals))
'''
k=sha(src.encode());
if not f.exists():
 t=get('exec('+repr(src)+',{})');assert len(t)==25;f.write_text(json.dumps([k,t]))
h,t=rd(f);assert h==k
v=np.asarray([q[1] for q in t]);print('n',sum(q[0] for q in t))
N=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def ci(w):
 u=N@w/25;return [u[0],*np.percentile(u[1:],[2.5,97.5]),int((w>0).sum())]
out={};gate=[]
for j,k in enumerate(['raw','unit']):
 a,b=v[:,0,j],v[:,1,j];d=a/np.sqrt(b)
 for n,x in zip(['A','N','SNR'],[a,b,d]):
  z=out[k+n]=[ci(z) for z in [*x.T,x[:,1]-x[:,0]]];print(k,n,np.round(np.array(z)[:,0:3],7).tolist(),z[-1][-1]);
  if n!='N':gate.append(z[-1][1]>0)
out['pass']=all(gate);print('gate',out['pass']);z=D/'repeat_stats.json';buf=json.dumps(out,indent=1).encode();assert not z.exists() or z.read_bytes()==buf;z.write_bytes(buf)
