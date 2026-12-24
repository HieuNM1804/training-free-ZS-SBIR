from fetch import *
import numpy as np
r=S/'redraw.py';f=D/'redraw.json';k=sha(r.read_bytes())
if not f.exists():
 for i in [0,1]:assert rd(D/f'done{i}.json')['ep']<1e-6
 t=get('exec('+repr(r.read_text())+',{})');assert len(t)==25;f.write_text(json.dumps([k,t]))
h,t=rd(f);assert h==k and sum(q[0] for q in t)==14178
v,p=[np.asarray([q[i] for q in t]) for i in (1,2)]
N=np.vstack([np.ones(25),1-np.eye(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def ci(w):
 u=N@w/N.sum(1);return [u[0],*np.percentile(u[26:],[2.5,97.5]),min(u[1:26]),max(u[1:26]),int((w>0).sum())]
out={};gate=[]
for m,mode in enumerate(['tangent','chord'],2):
 for j,sel in enumerate(['CLIP','NP','Qfix']):
  a,b,c=v[:,:,m,j].T;E=a-b;F=b-c;L=abs(E)-abs(F);w=[ci(z) for z in (E,F,L,a,b,c)];out[mode+'_'+sel]=w
  print(mode,sel,'x1000',np.round(np.array(w)[:3,:3]*1000,4).tolist(),w[0][-1]);
  if j==0:gate.append(w[0][2]<0 and w[2][1]>0)
for i,name in enumerate(['within','between','class']):
 w=p[:,i,:];out[name]=[ci(z) for z in [*w.T,w[:,1]-w[:,0]]];print(name,np.round(np.asarray(out[name])[:,:3],5).tolist())
out['gate']=bool(all(gate));print('gate',out['gate']);z=D/'decision.json';buf=json.dumps(out,indent=1).encode();assert not z.exists() or z.read_bytes()==buf;z.write_bytes(buf)
