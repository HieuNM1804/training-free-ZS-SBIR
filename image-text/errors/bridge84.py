"""Single synthetic scene per trial; no benchmark or CLIP weights used."""
import numpy as np,json
from pathlib import Path

def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
def heads(q,p,t):
 def prob(a):
  z=np.exp(a-a.max(-1,keepdims=True));return z/z.sum(-1,keepdims=True)
 def linear(a):return (a-a.mean(-1,keepdims=True))/a.shape[-1]
 l=q@t.T*100;r=p@t.T*100
 return np.stack([q@p.T,linear(l)@linear(r).T,prob(l)@linear(r).T,linear(l)@prob(r).T,prob(l)@prob(r).T])

def trial(rng):
 q=unit(rng.normal(size=4));u=rng.normal(size=4);u=unit(u-q*(q@u))
 # Symmetric view displacements, common angle. No hidden independent sketches.
 v=unit(np.stack([q,q+0.6*u,q-0.6*u]));p=unit(rng.normal(size=(2,4)))
 a=unit(rng.normal(size=(8,4)))*.055;t=np.column_stack([a,np.full(8,np.sqrt(1-.055**2))])
 return np.pad(v,((0,0),(0,1))),np.pad(p,((0,0),(0,1))),t

if __name__=='__main__':
 rng=np.random.default_rng(42);found={}
 for i in range(70000):
  v,p,t=trial(rng);s=heads(v,p,t);gap=s[:,:,0]-s[:,:,1]
  # Symmetric linear map cannot flip both unless nonlinear query applies.
  if gap[0].min()<=.005 or gap[:,0].min()<=.003 or gap[4,1:].max()>=-.003:continue
  if gap[3].min()<=.003 or gap[1].min()<=.003:continue
  name='joint' if gap[2].min()>.003 else 'query' if gap[2,1:].max()<-.003 else None
  if name and name not in found:
   found[name]=dict(iteration=i,q=v.tolist(),p=p.tolist(),T=t.tolist(),gap=gap.tolist());print(name,i,gap.round(5))
  if len(found)==2: break
 print('found',list(found));Path(__file__).with_suffix('.json').write_text(json.dumps(found,indent=2))
