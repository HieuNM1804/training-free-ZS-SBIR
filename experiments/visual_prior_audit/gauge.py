"""An exact value-bias reparameterization. Random algebra, no images or training."""
from pathlib import Path
import json,numpy as np
rng=np.random.default_rng(42)
x=rng.normal(size=(128,12,50));p=np.exp(x-x.max(-1,keepdims=True));p/=p.sum(-1,keepdims=True)
a=p[:,:,:1];V=rng.normal(size=(*p.shape,8));c=rng.normal(size=(12,8));W=rng.normal(size=(96,32));b=rng.normal(size=32)
def project(v):return v.reshape(-1,96)@W
def read(v,b):
 S=v[:,:,0];M=(v[:,:,1:]*p[:,:,1:,None]).sum(2)/(1-a)
 return {k:project(y)+b for k,y in dict(native=(1-a)*M+a*S,AR=M,Drop=(1-a)*M,Boost=M+a*S,uniform=v.mean(2)).items()}
z=read(V,b);zz=read(V+c[:,None,:],b-project(c));err={}
for k,y in z.items():
 h=zz[k]-y;pred=project(a*c)*{'Drop':-1,'Boost':1}.get(k,0)
 err[k]=dict(max_drift=abs(h).max(),residual=abs(h-pred).max());assert err[k]['residual']<1.e-11
assert min(err[k]['max_drift'] for k in ['Boost','Drop'])>0.1
rec=dict(seed=42,synthetic=True,rows=128,heads=12,result=err)
print(rec);Path('ket-qua/anh-anh/P148/gauge.json').write_bytes(json.dumps(rec,indent=2).encode())
