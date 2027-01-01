"""Rebuild lost receiver files in a fresh session and require byte equality with the first run."""
import json
from pathlib import Path
import torch as t
import hashlib
import numpy as np
from torch.nn import functional as F
from ink_paths import Paths,load,paths,query_stream
from cr_ballot import file_hash
from selcore import save,init

def archived(tag,j):
    return json.loads((Path('archive')/(tag+'_'+j+'.json')).read_text())

class Replay(Paths):
    def project(self,z):
        if z.ndim==3:
            return super().project(z)
        # Same last attention projection as AllPatches.one on the clean stream.
        z=self.L[11].ln_1(z)
        v=F.linear(z,self.wv)
        w=(self.bank@z.T).softmax(-1)[None]
        return t.cat([self.message(self.pool(w,v[None])),self.message(v)])

    def one(self,rgb):
        all_,ref=super().one(rgb)
        x=rgb.reshape(7,32,7,32,3).permute(0,2,1,3,4).reshape(49,1024,3)
        mass=(255-x).sum((1,2))
        return t.cat((all_.flatten(0,1),ref)),mass

def restore(m,j):
    ref=archived("ink_paths",j)
    _,_,_,files,_=paths("sketchy_"+j)
    n=ref["n"]
    assert len(files)==n
    p=Path(f"ip_vectors{j}.npy")
    dest=Path(f"ce_tokens{j}.npy")
    mass=Path(f"ink_mass{j}.npy")
    assert not any(a.exists() for a in (p,dest,mass))
    z=np.lib.format.open_memmap(p,mode="w+",dtype="float32",shape=(n,3,49,512))
    v=np.lib.format.open_memmap(dest,mode="w+",dtype="float32",shape=(n,50,512))
    h=hashlib.sha256()
    offset=0
    counter=[]
    err=t.zeros((),device="cuda")
    for packed,s in query_stream(m,files,h):
        sl=slice(offset,offset+len(s))
        p4=packed[:,:196].reshape(len(s),4,49,512)
        original=packed[:,196:]
        err=t.maximum(err,(p4[:,3]-original[:,1:]).abs().max())
        z[sl]=p4[:,:3].cpu().numpy()
        v[sl]=original.cpu().numpy()
        counter.append(s.cpu())
        offset+=len(s)
        if offset%1536==0:print("restored",j,offset,n,flush=True)
    assert offset==n and h.hexdigest()==ref["rgb"]
    v.flush()
    z.flush()
    amounts=t.cat(counter).numpy()
    np.save(mass,amounts)
    info=dict(n=n,rgb=h.hexdigest(),mass=file_hash(mass),tokens=file_hash(dest),sha=file_hash(p))
    for k in info:
        print("matches",j,k,info[k]==ref[k],flush=True)
    assert all(ref[k]==val for k,val in info.items())
    assert float(err)<1e-4 and int((amounts==0).sum())==ref["white"]
    info["max_error"]=float(err)
    with Path("ce_cache.log").open("a") as log:
        print("restored",j,info["tokens"],info["rgb"],file=log)
    save("ink_restore",j,info)

if __name__=="__main__":
    init()
    with t.inference_mode():
        model=Replay(load())
        for j in "21":restore(model,j)
    print("DONE")
