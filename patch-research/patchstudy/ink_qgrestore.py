"""Recreate only the Ext-2 QG strata used by the missing conditional tables."""
import os,hashlib
import torch as t
import numpy as np
from pathlib import Path
from ink_restore import archived
from allpatch import AllPatches,load,paths,query_stream,data,Images
from ce_readouts import encode
from ce_bank import banks
from ce_rivals import dominant
from ce_eval import post
from ce_matched import index
from cr_ballot import panels,file_hash,memfile
from selcore import save,init

class Query(AllPatches):
    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError("one sketch")
        fp,q,_,_=encode(self.v,(rgb[None].permute(0,3,1,2).contiguous().float()/255-self.mu)/self.sd)
        return q[0],fp[0]

@t.inference_mode()
def run(j):
    src=archived("cr_qgrank",j)
    _,g,gl,files,y=paths("sketchy_"+j)
    m=Query(load())
    T,_=banks(t.jit.load(os.environ["FP_CLIP"],map_location="cpu").state_dict())
    np.save("t_ce.npy",T.cpu().numpy())
    assert file_hash("t_ce.npy")==src["text"]
    print("text match",flush=True)
    photos=[]
    for raw in data.threaded_batches(Images(g),96,6,True):
        photos.append(m.photos(raw.cuda(non_blocking=True)).cpu())
    both=t.cat(photos).permute(1,2,0).contiguous()
    assert t.equal(both[1],t.from_numpy(np.load(f"photo{j}.npy")))
    # Same layout as the saved [photo, channel] native array.
    G=both[0].T.contiguous().cuda()
    h=hashlib.sha256()
    qs=[]
    for q,_ in query_stream(m,files,h):
        qs.append(q.cpu())
        if len(qs)%96==0:print("queries",len(qs)*32,flush=True)
    assert h.hexdigest()==archived("ink_paths",j)["rgb"]
    Q=t.cat(qs).cuda()
    stats={}
    masks={}
    for name,(ids,k) in panels(len(G)).items():
        M=index(G[ids],T,k)
        path=f"ip_qg_{name}{j}.npy"
        ranks=memfile(path,(len(Q),2,len(ids)))
        for i in range(0,len(Q),128):
            sl=slice(i,i+128)
            q=post(Q[sl],T)
            w=dominant(q,M,k)
            s=q@M.T
            alt=q.scatter(1,w[:,None],0.)@M.T
            order=t.stack([s,alt],1).argsort(dim=2,descending=True,stable=True)
            ranks[sl]=order.short().cpu().numpy()
        ranks.flush()
        del M
        sha=file_hash(path)
        print("order",name,sha,sha==src[name],flush=True)
        assert sha==src[name]
        labels=gl.numpy()[ids]
        counts=(labels[ranks[:,:,:k]]==y.numpy()[:,None,None]).sum(2)
        # Only the two nonempty/empty indicators are consumed by ink_effect and ink_regret.
        masks[name]=np.stack((np.zeros_like(counts),np.zeros_like(counts),counts),2)
        n=int((counts==0).all(1).sum())
        key={"full":"full","a":"ab","b":"ba"}[name]
        assert n==archived("cr_grade",j)[key]["miss"]["n"]
        stats[name]=dict(n=n,sha=sha)
    out=Path(f"ip_groups{j}.npz")
    assert not out.exists()
    np.savez_compressed(out,**masks,y=y.numpy())
    save("ink_qgrestore",j,dict(sha=file_hash(out),groups=stats,text=src["text"]))

if __name__=="__main__":
    init()
    run("2")
    print("DONE")
