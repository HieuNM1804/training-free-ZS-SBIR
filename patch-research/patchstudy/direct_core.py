"""Independent features only. No gallery state is computed by this loader."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
import hashlib
import numpy as np
import torch as t
from gallery import paths
from selcore import init, save
from cond_grade import interval


def verified(pair):
    f,log=pair
    with open(f,'rb') as h:digest=hashlib.file_digest(h,'sha256').hexdigest()
    assert digest in Path(log+'.log').read_text(),f
    return digest


def features(j):
    files=[('ce_tokens'+j+'.npy','ce_tokens'),('photo'+j+'.npy','gallery_fp'),
           ('p376_ce'+j+'.npz','ce_language'),('t_ce.npy','ce_language')]
    with ThreadPoolExecutor(max_workers=len(files)) as pool:
        hashes=list(pool.map(verified,files))
    z=np.load(files[2][0])
    assert str(z['rgb']) in Path('ce_tokens.log').read_text()
    V=t.from_numpy(np.load(files[0][0],mmap_mode='c'))
    F=V[:,0].contiguous().cuda()
    H=t.from_numpy(np.load(files[1][0]).T.copy()).cuda()
    Q,B,T=[t.tensor(a,device=F.device) for a in (z['q'],z['g'],np.load(files[3][0]))]
    assert Q.shape==F.shape and B.shape==H.shape and T.shape==(32875,512)
    assert all(float((x.norm(dim=1)-1).abs().max())<1e-4 for x in [Q,B,F,H,T])
    return F,H,Q,B,T,V,dict(zip([f for f,_ in files],hashes))


def post(x,T):
    return ((90*x)@T.T).softmax(1)


def evaluate(scores,L,Y,j):
    idx=scores.argsort(dim=1,descending=True,stable=True)
    labels=L[idx]
    hit=(labels==Y[:,None]).float()
    first=(hit.argmax(1)+1).float()
    cut=len(L) if j=='1' else 200
    p=100 if j=='1' else 200
    c=hit[:,:cut].cumsum(1)
    ap=(hit[:,:cut]*c/t.arange(1,cut+1,device=L.device)).sum(1)*100/c[:,-1].clamp_min(1)
    at200=c[:,199]
    z=labels[:,:200].sort(1).values
    classes=1+(z[:,1:]!=z[:,:-1]).sum(1)
    return t.stack([ap,c[:,p-1]*(100/p),100*(at200==0),first,at200,classes],1)


def labels(j,seed=42):
    names,_,gl,_,Y=paths('sketchy_'+j)
    pi=t.tensor(np.random.default_rng(seed).permutation(len(gl)),device='cuda')
    return names,gl.cuda()[pi],Y.cuda(),pi


def summarize(arr,y,ref,idx=(0,2,4)):
    out=dict(metrics={},vs={})
    for k,v in arr.items():
        out['metrics'][k]=v.mean(0).tolist()+[float(np.median(v[:,3]))]
        if k!=ref:
            out['vs'][k]=[interval(v[:,i]-arr[ref][:,i],y) for i in idx]
    return out


def independent(fn,x,y):
    # Embedding-level checks include both altered batches and exact duplicates.
    a=t.arange(0,len(x),max(1,len(x)//20),device=x.device)[:16]
    b=t.arange(1,len(y),max(1,len(y)//20),device=x.device)[:16]
    single=t.stack([fn(x[u][None],y[v][None]).flatten()[0] for u,v in zip(a,b)])
    baseline=fn(x[a],y[b])
    c=fn(t.cat([x[a].flip(0),x[a[:4]]]),t.cat([y[b].flip(0),y[b],y[:3]]))
    errors=t.stack([(single-baseline.diag()).abs().max(),
              (c[:16,:16].flip([0,1])-baseline).abs().max(),
              (c[16:,16:32]-baseline[:4]).abs().max()])
    return dict(max_abs=errors.tolist(),max_relative=float(((single-baseline.diag()).abs()/single.abs().clamp_min(1e-15)).max()))
