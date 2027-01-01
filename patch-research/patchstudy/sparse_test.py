"""Study which side needs a long vocabulary and whether ties explain apparent gains."""
from cond_grade import measure,interval
from word_geometry import load_words
from gallery import paths
from selcore import init,save
import torch as t
import numpy as np


def sparse_ids(x):
    return x.topk(256,1)


def by_index(dense,idx,weight):
    # Chunking keeps the support temporary bounded even for 256 coefficients.
    out=[]
    for ids,w in zip(idx.split(512),weight.split(512)):
        out.append((dense[:,ids]*w[None]).sum(-1))
    return t.cat(out,1)


@t.inference_mode()
def run(j):
    V,m,_,_,Q,B,T=load_words(j)
    _,_,L,_,Y=paths('sketchy_'+j)
    gl=L.cuda()
    tq=T.double().T
    p=((B.double()*90)@tq).softmax(1)
    pv,pi=sparse_ids(p)
    perm=t.tensor(np.random.default_rng(42).permutation(len(B)),device=B.device)
    rows={}
    zeros={}
    mass={}
    def record(name,s,y,shuffle=True):
        if shuffle:s=s[:,perm]
        rows.setdefault(name,[]).append(measure(s,gl[perm] if shuffle else gl,y,j).cpu())
    # Dense zero-filled controls give exact arithmetic at the cost of additional GEMMs.
    # The speed of this diagnostic is not the latency of a sparse index.
    for i in range(0,len(Y),512):
        sl=slice(i,i+512)
        q=((Q[sl].double()*90)@tq).softmax(1)
        y=Y[sl].cuda()
        qv,qi=sparse_ids(q)
        record('fp',V[sl,0].cuda()@m.G.T,y)
        record('full',q@p.T,y)
        for k in (1,4,16,64,256):
            tag=str(k)
            ix,weight=pi[:,:k],pv[:,:k]
            # Sparse query and sparse gallery multiply share a single matmul.
            qs=t.zeros_like(q).scatter_(1,qi[:,:k],qv[:,:k])
            photons=t.zeros_like(p).scatter_(1,ix,weight)
            raw,both=(t.cat([q,qs])@photons.T).chunk(2)
            inv=t.arange(1,k+1,dtype=p.dtype,device=p.device).reciprocal()
            photons.zero_().scatter_(1,ix,inv[None].expand(len(B),k))
            record('r'+tag,q@photons.T,y)
            del photons
            record('p'+tag,raw,y)
            record('unit'+tag,raw/weight.sum(1),y)
            record('q'+tag,qs@p.T,y)
            record('both'+tag,both,y)
            record('ordered'+tag,both,y,False)
            zeros.setdefault(tag,[]).append((both==0).float().mean(1).cpu())
            mass.setdefault(tag,[]).append(qv[:,:k].sum(1).cpu())
    a={k:t.cat(x).double().numpy() for k,x in rows.items()}
    assert abs(a['full'][:,0].mean()-[76.4423,75.3222][int(j)-1])<.01
    out=dict(device=t.cuda.get_device_name(),n=len(Y),peak=t.cuda.max_memory_allocated(),
        metrics={k:u.mean(0).tolist() for k,u in a.items()},
        vs_full={k:interval(u[:,0]-a['full'][:,0],Y.numpy()) for k,u in a.items() if k!='full'},
        zero_pct={k:float(100*t.cat(v).mean()) for k,v in zeros.items()},
        retained={k:[float(t.cat(v).mean()),float(pv[:,:int(k)].sum(1).mean())] for k,v in mass.items()})
    print(j,{k:round(s[0],3) for k,s in out['metrics'].items()})
    save('sparse_test',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
