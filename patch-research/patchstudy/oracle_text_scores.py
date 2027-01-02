"""All 49 FP sketch patches through the original P376 dictionary. Diagnostic only.

Run gallery_fp.py, ce_tokens.py, ce_language.py, then this file and oracle_text_report.py
in one output directory. Set FP_ROOT, FP_CLIP and include ab_src and patchstudy in PYTHONPATH.
No photo sets are used for inference. Labels enter only the ranking audit.
"""
from pathlib import Path
import time,json,hashlib
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import numpy as np
import torch as t
from gallery import paths
from selcore import init,save

# Match the earlier gallery split, including grouping original RGB duplicates.
def digest(path):
    with Image.open(path) as im:
        x=np.asarray(im.convert('RGB'))
        return hashlib.sha256(str(x.shape).encode()+x.tobytes()).digest()


def partition(files,gl,pi):
    rng=np.random.default_rng(42)
    groups={}
    with ThreadPoolExecutor(max_workers=10) as pool:
        for i,h in zip(pi,pool.map(digest,[files[i] for i in pi])):
            groups.setdefault(h,[]).append(i)
    count=np.zeros((2,int(gl.max())+1),dtype=int)
    fold={}
    values=list(groups.values())
    for ix in rng.permutation(len(values)):
        ids=values[ix]
        c=int(gl[ids[0]])
        f=int(count[0,c]>count[1,c]) if count[0,c]!=count[1,c] else int(rng.integers(2))
        for k in ids:
            fold[k]=f
            count[f,int(gl[k])]+=1
    assert len(fold)==len(pi) and count.min()>0
    p=[np.array([i for i in pi if fold[i]==f],dtype='<i8') for f in (0,1)]
    assert not set(p[0]).intersection(p[1])
    return p,dict(n_all=len(pi),pixel_groups=len(groups),sizes=[len(z) for z in p],
        min_class=count.min(1).tolist(),fold_sha=[hashlib.sha256(z.tobytes()).hexdigest() for z in p])


def checksum(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def load_inputs(j):
    prev=json.loads(Path(__file__).with_name('patch_onset_'+j+'.json').read_text())
    files=['ce_tokens'+j+'.npy','photo'+j+'.npy','p376_ce'+j+'.npz','t_ce.npy']
    with ThreadPoolExecutor(max_workers=4) as pool:
        sha=dict(zip(files,pool.map(checksum,files)))
    for f in files:
        assert sha[f]==prev['inputs'][f],(f,sha[f])
    names,g,gl,qs,y=paths('sketchy_'+j)
    z=np.load(files[2])
    assert str(z['rgb'])==prev['check']['rgb']
    x=t.tensor(np.load(files[0]),device='cuda')
    h=t.tensor(np.load(files[1]).T.copy(),device='cuda')
    q,b,T=[t.tensor(a,device='cuda') for a in (z['q'],z['g'],np.load(files[3]))]
    assert T.shape==(32875,512) and x.shape==(len(qs),50,512) and len(h)==len(g)
    pi=np.random.default_rng(42).permutation(len(gl))
    return x,h,q,b,T.double(),pi,g,gl.numpy(),y.numpy(),sha,prev


def post(x,T):
    return ((90*x.double())@T.T).softmax(-1)


def scores(x,q,h,p,T):
    # Column 0 is FP, 1..49 are patches, 50 is the P376 sketch descriptor.
    z=t.cat([x,q[:,None]],1).flatten(0,1)
    prob=post(z,T)
    visual=z@h.T
    words=prob@p.T
    top=prob.argmax(1)
    single=p.T.index_select(0,top)
    return (visual,words,single),top.view(len(x),51)


def measure(j,s,L,Y):
    # Stable order, gallery already permuted once with seed 42.
    order=s.argsort(dim=1,descending=True,stable=True)
    hit=L[order]==Y[:,None]
    c=hit.cumsum(1,dtype=t.int32)
    n=len(L) if j=='1' else 200
    k=100 if j=='1' else 200
    r=t.arange(1,n+1,device=s.device,dtype=t.double)
    ap=(hit[:,:n]*c[:,:n]/r).sum(1)/c[:,n-1].clamp_min(1)
    first=(c==0).sum(1)+1
    row=t.stack([100*ap,c[:,k-1].double()*(100/k),100*(c[:,199]==0),first,c[:,199]],1)
    return row,order


def run(j):
    start=time.monotonic()
    x,h,q,b,T,pi,files,gl,y,sha,prev=load_inputs(j)
    halves,info=partition(files,gl,pi)
    assert info==prev['partition']
    n=len(x)
    print(j,'inputs verified',n,len(h),info['sizes'],flush=True)
    order=[t.tensor(ix,device=x.device) for ix in [pi,*halves]]
    lab=[t.tensor(gl,device=x.device)[ix] for ix in order]
    Y=t.tensor(y,device=x.device)
    p=post(b,T)
    parts=[]
    top_ids=[]
    for i in range(0,n,64):
        sl=slice(i,i+64)
        tables,top=scores(x[sl],q[sl],h,p,T)
        top_ids.append(top)
        tags=Y[sl].repeat_interleave(51)
        rows=[]
        for s in tables:
            shape=(len(top),51,5)
            rows.append(t.stack([measure(j,s.index_select(1,ix),l,tags)[0].view(shape)
                                 for ix,l in zip(order,lab)],1))
        parts.append(t.stack(rows,2))
        del s,tables,rows
        if i%2048==0 or i+64>=n:
            t.cuda.synchronize()
            print(j,min(i+64,n),round(time.monotonic()-start,2),'sec',round(t.cuda.max_memory_allocated()/1e9,2),'GB',flush=True)
    a=t.cat(parts).cpu().numpy()
    assert a.shape==(n,3,3,51,5) and np.isfinite(a).all()
    nearest=(x[:,1:]*x[:,:1]).sum(2).argmax(1)+1
    path=Path('oracle_text_rows_'+j+'.npz')
    assert not path.exists()
    np.savez(path,stats=a,top=t.cat(top_ids).cpu().numpy(),nearest=nearest.cpu().numpy(),y=y,A=halves[0],B=halves[1])
    full=a[:,0]
    r=np.arange(n)
    iv=full[:,0,1:50,0].argmax(1)+1
    it=full[:,1,1:50,0].argmax(1)+1
    vals=[full[:,0,0,0],full[:,1,50,0],full[r,0,iv,0],full[r,1,iv,0],full[r,1,it,0]]
    print(j,'FP P376 best_visual via_text best_text',np.mean(vals,1),flush=True)
    assert abs(vals[0].mean()-prev['metrics']['fp'][0])<.001
    assert abs(vals[1].mean()-prev['metrics']['p376'][0])<.001
    assert abs(vals[2].mean()-[83.160275,85.971714][int(j)-1])<.03
    save('oracle_text_scores',j,dict(inputs=sha,cache=checksum(path),partition=info,
          device=t.cuda.get_device_name(),torch=str(t.__version__),seed=42,workers=10,
          batch=64,seconds=time.monotonic()-start,peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    with t.inference_mode():
        for j in '12':run(j)
    print('DONE',flush=True)
