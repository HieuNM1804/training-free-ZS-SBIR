"""Freeze patch lists without accessing QG, photo labels or query labels."""
from ce_sphere import mix, match_norms
from ce_diag import loadce
from selcore import *

SEEDS = (42, 43, 44)

def panels(n):
    perm = np.random.default_rng(42).permutation(n)
    a,b = np.array_split(perm,2)
    return {"full":(np.arange(n),200),"a":(a,100),"b":(b,100)}

def tie_order(n):
    return np.random.default_rng(42).permutation(n)

def file_hash(fname):
    with open(fname,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def lists(photos, tokens, k, perm):
    # Top-k with a deterministic rule for both a tie at k and internal ties.
    flat=tokens.flatten(0,1)
    scores=flat@photos.T
    v,i=scores.topk(k+1,dim=1,sorted=True)
    tied=(v[:,:k]==v[:,1:]).any(1)
    ix=tied.nonzero(as_tuple=True)[0]
    if len(ix):
        i[ix]=scores[ix].argsort(dim=1,descending=True,stable=True)[:,:k+1]
    return perm[i[:,:k]].reshape(len(tokens),tokens.size(1),k),len(ix)

def moments(x,gen):
    p=x[:,1:]
    f=x[:,0]
    a=(p*f[:,None]).sum(2)
    assert a.std(1).min()>1e-6
    reps=[p]
    errors=[]
    for g in gen:
        z=t.randn(len(p),47,47,dtype=t.float64,device=x.device,generator=g)
        _,O=mix(p,a,z)
        r,R,it=match_norms(p,a,O)
        err=t.stack([(r.norm(dim=2)-p.norm(dim=2)).abs().amax(),
                     ((r*f[:,None]).sum(2)-a).abs().amax(),
                     (r.mean(1)-p.mean(1)).abs().amax(),
                     (R.mT@R-t.eye(49,device=x.device)).abs().amax().float(),
                     (R.sum(1)-1).abs().amax().float()])
        assert err.max()<5e-6
        reps.append(r)
        errors.append(err)
    return reps,t.stack(errors).amax(0)

@t.inference_mode()
def run(j):
    V,m=loadce(j)
    shape=(len(V),len(m.G))
    assert shape=={'1':(14179,17100),'2':(12694,12552)}[j]
    gens=[t.Generator(device='cuda').manual_seed(i) for i in SEEDS]
    banks={}
    for key,(ids,k) in panels(shape[1]).items():
        perm=t.as_tensor(tie_order(len(ids)),device='cuda')
        fname=Path(f'cr_indices_{key}{j}.npy')
        assert not fname.exists() and len(ids)<32768
        disk=np.lib.format.open_memmap(fname,mode='w+',shape=(len(V),4,49,k),dtype='int16')
        banks[key]=dict(p=m.G[ids][perm],perm=perm,k=k,disk=disk,path=fname,
                        ties=0,ids=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest())
    err=t.zeros(5,device='cuda')
    for i in range(0,len(V),96):
        sl=slice(i,i+96)
        x=V[sl].cuda()
        reps,e=moments(x,gens)
        err=t.maximum(err,e)
        for key,v in banks.items():
            rows=[]
            for rep in reps:
                top,ntie=lists(v['p'],rep,v['k'],v['perm'])
                v['ties']+=ntie
                rows.append(top.short())
            ranks=t.stack(rows,1)
            assert (ranks.sort(dim=-1).values.diff(dim=-1)>0).all()
            v['disk'][sl]=ranks.cpu().numpy()
        if i%1536==0:print('proposals',j,i,len(V),flush=True)
    out=dict(n=len(V),g=shape[1],seeds=SEEDS,geometry_max=err.tolist(),
             tokens=file_hash(f'ce_tokens{j}.npy'),photos=file_hash(f'photo{j}.npy'))
    for name,v in banks.items():
        v['disk'].flush()
        out[name]=dict(sha=file_hash(v['path']),ties=v['ties'],ids=v['ids'],k=v['k'])
    save('cr_propose',j,out)

if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
