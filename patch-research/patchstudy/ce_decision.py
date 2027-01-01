"""Save all rival decisions without passing labels to the inference functions."""
from ce_rivals import *
from ce_sphere import match_norms, mix

def read_deletions(j):
    file=Path(f'ce_retract{j}.npy')
    meta=json.loads(Path(f'ce_retract_{j}.json').read_text())
    with file.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==meta['sha']
    assert meta['rgb']==str(np.load(f'p376_ce{j}.npz')['rgb'])
    return t.from_numpy(np.load(file,mmap_mode='c'))

def derangement():
    gen=np.random.default_rng(42)
    while True:
        a=gen.permutation(49)
        if (a!=np.arange(49)).all():return t.as_tensor(a,device='cuda')

def visual(V,gen):
    p=V[:,1:];f=V[:,0]
    a=(p*f[:,None]).sum(2)
    controls=[]
    for g in gen:
        z=t.randn(len(V),47,47,dtype=t.float64,generator=g,device='cuda')
        _,O=mix(p,a,z)
        r,_,_=match_norms(p,a,O)
        assert (r.norm(dim=2)-p.norm(dim=2)).abs().max()<5e-6
        assert ((r*f[:,None]).sum(2)-a).abs().max()<5e-6
        controls.append(r)
    return p,f,controls

def strongest(z,M,a,b):
    # Only score the two sides of each pair. The deletion leaves the index fixed.
    left=z@M[a].mT
    right=z@M[b].mT
    assert (left>0).all() and (right>0).all()
    logodds=right.log()-left.log()
    return logodds.max(1)

def judge(x,controls,inc,riv,lookup,img,perm):
    p,f,rot=x
    a,b=inc,riv
    v=controls[b]-controls[a]
    gather=t.arange(len(p),device=p.device)[:,None]
    def aligned(r,ix):
        return (r[gather,ix]*v).sum(-1)
    d=img[0][b]-img[0][a]
    return t.stack([aligned(p,lookup),(f[:,None]*v).sum(-1),
                    (img[1][:,None]*d).sum(-1),(p.mean(1)[:,None]*v).sum(-1),
                    aligned(p,perm[lookup]),*[aligned(r,lookup) for r in rot]],-1)

def pairs_at_k(q,M,w,k):
    order,row,left,right=candidates(q,M,w,k)
    tail=t.zeros((len(q),k),device=q.device,dtype=t.long)
    tail[row,left]=right
    a=order[:,:k]
    b=order.gather(1,tail)
    return order,tail,a,b

def setup(j,G,T,Q,m):
    refs={}
    for name,ids,src,k in panels(G,T):
        M,words=panel(G,T,Q,ids,src,k)
        path=f'ce_rivals_local_{name}{j}.npz'
        info=json.loads(Path(f'ce_rivals_{j}.json').read_text())[name]
        assert digest(path)==info['sha']
        ref=np.load(path)
        assert np.array_equal(words.cpu().numpy(),ref['w'])
        rank_path=f'ce_ordered_{name}{j}.npy'
        assert len(ids)<32768
        assert not Path(rank_path).exists()
        ranks=np.lib.format.open_memmap(rank_path,mode='w+',dtype='int16',shape=(len(Q),len(ids)))
        refs[name]=dict(M=M,words=words,ids=ids,k=k,photos=m.G[ids],g=G[ids],
                        path=rank_path,rank=ranks,stages=[],counts=ref['x'][:,5])
        print('panel ready',j,name,flush=True)
    return refs

def finish(j,name,r):
    r['rank'].flush()
    del r['rank']
    tail,val,pk,scores=[t.cat(v).numpy() for v in zip(*r['stages'])]
    assert np.isfinite(scores).all() and np.isfinite(val).all()
    assert np.array_equal((tail>0).sum(1),r['counts'])
    out=f'ce_paired_{name}{j}.npz'
    np.savez(out,tail=tail,log_ratio=val,patch=pk,scores=scores,ids=r['ids'],w=r['words'].cpu().numpy())
    with open(r['path'],'rb') as f:rank_sha=hashlib.file_digest(f,'sha256').hexdigest()
    with open(out,'rb') as f:flag_sha=hashlib.file_digest(f,'sha256').hexdigest()
    print('saved',name,j,rank_sha,flag_sha,flush=True)
    return dict(pairs=int((tail>0).sum()),reversed=int(((tail>0)&(val>0)).sum()),shape=list(scores.shape),
                rank=rank_sha,flags=flag_sha)

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    D=read_deletions(j)
    refs=setup(j,G,T,Q,m)
    perm=derangement()
    gen=[t.Generator(device='cuda').manual_seed(seed) for seed in [42,43,44]]
    for i in range(0,len(Q),128):
        b=slice(i,i+128)
        q=post(Q[b],T)
        pairs={}
        for name,r in refs.items():
            order,tail,a,c=pairs_at_k(q,r['M'],r['words'][b],r['k'])
            assert np.array_equal((tail>0).sum(1).cpu().numpy(),r['counts'][b]),(j,name,i)
            r['rank'][b]=order.cpu().numpy().astype(np.int16)
            pairs[name]=(tail,a,c,[],[])
        # All three panels observe exactly the same sketch and random controls.
        rows=visual(V[b].cuda(),gen)
        for pos in range(0,len(q),12):
            s=slice(pos,pos+12)
            z=post(D[b][s].cuda(),T)
            for name,r in refs.items():
                tail,a,c,odds,look=pairs[name]
                val,pk=strongest(z,r['M'],a[s],c[s])
                odds.append(val);look.append(pk)
            del z
        for name,r in refs.items():
            tail,a,c,odds,look=pairs[name]
            val=t.cat(odds);pk=t.cat(look)
            scores=judge(rows,r['photos'],a,c,pk,(r['g'],A[b]),perm)
            r['stages'].append((tail.cpu().short(),val.cpu(),pk.cpu().byte(),scores.cpu()))
        if i%2048==0:print('all panels',j,i,len(Q),flush=True)
    out={name:finish(j,name,r) for name,r in refs.items()}
    save('ce_decision',j,out)

if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
