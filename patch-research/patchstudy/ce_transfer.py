"""Label-assisted diagnostic. Never a retrieval rule. See RIVAL_PROTOCOL.md."""
from ce_sphere import mix, match_norms
from ce_rivaleval import checked
from ce_rivals import grade_order
from ce_read import *

def grade_tokens(x,idx,L,y,j):
    # Use 50 rows per sketch, with FP first, normalizing ties by photo order.
    ap=[]
    n=x.size(1)
    for u,v in zip(x.split(16),y.split(16)):
        order=(u.flatten(0,1)@idx.G.T).argsort(dim=1,descending=True,stable=True)
        out=grade_order(order,L,v.repeat_interleave(n),j,100)
        ap.append(out[:,0].view(-1,n))
    return t.cat(ap)

def candidate_set(x):
    # Resolve top 12 ties in favor of smaller index. Rank AP ties by original index.
    a=(x[:,0:1]*x[:,1:]).sum(2)
    near=a.argsort(dim=1,descending=True,stable=True)[:,:12]+1
    keep=t.zeros(x.shape[:2],device=x.device,dtype=t.bool)
    keep[:,0]=True
    keep.scatter_(1,near,True)
    assert (keep.sum(1)==13).all()
    return keep

def transfer(src,dest,keep,sel):
    # Only diagnostic oracle indices use labels. Selection for 'old' never uses AP.
    row=t.arange(len(src),device=src.device)
    winner=src.argmax(1)
    short=src.masked_fill(~keep,-t.inf).argmax(1)
    assert keep[row,sel].all()
    return t.stack([dest[:,0],dest[row,sel],dest[row,short],dest[row,winner],
                    dest.masked_fill(~keep,-t.inf).amax(1),dest.amax(1),
                    (~keep[row,winner]).float()*100],1)

def fixed_misses(j,L,Y):
    meta=json.loads(Path(f'ce_decision_{j}.json').read_text())['full']
    fn=f'ce_paired_full{j}.npz'
    src=f'ce_ordered_full{j}.npy'
    checked(src,meta['rank'])
    checked(fn,meta['flags'])
    order=np.load(src,mmap_mode='r')
    tail=np.load(fn)['tail']
    gl=L.cpu().numpy()
    y=Y.cpu().numpy()[:,None]
    base=gl[order[:,:200]]==y
    other=gl[order[np.arange(len(y))[:,None],tail]]==y
    z=~base.any(1)&~other.any(1)
    prev=json.loads(Path(f'ce_pairauc_{j}.json').read_text())['miss_both']
    assert z.sum()==prev['n']
    return z

def summarize(a,y,h):
    _,group=np.unique(y[h],return_inverse=True)
    # Rows real then three rotations. Directions A -> B and B -> A.
    real=a[h,0]
    mix=a[h,1:,:,:,].mean(1)
    mid=real.mean(1)
    other=mix.mean(1)
    d=mid[:,3]-other[:,3]
    gap=mid[:,3]-mid[:,2]
    def r(x):return np.round(x,5).tolist()
    return dict(n=int(h.sum()),classes=int(group.max()+1),
                real_ab_ba=r(real.mean(0)),mixed_ab_ba=r(mix.mean(0)),
                average=r(mid.mean(0)),vs_mix=r(ci(d,group)),vs_12=r(ci(gap,group)),
                matched_12_vs_mix=r(ci(mid[:,2]-other[:,2],group)),
                oracle_gap=r(ci(mid[:,5]-mid[:,4],group)),
                vs_old=r(ci(mid[:,3]-mid[:,1],group)),
                vs_fp=r(ci(mid[:,3]-mid[:,0],group)))

@t.inference_mode()
def run(j):
    V,m=loadce(j)
    L,Y=target(j)
    a,b=np.array_split(np.random.default_rng(42).permutation(len(L)),2)
    assert np.array_equal(np.sort(np.r_[a,b]),np.arange(len(L)))
    for ids,panel in [(a,'ba'),(b,'ab')]:
        assert np.array_equal(ids,np.load(f'ce_paired_{panel}{j}.npz')['ids'])
    A,B=Index(m.G[a]),Index(m.G[b])
    la,lb=L[a],L[b]
    gen=[t.Generator(device='cuda').manual_seed(seed) for seed in [42,43,44]]
    parts=[]
    for i in range(0,len(V),96):
        x=V[i:i+96].cuda()
        y=Y[i:i+len(x)]
        keep=candidate_set(x)
        p=x[:,1:]
        ang=(x[:,0:1]*p).sum(2)
        batch=[]
        for rep in range(4):
            if rep==0:u=x
            else:
                z=t.randn(len(x),47,47,device='cuda',dtype=t.float64,generator=gen[rep-1])
                _,O=mix(p,ang,z)
                r,_,_=match_norms(p,ang,O)
                assert (r.norm(dim=2)-p.norm(dim=2)).abs().max()<5e-6
                assert ((r*x[:,0:1]).sum(2)-ang).abs().max()<5e-6
                u=t.cat([x[:,0:1],r],1)
            pick_a=A.choose(u,100)[0]
            pick_b=B.choose(u,100)[0]
            # Same eligible 12 indices for rotations even for numerical near ties.
            if rep:
                for idx,pick in [(A,pick_a),(B,pick_b)]:
                    if not keep.gather(1,pick[:,None]).all():
                        _,query=idx.choose(x,100)
                        refs=idx.X[(query@idx.H.T).topk(200,1).indices].mean(1)
                        scale=((r@idx.cov)*r).sum(2).clamp_min(1e-12).sqrt()
                        z=((r*refs[:,None]).sum(2)/scale).masked_fill(~keep[:,1:],-t.inf)
                        pick.copy_(z.argmax(1)+1)
            sa=grade_tokens(u,A,la,y,j)
            sb=grade_tokens(u,B,lb,y,j)
            ab=transfer(sa,sb,keep,pick_a)
            ba=transfer(sb,sa,keep,pick_b)
            batch.append(t.stack([ab,ba],1))
        parts.append(t.stack(batch,1).cpu())
        if i%1536==0:print('scored',j,i,len(V),flush=True)
    arr=t.cat(parts).numpy().astype(float)
    assert arr.shape==(len(Y),4,2,7) and np.isfinite(arr).all()
    assert np.all(arr[:,:,:,5]>=arr[:,:,:,4])
    assert np.all(arr[:,:,:,5]>=arr[:,:,:,3])
    assert np.all(arr[:,:,:,4]>=arr[:,:,:,2])
    assert np.allclose(arr[:,:,:,0],arr[:,:1,:,0])
    z=fixed_misses(j,L,Y)
    y=Y.cpu().numpy()
    path=f'ce_transfer_local{j}.npz'
    np.savez_compressed(path,x=arr,y=y,absent=z)
    save('ce_transfer',j,dict(columns=['fp','old','source12','source49','dest12','dest49','source_won_outside12_pct'],
                all=summarize(arr,y,np.ones(len(y),dtype=bool)),miss_both=summarize(arr,y,z),sha=digest(path)))

if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
