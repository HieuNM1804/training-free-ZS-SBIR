"""Test a projection-length artifact and the sign of the cross term. No retrieval changes."""
from .radial import io,torch,np
from . import native_ties as nt,role_crossed as rc,role_peer as rp,refine_measure as rm

def energy(R,U,G):
    R=R/R.norm(dim=(1,2),keepdim=True)
    Q=U[:,0,:,None]
    F=U[:,1,:,None]
    u=Q.mT@G
    t=R@Q
    B=R-t@Q.mT
    C=B-(B@F)@F.mT
    u2=F.mT@G
    L1=G.square().sum(0)-u[:,0].square()
    L2=L1-u2[:,0].square()
    v=B@G
    h=512*v.square().sum(1)
    s=512*t.square().sum(1)*u[:,0].square()
    z=1024*u[:,0]*(v*t).sum(1)
    y=512*(C@G).square().sum(1)
    a=512*(R@G).square().sum(1)
    mx=(a-h-s-z).abs().max()
    assert L2.min()>1.e-10
    return torch.stack([a,h,s,z,h+s,h+z,L1,h/L1,y,L2,y/L2],1),mx

def measure(H,G,g,s,sets):
    y=g[s];a,b,w=sets;V=H['axes'].cuda();R=H['R'][:,0].contiguous().cuda().double()
    out=torch.zeros((25,4,2,11,2),device='cuda',dtype=torch.double)
    cnt=s.bincount()[s]-1
    i,j=(s[:,None]==s[None,:]).nonzero(as_tuple=True)
    keep=i!=j
    i=i[keep];j=j[keep]
    assert len(i)==71704
    # sort by the provider of the energy, group different base queries using it
    sort=j.argsort(stable=True)
    i=i[sort];j=j[sort]
    left=torch.searchsorted(j,torch.arange(len(s)+1,device='cuda')).cpu().tolist()
    err=0.
    for l in range(0,len(s),16):
        stop=min(l+16,len(s))
        h,e=energy(R[l:stop],V[l:stop],G)
        err=max(err,float(e))
        for role in range(2):
            if not role:
                q=torch.arange(l,stop,device='cuda');src=q
            else:
                sl=slice(left[l],left[stop]);q=i[sl];src=j[sl]
            if not len(q):continue
            values=h.transpose(1,2)
            delta=values[(src-l)[:,None],a[:,q]]-values[(src-l)[:,None],b[:,q]]
            weight=w[:,q]/len(a)
            if role:weight=weight/cnt[q][None,:,None,None]
            data=torch.stack([.5+.5*delta.sign(),delta],-1).flatten(3)
            assert data.shape==(*a[:,q].shape,22)
            out[:,:,role].index_add_(0,y[q],(weight@data).sum(0).view(len(q),4,11,2))
        if l%2048==0:print(l,err,flush=True)
    assert err<1.e-8
    return out.cpu().numpy(),err

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3)
    r,c=nt.cached();T,mu=rm.bank(c)
    data=io.OUT/'role_crossed.npz';prior=np.load(data)
    axes=io.OUT/'redraw_contrast.npz';raw=np.load(axes)
    assert prior['code']==io.sha(rc.__file__) and prior['axes']==io.sha(axes)
    meta=np.load(io.OUT/'role_peer.npz');assert meta['code']==io.sha(rp.__file__)
    store=io.META/'role_null_cases.pt'
    g=torch.from_numpy(r['g']).long().cuda();s=torch.from_numpy(r['s']).long().cuda()
    if store.exists():
        assert io.sha(store)=='40fa3e4452bbe7c4422ab1efde46204ef60bb93dbf2f24e00eb1a1547e7fa13c'
        samples=torch.load(store,map_location='cuda',weights_only=True)
    else:
        X=rp.table(c,T,mu,r)
        sets=[rc.cases(X,g,s,int(meta['n']),int(seed)) for seed in meta['seeds']]
        del X
        torch.cuda.empty_cache()
        samples=[torch.stack(v) for v in zip(*sets)]
        del sets
        torch.save([x.cpu() for x in samples],store)
    cnt=torch.zeros((25,4),device='cuda',dtype=torch.double).index_add_(0,g[s],samples[2].mean(0).sum(2))
    np.testing.assert_allclose(cnt.cpu().numpy(),prior['mass'],atol=1e-8,rtol=0)
    path=io.META/'redraw_contrast_q.pt';assert io.sha(path)==raw['features']
    H=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
    x,err=measure(H,c['g'].cuda().double().T.contiguous(),g,s,samples)
    print('weighted wins',x.sum(0)[:,:,:,0]/prior['mass'].sum(0)[:,None,None],flush=True)
    np.savez_compressed(io.OUT/'role_null.npz',x=x,err=err,cache=io.sha(store),
        code=io.sha(__file__),nt=io.sha(nt.__file__),prior=io.sha(data),axes=io.sha(axes),
        ref=io.sha(io.OUT/'native_support.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
