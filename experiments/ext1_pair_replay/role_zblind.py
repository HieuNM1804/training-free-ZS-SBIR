"""Independent class directions after scoring. Never used to produce retrieval results."""
from .role_ztrace import t,io,nt,np,wb,rm,states
from . import role_ztrace as tr

@t.inference_mode()
def run():
    reader=wb.setup();r,c=nt.cached()
    T,mu=rm.bank(c)
    X,hq=states(reader.visual,c,0)
    Y,hg=states(reader.visual,c,1)
    P=rm.embed(c['g'].cuda(),T[1],mu,True)
    f=np.load(io.OUT/'role_ztrace.npz')
    assert f['sk']==hq and f['ph']==hg
    lab,src=r['g'],r['s']
    ids=np.unique(src);rng=np.random.default_rng(42)
    folds=np.stack([rng.permutation(ids[lab[ids]==k]) for k in range(25)]).reshape(25,2,50)
    assert len(np.unique(folds))==2500
    out=t.zeros(2,25,2,25,7,dtype=t.double,device='cuda')
    src=t.from_numpy(src).cuda().long()
    for j in [0,1]:
        ix=t.from_numpy(folds[:,1-j]).cuda().long()
        A=P[ix].double().mean(1)
        basis=A@T.double()
        for k in range(25):
            u=t.from_numpy(folds[k,j]).cuda().long()
            gi,qi=t.where(u[:,None]==src[None,:])
            n=gi.bincount().double()[:,None,None,None]
            assert len(n)==50 and n.min()>0
            B=basis[:,[k]]-basis[:,t.arange(25)!=k]
            x=100*t.einsum('ntd,rjd->nrtj',X[qi].double(),B)
            y=100*t.einsum('ntd,rjd->nrtj',Y[u].double(),B)
            def pool(v):return t.zeros_like(y).index_add_(0,gi,v)/n
            a=pool(x)
            v=pool((x-a[gi]).square())*n/(n-1).clamp_min(1)
            good=n[:,0,0,0]>1
            values=[a,pool((x>0).double()),y,(y>0).double(),v,a.square(),y.square()]
            m=t.stack([h.mean(-1).sum(0) for h in values],-1)
            out[j,k]=m
        print(j,out[j].sum(0)[:,22:,:5]/1250,flush=True)
    np.savez_compressed(io.OUT/'role_zblind.npz',sums=out.cpu().numpy(),ids=folds,src=r['s'],g=lab,sk=hq,ph=hg,
      code=io.sha(__file__),trace=io.sha(tr.__file__),cache=r['cache'],rm=io.sha(rm.__file__),ref=io.sha(io.OUT/'role_ztrace.npz'),
      seed=42,ck=io.visual.CHECKPOINT_SHA,gpu=t.cuda.get_device_name())

if __name__=='__main__':run()
