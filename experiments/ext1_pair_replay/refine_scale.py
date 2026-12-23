"""Label-assisted attribution after encoding. No score matrix retained or used in retrieval."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3)
    ref,c=nt.cached();T,mu=rm.bank(c);rat=(32520/601)**.5
    def features(v,t):
        z=rm.embed(v,t,mu,False)
        total=z.sum(1);h=z/total[:,None];H=h[:,:601].sum(1)
        err=float((total-1/(1+(rat-1)*H)).abs().max())
        assert err<2.e-6
        return h,total,H,err
    Q,aq,hq,eq=features(c['q'].cuda(),T[0])
    G,ag,hg,eg=features(c['g'].cuda(),T[1])
    # Ground truth enters here only, after the last descriptor was built.
    g=torch.from_numpy(ref['g']).long().cuda()
    y=g[torch.from_numpy(ref['s']).long().cuda()]
    loga=ag.double().log()
    M=torch.stack([loga[g==k].mean() for k in range(25)])
    D=loga-M[g]
    factors=torch.stack([torch.ones_like(D),M[g].exp(),D.exp(),loga.exp()])
    den=torch.arange(1,len(g)+1,dtype=torch.double,device='cuda')
    rows=[]
    for l in range(0,len(Q),128):
        sl=slice(l,l+128)
        v=(Q[sl]@G.T).double()
        order=(v[:,None,:]*factors[None]).argsort(-1,descending=True)
        ok=g[order]==y[sl,None,None]
        ap=((ok.cumsum(-1)/den)*ok).sum(-1)/ok.sum(-1)
        rows.append(ap.cpu())
        if l%4096==0:print(l,flush=True)
    x=torch.cat(rows).numpy()
    print('x',x.mean(0),'error',eq,eg,flush=True)
    np.savez_compressed(io.OUT/'refine_scale.npz',x=x,H=hg.cpu().numpy(),Q=hq.cpu().numpy(),
        a=ag.cpu().numpy(),M=M.cpu().numpy(),err=np.array([eq,eg]),
        code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),nt=io.sha(nt.__file__),
        rm=io.sha(rm.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
