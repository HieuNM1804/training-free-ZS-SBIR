"""Post-extraction decomposition only. No modified retrieval model."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm,role_secant as se,role_link as link

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    q,g=c['q'].cuda(),c['g'].cuda();Q=rm.embed(q,T[0],mu,False)
    G=rm.embed(g,T[1],mu,False);L=torch.cat([link.linear(u,T[1],mu) for u in g.split(128)])
    def multiply(v):return torch.cat([(u@v.T).cpu() for u in Q.split(64)])
    K=multiply(G);M0=multiply(L);del G,L
    assert K.min()>0
    a=100*(g@T[1].T);a-=(a@mu)[:,None];C=(a+mu.log()).logsumexp(1).cpu()
    p=100*(q@T[0].T);p=(p+mu.log()).softmax(1)
    M=torch.cat([(u@a.T).cpu() for u in p.split(64)])
    logK=(K/mu.min().item()).log();J=logK-M+C
    err=(M0/mu.min().item()-1-M).abs().max().item()
    print('range',float(J.min()),float(C.min()),'err',err,flush=True)
    assert err<.001 and C.min()>0 and J.min()>-.001
    out=[];ranges=[]
    for i,x in enumerate([M,M+J,M-C,logK,M0,K]):
        ranges.append([x.min().item(),x.max().item()]);assert x.isfinite().all() and x.abs().max()<64
        out.append(se.assess(x/64 if i<4 else x,str(i)))
    np.savez_compressed(io.OUT/'role_jensen.npz',a=np.stack(out),err=err,ranges=ranges,low=[J.min().item(),C.min().item()],code=io.sha(__file__),link=io.sha(link.__file__),rm=io.sha(rm.__file__),sec=io.sha(se.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
