"""Measure order-two information and the effect of removing vector norms alone."""
from .radial import io,torch,np,metric
from . import native_ties as nt,refine_measure as rm

def evaluate(Q,G,r):
    g=torch.from_numpy(r['g']).long();s=torch.from_numpy(r['s']).long();y=g[s]
    has=torch.bincount(s,minlength=len(g))>0
    assert torch.bincount(g[has]).eq(100).all()
    gl=g.cuda();rows=[]
    for l in range(0,len(Q),64):
        sl=slice(l,l+64);v=Q[sl]@G.T
        assert v.min()>=0 and v.max()<=1.00001
        u=nt.bounds(v,gl==y[sl,None].cuda())
        w=v.cpu();z=metric.evaluate.batched_metrics(w,y[sl],g,0,100)
        if l%4096==0:
            a=metric.metrics.evaluate_batch(list(zip(w,y[sl],strict=True)),g,0,100)
            torch.testing.assert_close(z,a,atol=1e-6,rtol=0)
            print(l,flush=True)
        w=((w+1)*.5).clamp_max(1.)
        own=w.gather(1,s[sl,None]);mask=has[None,:]&(y[sl,None]==g)
        mask.scatter_(1,s[sl,None],False)
        assert mask.sum(1).eq(99).all()
        win=((own>w)&mask).sum(1);tie=((own==w)&mask).sum(1)
        rows.append(torch.cat([z.double(),u.cpu(),torch.stack([win,tie],1).double()],1))
    return torch.cat(rows).numpy()

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    def one(v,t):
        z=rm.embed(v,t,mu,False)
        norm=torch.linalg.vector_norm(z,dim=1)
        info=norm.square()/mu.min()
        assert info.min()>=.99999
        p=(100*(v[:8]@t.T)+mu.log()).softmax(1)
        torch.testing.assert_close(info[:8],(p.square()/mu).sum(1),atol=.001,rtol=1e-4)
        return z/norm[:,None],info.cpu().numpy()
    Q,q=one(c['q'].cuda(),T[0]);G,g=one(c['g'].cuda(),T[1])
    x=evaluate(Q,G,r)
    print('info',np.median(q),np.median(g),'L2',x.mean(0),flush=True)
    np.savez_compressed(io.OUT/'information_state.npz',q=q,g=g,x=x,code=io.sha(__file__),
        ref=io.sha(io.OUT/'native_support.npz'),nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),
        ev=io.sha(metric.evaluate.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
