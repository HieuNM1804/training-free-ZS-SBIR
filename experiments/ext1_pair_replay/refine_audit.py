"""After-the-fact falsification controls and source diagnostics on Ext-1."""
from .radial import io,torch,np,metric
from . import native_ties as nt,refine_measure as rm

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    table={};perm=torch.from_numpy(np.random.default_rng(42).permutation(len(mu))).cuda()
    g=torch.from_numpy(r['g']).long();s=torch.from_numpy(r['s']).long();y=g[s]
    has=torch.bincount(s,minlength=len(g))>0
    assert torch.bincount(g[has]).eq(100).all()
    for k in ('root','random','candidate','W'):
        def embed(v,t):
            if k=='root':
                z=rm.embed(v,t,mu,False);a=z/z.sum(1,keepdim=True)
                torch.testing.assert_close(a[:2],(100*(v[:2]@t.T)+.5*mu.log()).softmax(1),atol=2.e-5,rtol=2.e-4)
                return a
            if k=='random':return rm.embed(v,t,mu[perm],False)
            if k=='candidate':return rm.embed(v,t,mu,False)
            return (100*(v@t[:601].T)).softmax(1)
        Q=embed(c['q'].cuda(),T[0]);G=embed(c['g'].cuda(),T[1])
        table[k+'qt']=Q.argmax(1).cpu().numpy()
        table[k+'gt']=G.argmax(1).cpu().numpy()
        rows=[]
        for l in range(0,len(Q),64):
            sl=slice(l,l+64);v=Q[sl]@G.T
            u=nt.bounds(v,g.cuda()==y[sl,None].cuda())
            w=v.cpu()
            z=metric.evaluate.batched_metrics(w,y[sl],g,0,100)
            if l%4096==0:
                a=metric.metrics.evaluate_batch(list(zip(w,y[sl],strict=True)),g,0,100)
                torch.testing.assert_close(z,a,atol=1e-6,rtol=0)
            w=(w+1)*.5
            own=w.gather(1,s[sl,None]);mask=has[None,:]&(y[sl,None]==g)
            mask.scatter_(1,s[sl,None],False)
            assert mask.sum(1).eq(99).all()
            win=((own>w)&mask).sum(1);tie=((own==w)&mask).sum(1)
            rows.append(torch.cat([z.double(),u.cpu(),torch.stack([win,tie],1).double()],1))
        x=torch.cat(rows).numpy()
        table[k]=x
        print(k,x.mean(0),flush=True)
        del Q,G
    np.savez_compressed(io.OUT/'refine_audit.npz',**table,ref=io.sha(io.OUT/'native_support.npz'),
        code=io.sha(__file__),nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),
        ev=io.sha(metric.evaluate.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
