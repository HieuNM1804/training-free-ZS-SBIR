"""Diagnostic only. Read the two strongest coordinates on the known source after scoring."""
from .radial import io,torch,np,metric
from . import native_ties as nt,refine_measure as rm

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    Q=rm.embed(c['q'].cuda(),T[0],mu,False)
    G=rm.embed(c['g'].cuda(),T[1],mu,False)
    g=torch.from_numpy(r['g']).long();s=torch.from_numpy(r['s']).long();y=g[s]
    rows=[];coordinates=[];strength=[];mx=0.
    for l in range(0,len(Q),64):
        sl=slice(l,l+64);a=Q[sl];v=a@G.T
        def measure(w):
            cpu=w.cpu()
            z=metric.evaluate.batched_metrics(cpu,y[sl],g,0,100)
            if l%4096==0:
                base=metric.metrics.evaluate_batch(list(zip(cpu,y[sl],strict=True)),g,0,100)
                torch.testing.assert_close(z,base,rtol=0,atol=1e-6)
            return z
        base=measure(v)
        # Source IDs are used only here. Never choose a word via a class name.
        own=s[sl].cuda()
        src=a*G[own]
        ref=v.gather(1,own[:,None])
        torch.testing.assert_close(src.sum(1,keepdim=True),ref,atol=2.e-9,rtol=1e-4)
        val,idx=src.topk(2,1)
        coordinates.append(idx.cpu());strength.append((val/ref).cpu())
        cf=[base]
        for k in range(2):
            term=a.gather(1,idx[:,k:k+1])*G.T[idx[:,k]]
            assert term.min()>=0
            torch.testing.assert_close(term.gather(1,own[:,None]),val[:,k:k+1])
            mx=max(mx,float(((term-v)/v.clamp_min(1e-20)).max()))
            cf.append(measure((v-term).clamp_min(0)))
        rows.append(torch.stack(cf,1))
        if l%4096==0:print(l,mx,flush=True)
    assert mx<1e-5
    x=torch.cat(rows).numpy();print(x.astype(float).mean(0),mx,flush=True)
    np.savez_compressed(io.OUT/'refine_pivotal.npz',x=x,idx=torch.cat(coordinates).numpy(),
        share=torch.cat(strength).numpy(),mx=mx,ref=io.sha(io.OUT/'native_support.npz'),
        code=io.sha(__file__),nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),
        ev=io.sha(metric.evaluate.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
