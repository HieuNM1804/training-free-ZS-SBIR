"""Ext-1 only. Recompute z with a uniform prior after deleting the first 601 entries."""
from .radial import io, torch as t, np, metric
from . import native_ties as nt, refine_measure as rm

@t.inference_mode()
def run():
    io.setup()
    t.set_num_threads(3)
    r,c=nt.cached()
    T,m=rm.bank(c)
    assert c['N'].shape==(2,32875,512) and m.shape==(33121,)
    T=T[:,601:].contiguous()
    assert T.shape==(2,32520,512) and m[601:].unique().numel()==1
    def embed(v,A):
        return t.cat([(100*(b.cuda()@A.T)).softmax(1) for b in v.split(512)])
    Q,G=embed(c['q'],T[0]),embed(c['g'],T[1])
    assert (len(Q),len(G))==(14179,17100)
    for x,k,a in zip([Q,G],['q','g'],T):
        t.testing.assert_close(x.sum(1),t.ones_like(x[:,0]),atol=1e-6,rtol=0)
        check=rm.embed(c[k][:512].cuda(),a,t.full_like(m[601:],1/32520),False)
        t.testing.assert_close(x[:512],check,atol=1e-6,rtol=1e-5)
    g=t.from_numpy(r['g']); y=g[r['s']]; gd=g.cuda()
    results=[]
    for l in range(0,len(Q),64):
        sl=slice(l,l+64)
        v=Q[sl]@G.T
        bounds=nt.bounds(v,gd==y[sl,None].cuda())
        s=v.cpu(); rows=[]
        for h,k in [(0,100),(200,200)]:
            a=metric.evaluate.batched_metrics(s,y[sl],g,h,k)
            if l%4096==0:
                b=metric.metrics.evaluate_batch(list(zip(s,y[sl],strict=True)),g,h,k)
                t.testing.assert_close(a,b,atol=1e-6,rtol=0)
            rows.append(a.double())
        results.append(t.cat([*rows,bounds.cpu()],1))
        if l%4096==0:print(l,flush=True)
    x=t.cat(results).numpy()
    print('E',x.mean(0),flush=True)
    np.savez_compressed(io.OUT/'role_zminus.npz',x=x,code=io.sha(__file__),nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),ref=io.sha(io.OUT/'native_support.npz'),ck=r['ck'],cache=r['cache'],ev=io.sha(metric.evaluate.__file__),metric=io.sha(metric.metrics.__file__),gpu=t.cuda.get_device_name(),seed=42)

if __name__=='__main__':run()
