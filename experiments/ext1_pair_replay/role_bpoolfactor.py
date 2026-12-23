from .role_b1trace import io,nt,t,np,wb,normalize
from .role_b1inverse import metric
from pathlib import Path
import os

@t.inference_mode()
def run(k):
    v=wb.setup().visual;r,c=nt.cached();t.set_num_threads(2)
    g=t.from_numpy(r['g']);src=t.from_numpy(r['s']).long();y=g[src];drawn=t.zeros_like(g,dtype=t.bool);drawn[src]=True;q=c['q'].cuda()
    from .role_b1spectrum import swap_order,inv,pv
    lab=g;ref=r;which=int(k=='N');g=c['g'].cuda()
    Q,F = c['W'].cuda()
    model = pv.rebuild(*c['W'])
    A = model.output_atoms
    b = inv.source(model,q).softmax(1)
    w = (100*(q@Q.T)).softmax(1).double()
    rg = g.double()@A.T
    rw = (100*(g@F.T)).softmax(1).double()
    query = swap_order(b,w)
    gallery = swap_order(rg,rw)
    res=[]
    for i,prob in enumerate(query):
        raw=prob@A
        for j in range(2*which,2*which+2):
            if j==0:
                X=pv.query(model,q,601,30.) if i==0 else normalize(raw,dim=1).float();R=g
            else:
                X=(prob/raw.norm(dim=1,keepdim=True) if j==2 else prob).float();R=gallery[j].float()
            z=[]
            assert len(R)==17100
            for i,query_batch in enumerate(X.split(64)):
                assert query_batch.size(1)==R.size(1)
                sl=slice(i*64,i*64+len(query_batch));s=(query_batch@R.T).cpu()
                score=metric.evaluate.batched_metrics(s,y[sl],lab,0,100)
                # Use all gallery entries of the relevant class. Midrank handles ties.
                results=[]
                for ix in range(len(s)):
                    mask=(lab==y[sl][ix]);v=s[ix,mask];pool=drawn[mask];true=s[ix,src[sl][ix]]
                    assert pool.sum()==100 and len(v)>100
                    ordered=v.sort().values;subset=v[pool]
                    left=t.searchsorted(ordered,subset);right=t.searchsorted(ordered,subset,right=True)
                    avg=(left.double()+right-1)/(2*(len(v)-1))
                    def wins(values):return ((true>values).double()+.5*(true==values)).sum()
                    original=(wins(v)-.5)/(len(v)-1);local=(wins(subset)-.5)/99
                    results.append(t.stack([original,local,avg.mean(),(avg.sum()-original)/99]))
                out=t.stack(results)
                z.append(t.cat([score,out],1))
            del R
            res.append(t.cat(z).numpy());print(j,res[-1].astype(float).mean(0),flush=True)
    name='role_'+k.lower()+'poolfactor'
    np.savez_compressed(io.OUT/(name+'.npz'),a=res,code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],ev=io.sha(metric.evaluate.__file__),ck=r['ck'],gpu=t.cuda.get_device_name())
if __name__=='__main__':run('B')
