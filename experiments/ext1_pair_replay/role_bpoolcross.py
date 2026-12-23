from .role_b1trace import io,nt,t,np,wb,normalize
from .role_b1inverse import metric
from pathlib import Path
import os

@t.inference_mode()
def run(k):
    v=wb.setup().visual;r,c=nt.cached();t.set_num_threads(2)
    g=t.from_numpy(r['g']);src=t.from_numpy(r['s']).long();y=g[src];drawn=t.zeros_like(g,dtype=t.bool);drawn[src]=True;q=c['q'].cuda()
    from .role_b1inverse import pv,source
    m=pv.rebuild(*c['W']);D,T=c['W'].cuda()
    P=source(m,q).softmax(1) if k=='B' else (100*(q@D.T)).softmax(1).double()
    res=[]
    for j in range(2):
        if j==0:
            Q=pv.query(m,q,601,30.) if k=='B' else normalize(P@m.output_atoms,dim=1).float()
            R=c['g'].cuda()
        else:
            Q=P.float();R=(100*(c['g'].cuda()@T.T)).softmax(1)
        z=[]
        assert len(R)==17100
        for i,query_batch in enumerate(Q.split(64)):
            assert query_batch.size(1)==R.size(1)
            sl=slice(i*64,i*64+len(query_batch));s=(query_batch@R.T).cpu()
            score=metric.evaluate.batched_metrics(s,y[sl],g,0,100)
            # Use all gallery entries of the relevant class. Midrank handles ties.
            results=[]
            for ix in range(len(s)):
                mask=(g==y[sl][ix]);v=s[ix,mask];pool=drawn[mask];true=s[ix,src[sl][ix]]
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
    np.testing.assert_array_equal(r['B' if k=='B' else 'W'][:,:2],res[int(k!='B')][:,:2]);name='role_'+('b' if k=='B' else 'n')+'poolcross'
    np.savez_compressed(io.OUT/(name+'.npz'),a=res,code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],ev=io.sha(metric.evaluate.__file__),ck=r['ck'],gpu=t.cuda.get_device_name())
if __name__=='__main__':run('B')
