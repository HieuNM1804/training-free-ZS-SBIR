from .role_b1trace import io,nt,t,np,wb,normalize
from .role_b1inverse import metric
from pathlib import Path
import os

@t.inference_mode()
def run(k):
    v=wb.setup().visual;r,c=nt.cached();t.set_num_threads(2)
    g=t.from_numpy(r['g']);src=t.from_numpy(r['s']).long();y=g[src];drawn=t.zeros_like(g,dtype=t.bool);drawn[src]=True;q=c['q'].cuda()
    h=t.load(io.META/'trace601_g.pt',weights_only=True,mmap=True,map_location='cpu')
    U=t.cat([normalize(v.ln_post(b.cuda())@v.proj,dim=1) for b in h[:,23].split(64)])
    D,T=c[k].cuda();Q=(100*(q@D.T)).softmax(1)
    X=100*(U@T.T);Y=100*(c['g'].cuda()@T.T)
    def split(x,y):
        x=x.double();y=y.double();a=x.softmax(1);b=y-x
        def slope(w):
            u=x-(w*x).sum(1,True)
            v=b-(w*b).sum(1,True)
            den=(w*u.square()).sum(1,True)
            c=(w*u*v).sum(1,True)/den
            assert ((w*u*(v-c*u)).sum(1).abs().max()<1.e-9)
            return c
        return t.cat((slope(a),slope(t.full_like(x,1/x.size(1)))),1)
    scale=t.cat([split(x,y0) for x,y0 in zip(X.split(128),Y.split(128))]);assert scale.isfinite().all()
    c0=scale[:,1,None].float();perm=t.as_tensor(np.random.default_rng(42).permutation(len(U)),device=U.device)
    norm=(c['g'].cuda()-c0*U).norm(dim=1,keepdim=True)
    res=[];ent=[]
    for j in range(5):
        if j==0:R=Y.softmax(1)
        elif j==1:R=(Y-c0*X).softmax(1)
        elif j==2:R=(Y-c0.mean()*X).softmax(1)
        elif j==3:R=(Y-c0[perm]*X).softmax(1)
        else:R=(Y*norm.mean()).softmax(1)

        z=[]
        assert R.shape==X.shape==Y.shape and len(R)==17100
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
    np.testing.assert_array_equal(r[k][:,:2],res[0][:,:2]);name='role_'+('b' if k=='W' else 'n')+'sourcenull'
    np.savez_compressed(io.OUT/(name+'.npz'),a=res,code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],ev=io.sha(metric.evaluate.__file__),ck=r['ck'],gpu=t.cuda.get_device_name())
if __name__=='__main__':run('W')
