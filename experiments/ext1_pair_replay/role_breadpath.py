from .role_b1trace import io,nt,t,np,wb,normalize
from .role_b1inverse import metric
from pathlib import Path
import os

@t.inference_mode()
def run(k):
    v=wb.setup().visual;r,c=nt.cached();t.set_num_threads(2)
    g=t.from_numpy(r['g']);y=g[r['s']];q=c['q'].cuda()
    h=t.load(io.META/'trace601_g.pt',weights_only=True,mmap=True,map_location='cpu')
    U=t.cat([normalize(v.ln_post(b.cuda())@v.proj,dim=1) for b in h[:,23].split(64)])
    D,T=c[k].cuda();Q=(100*(q@D.T)).softmax(1)
    A=(100*(U@T.T)).softmax(1);B=(100*(c['g'].cuda()@T.T)).softmax(1)
    def swap(a,b):
        z=t.empty_like(a)
        for x,u,w in zip(z.split(128),a.split(128),b.split(128)):
            i=u.argsort(1,descending=True);p=w.sort(1,descending=True).values
            x.scatter_(1,i,p);assert t.equal(x.gather(1,i),p)
        return z
    res=[]
    for j in range(4):
        R=A if j==0 else B if j==3 else swap(B,A) if j==1 else swap(A,B)
        z=[]
        for i,X in enumerate(Q.split(64)):
            z.append(metric.evaluate.batched_metrics((X@R.T).cpu(),y[i*64:i*64+len(X)],g,0,100))
        del R
        res.append(t.cat(z).numpy());print(j,res[-1].astype(float).mean(0),flush=True)
    np.testing.assert_array_equal(r[k][:,:2],res[3]);name='role_'+('b' if k=='W' else 'n')+'readpath'
    ties=[int((x.topk(2,1).values.diff(dim=1)==0).sum()) for x in (A,B)]
    np.savez_compressed(io.OUT/(name+'.npz'),a=res,ties=ties,code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],ev=io.sha(metric.evaluate.__file__),ck=r['ck'],gpu=t.cuda.get_device_name())
if __name__=='__main__':run('W')
