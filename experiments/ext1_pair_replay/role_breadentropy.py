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
    def H(x):return -t.special.xlogy(x,x).sum(1,True)
    errs=[]
    def match(a,b):
        out=[]
        for x,y0 in zip(a.split(128),b.split(128)):
            l=x.double().log();goal=H(y0.double());lo=t.zeros_like(goal);hi=lo+1
            for _ in range(16):
                above=H((hi*l).softmax(1))>goal
                if not above.any():break
                hi=t.where(above,hi*2,hi)
            for _ in range(30):
                mid=(lo+hi)/2;above=H((mid*l).softmax(1))>goal
                lo=t.where(above,mid,lo);hi=t.where(above,hi,mid)
            val=(hi*l).softmax(1).float();err=(H(val.double())-goal).abs().max().item();assert err<1e-5
            errs.append(err);out.append(val)
        return t.cat(out)
    res=[]
    for j in range(4):
        C=match(A,B) if j<2 else match(B,A)
        R=C if j in (0,3) else swap(B if j==1 else A,C)
        del C
        z=[]
        for i,X in enumerate(Q.split(64)):
            z.append(metric.evaluate.batched_metrics((X@R.T).cpu(),y[i*64:i*64+len(X)],g,0,100))
        del R
        res.append(t.cat(z).numpy());print(j,res[-1].astype(float).mean(0),flush=True)
    name='role_'+('b' if k=='W' else 'n')+'readentropy'
    ties=[int((x.topk(2,1).values.diff(dim=1)==0).sum()) for x in (A,B)]
    np.savez_compressed(io.OUT/(name+'.npz'),a=res,err=errs,ties=ties,code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],ev=io.sha(metric.evaluate.__file__),ck=r['ck'],gpu=t.cuda.get_device_name())
if __name__=='__main__':run('W')
