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
    def H(x):return -t.special.xlogy(x,x).sum(1,True)
    errs=[]
    def match(a,b):
        out=t.empty_like(a);start=0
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
            errs.append(err);out[start:start+len(x)]=val;start+=len(x)
        assert start==len(a)
        return out
    c0=scale[:,1,None].float();B=(Y-c0*X).softmax(1);A=Y.softmax(1)
    V=c['g'].cuda();norm=(V-c0*U).norm(dim=1,keepdim=True)
    res=[];ent=[];del X,Y
    for j in range(5):
        if j==0:R=A
        elif j==1:R=match(A,B)
        elif j==2:R=match(B,A)
        elif j==3:R=B
        else:
            del A,B
            R=(100*(normalize(V-c0*U,dim=1)@T.T)).softmax(1)
        ent.append(t.cat([t.special.entr(b.double()).sum(1) for b in R.split(128)]).cpu().numpy())
        z=[]
        assert R.shape[1]==T.size(0) and len(R)==17100
        for i,query_batch in enumerate(Q.split(64)):
            assert query_batch.size(1)==R.size(1)
            z.append(metric.evaluate.batched_metrics((query_batch@R.T).cpu(),y[i*64:i*64+len(query_batch)],g,0,100))
        del R
        res.append(t.cat(z).numpy());print(j,res[-1].astype(float).mean(0),flush=True)
    np.testing.assert_array_equal(r[k][:,:2],res[0]);name='role_'+('b' if k=='W' else 'n')+'entangle'
    np.savez_compressed(io.OUT/(name+'.npz'),a=res,norm=norm.cpu().numpy(),err=errs,scale=scale.cpu().numpy(),ent=ent,code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],ev=io.sha(metric.evaluate.__file__),ck=r['ck'],gpu=t.cuda.get_device_name())
if __name__=='__main__':run('N')
