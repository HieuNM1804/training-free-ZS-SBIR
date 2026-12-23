"""Polar decomposition of the linear text metric during diagnostic donor exchange, diagnostic only."""
from pathlib import Path
from .radial import io,torch as t,np,normalize
from . import native_ties as nt,refine_measure as rm


def extract(ck,paths,reference,rng):
    reader=io.visual.VisualReadouts(ck);v=reader.visual
    assert len(reader.blocks)==12 and not any(p.requires_grad for p in v.parameters())
    mean,sd=[t.tensor(a,device='cuda')[:,None,None] for a in (io.CLIP_MEAN,io.CLIP_STD)]
    rows=[];mid=[]
    hook=reader.blocks[-1].ln_2.register_forward_pre_hook(lambda mod,args:mid.append(args[0]))
    for b in io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True):
        x=b.cuda().permute(0,3,1,2).contiguous().float()/255
        z=v.conv1((x-mean)/sd).flatten(2).transpose(1,2)
        z=v.ln_pre(t.cat((v.class_embedding.expand(len(z),1,-1),z),1)+v.positional_embedding).transpose(0,1)
        for block in reader.blocks:z=block(z)
        h=mid.pop();u=z-h;rows.append(t.stack([z[0],u[0],u[1:].mean(0)]))
    hook.remove();f,u,a=t.cat(rows,1).unbind(0)
    def read(r):return t.cat([normalize(v.ln_post(x)@v.proj,dim=1) for x in r.split(64)])
    assert t.equal(read(f),reference.cuda());return f,u,a,read

from .radial import metric
from . import role_link as link
@t.inference_mode()
def run():
    io.setup();t.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c);rng=np.random.default_rng(42)
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==r['ck'];q,p=io.paths()
    F,U,B,read=extract(ck,q,c['q'],rng);_,P,A,_=extract(ck,p,c['g'],rng)
    _,g,s=io.labels();src=t.unique(s);src=src[g[src].argsort()];y=g[src]
    samples=[];vectors=[];rows=[]
    for seed in (43,44,45):
        rng=np.random.default_rng(seed)
        qi=t.tensor([rng.choice((s==j).nonzero().flatten().numpy()) for j in src]);assert t.equal(s[qi],src)
        assert t.equal(y,t.arange(25).repeat_interleave(100))
        near=np.empty(2500,int);far=near.copy()
        for k in range(25):
            j=rng.permutation(100)+k*100;near[j]=np.roll(j,1)
        perm=np.stack([rng.permutation(100)+100*k for k in range(25)])
        for k in range(100):
            j=perm[rng.permutation(25),k];far[j]=np.roll(j,1)
        for ix in (near,far):assert np.array_equal(np.sort(ix),np.arange(2500)) and (ix!=np.arange(2500)).all()
        assert t.equal(y[near],y) and (y[far]!=y).all()
        N=len(g);assert N==17100;idx=t.arange(N);has=t.bincount(s,minlength=N)>0
        f,u,b=F[qi],U[qi],B[qi];vec=[read(f)]
        for nu,nb in ((U[qi],B[qi]),(P[src],A[src])):
            for ix in [near,far]:
                db=nb[ix]-b;dw=nu[ix]-u
                vec.append(read(f+(dw-db)))
        samples.append(np.stack([qi.numpy(),near,far]));vectors.extend([(x,near) for x in vec])
    mu64=mu.double();mu64=mu64/mu64.sum();Tc=T.double();Tc=Tc-(mu64@Tc)[:,None,:]
    M=(Tc[0].T*mu64)@Tc[1];U,s,Vt=t.linalg.svd(M.cpu(),full_matrices=False)
    s0=float(s.max());M=M.cpu()/s0;V=Vt.T;I=t.eye(len(s),dtype=t.float64)
    e=s/s0;Q=U@Vt;Hs=(U*e)@U.T;Hp=(V*e)@Vt
    errors=t.stack([(Hs@Q-M).abs().max(),(Q@Hp-M).abs().max(),(Q@Q.T-I).abs().max()]);assert errors.max()<1e-10
    print('SVD',float(s.min()),s0,errors.tolist(),flush=True)
    for k,K in enumerate([I,M,Q,Hs,Hp,None]):
        w=c['g'].cuda()
        if K is None:
            X=(U*e.sqrt()).float().cuda();Y=(V*e.sqrt()).float().cuda()
            w=normalize(w@Y,dim=1)
        else:K=K.float().cuda()
        for qx,near in vectors:
            x=normalize(qx@X,dim=1) if K is None else (qx if k==0 else qx@K)
            values=[]
            for l in range(0,len(y),64):
                sl=slice(l,l+64);v=(x[sl]@w.T).cpu();assert v.min()>-1 and v.max()<=1;a=metric.evaluate.batched_metrics(v,y[sl],g,0,100)
                order=((v+1)*.5).clamp(min=t.finfo(v.dtype).eps,max=1.).topk(N,1,sorted=True).indices
                rank=t.empty_like(order).scatter_(1,order,idx.expand_as(order))
                own=rank.gather(1,src[sl,None].long());win=(rank>own)&has&(g==y[sl,None])
                left=win&(idx!=src[near][sl,None]);values.append(t.cat([a,win.sum(1,True)/99,left.sum(1,True)/98],1))
            out=t.cat(values).reshape(25,100,4).double();assert out.isfinite().all()
            rows.append(out.mean(1).numpy());print(len(rows),out.mean((0,1)).tolist(),flush=True)
        del w
    np.savez_compressed(io.OUT/'role_donorpolar.npz',a=np.array(rows).reshape(6,3,5,25,4),sv=s.numpy(),errors=errors.numpy(),sample=samples,src=src.numpy(),code=io.sha(__file__),gpu=t.cuda.get_device_name(),ck=io.sha(ck),ref=io.sha(io.OUT/'native_support.npz'),rm=io.sha(rm.__file__),link=io.sha(link.__file__),ev=io.sha(metric.evaluate.__file__))
if __name__=='__main__':run()
