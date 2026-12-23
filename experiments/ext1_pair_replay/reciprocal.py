"""Ext-1 only. Count directed redraw disagreements on the original rankings."""
import numpy as np
import torch, triton
import triton.language as tl
from experiments.ext1_visual_error_audit import trajectory as tr, audit, capture as io

@triton.jit
def _counts(X,I,O,C:tl.constexpr,P:tl.constexpr,B:tl.constexpr):
    u=tl.program_id(0)
    z=u//(P*C)
    h=tl.load(I+4*z+3).to(tl.int32)
    p=h*P+u//C%P
    g=u%C
    if h!=g:
        t=tl.arange(0,B)
        a=tl.load(I+4*z).to(tl.int32)*P*C
        b=tl.load(I+4*z+1).to(tl.int32)*P*C
        s=tl.load(I+4*z+2).to(tl.int32)*P*C
        v=tl.load(X+s+g*P+t,mask=t<P,other=0)
        eligible=(v>tl.load(X+s+p)) & (v<32767)
        x=tl.load(X+a+g*P+t,mask=t<P,other=32767)<tl.load(X+a+p)
        y=tl.load(X+b+g*P+t,mask=t<P,other=32767)<tl.load(X+b+p)
        tl.store(O+u*6,tl.sum((x & (~y) & eligible).to(tl.int32),0))
        tl.store(O+u*6+1,tl.sum((y & (~x) & eligible).to(tl.int32),0))
        tl.store(O+u*6+2,tl.sum((x & y & eligible).to(tl.int32),0))
        tl.store(O+u*6+3,tl.sum(eligible.to(tl.int32),0))
        tl.store(O+u*6+4,tl.sum(x.to(tl.int32),0))
        tl.store(O+u*6+5,tl.sum(y.to(tl.int32),0))

@torch.inference_mode()
def run():
    io.setup()
    Q,qs=tr.read('sketch','patch');G,gs=tr.read('photo','patch')
    db=G[22].cuda()
    def rank(x):return torch.cat([audit.order(v.cuda()@db.T) for v in x.split(64)])
    r=rank(Q[22]);_,gl,src=io.labels();srcs,ix=src.unique(return_inverse=True)
    r=torch.cat([r,rank(G[22,srcs])]); c,p=25,800
    sizes=gl.bincount();assert r.shape==(16679,17100) and sizes.max()==p
    perm=torch.full((c,p),17100,dtype=torch.long)
    for j in range(c):perm[j,:sizes[j]]=torch.where(gl==j)[0]
    X=torch.nn.functional.pad(r,(0,1),value=32767)[:,perm.flatten()].contiguous().cuda()
    peers=[torch.where(ix==j)[0].tolist() for j in range(len(srcs))]
    pairs=np.asarray([(a,b,14179+j,int(gl[src[a]])) for j,ls in enumerate(peers) for a in ls for b in ls if a<b])
    assert len(pairs)==35852
    out=[];P=torch.as_tensor(pairs,device='cuda',dtype=torch.int32); sizes=sizes.cuda()
    for step,t in enumerate(P.split(128)):
        n=len(t);o=torch.zeros(n,p,c,6,device='cuda',dtype=torch.int16)
        _counts[(n*p*c,)](X,t,o,c,p,1024,num_warps=4)
        i,j,s,h=t.long().T
        k=h[:,None]*p+torch.arange(p,device='cuda')
        a=X[i[:,None],k];b=X[j[:,None],k]
        if step%50==0:
            print(step,flush=True)
            for z in (0,n-1):
                r=X[t[z,:3].long()];pos=k[z,:sizes[h[z]].item():73]
                bad=r[:,None,:]<r[:,pos,None]
                ok=(r[2,None,:]>r[2,pos,None])&(r[2,None,:]<32767)
                u,v=bad[:2];ref=torch.stack([u&~v&ok,v&~u&ok,u&v&ok,ok,u,v],-1)
                ref=ref.view(len(pos),c,p,6).sum(2);ref[:,h[z]]=0
                assert torch.equal(ref,o[z,:len(pos)*73:73])
        x,y,both,total,full_i,full_j=(o*(a<32767)[:,:,None,None]).double().unbind(-1)
        w=1/(sizes[h,None,None].double()*a[:,:,None]);v=1/(sizes[h,None,None].double()*b[:,:,None])
        xx=x*w;yy=y*v; minimum=torch.minimum
        excess=both-(x+both)*(y+both)/total.clamp_min(1)
        add=lambda u:u.sum((1,2))
        cols=[add(xx),add(yy),minimum(xx.sum(2),yy.sum(2)).sum(1),add(minimum(xx,yy)),
              add(x+y),add(minimum(x,y)),add(excess),add(both),add((x+excess)*w+(y+excess)*v),
              add(full_i*w),add(full_j*v)]
        out.append(torch.cat([torch.stack(cols,1),xx.sum(1),yy.sum(1),full_i.sum(1),full_j.sum(1)],1).cpu())
    data=torch.cat(out).numpy()
    np.savez_compressed(io.OUT/'reciprocal.npz',pairs=pairs,values=data,code=io.sha(__file__),sketch=qs['sha256'],photo=gs['sha256'],device=torch.cuda.get_device_name())
    print('done',data.shape,flush=True)

if __name__=='__main__':run()

