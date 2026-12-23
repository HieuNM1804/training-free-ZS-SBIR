"""Diagnostic within image. Test which patch readout transfers label evidence at equal native logits."""
from pathlib import Path
from .radial import io,torch,np,normalize,freeze
from . import native_ties as nt,refine_measure as rm
from torch.nn import functional as F

def read(last,seq,op,bank):
    w=last.attn.in_proj_weight.chunk(3);bias=last.attn.in_proj_bias.chunk(3)
    n=seq.shape[1];z=last.ln_1(seq).transpose(0,1)
    q=F.linear(z[:,0],w[0],bias[0]).reshape(n,12,1,64)
    k=F.linear(z[:,1:],w[1],bias[1]).reshape(n,49,12,64).transpose(1,2)
    v=F.linear(z[:,1:],w[2]).reshape(n,49,12,64).transpose(1,2)
    a=((q@k.transpose(-1,-2)).squeeze(2)/8).softmax(-1)
    b=F.linear(z[:,1:],bank).transpose(1,2).softmax(-1)
    u=torch.full_like(b,1/49.)
    y=freeze.pool(v.double(),torch.stack([u.double(),a.double(),b.double(),a.double()-u,b.double()-u]),op)
    err=(y[1:3]-y[3:]-y[0]).abs().max()
    return normalize(y,dim=-1).transpose(0,1),err

def visual(c):
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    reader=io.visual.VisualReadouts(ck);v=reader.visual
    bank=io.fixed.filters(reader);last=reader.blocks[-1]
    op={'out':last.attn.out_proj.weight.double(),'gain':v.ln_post.weight.double(),'proj':v.proj.double()}
    mu,sd=[torch.tensor(t,device='cuda')[:,None,None] for t in (io.CLIP_MEAN,io.CLIP_STD)]
    err=np.zeros(3);data=[]
    for k,role,paths in zip(['q','g'],['sketch','photo'],io.paths()):
        ref=freeze.source(role)[0]['visual'];rows=[]
        for j,b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True)):
            sl=slice(64*j,64*(j+1))
            x=b.cuda().permute(0,3,1,2).contiguous().float()/255
            h=v.conv1((x-mu)/sd).flatten(2).transpose(1,2)
            seq=v.ln_pre(torch.cat((v.class_embedding.expand(len(h),1,-1),h),1)+v.positional_embedding).transpose(0,1)
            for layer in reader.blocks[:-1]:seq=layer(seq)
            f,e=read(last,seq,op,bank)
            cls=normalize(v.ln_post(last(seq)[0])@v.proj,dim=-1)
            err=np.maximum(err,[float(e),float((f[:,2]-ref[sl].cuda()).abs().max()),float((cls-c[k][sl].cuda()).abs().max())])
            rows.append(f)
            if j%128==0:print(k,j,err,flush=True)
        data.append(torch.cat(rows))
    assert err[0]<1.e-10 and err[1:].max()<1.e-5
    return data,err

def targets(dst,dlab,dsrc,y,source):
    sums=torch.zeros((25,512),device=dst.device,dtype=torch.double).index_add_(0,dlab,dst.double())
    n=dlab.bincount()[:,None]
    count=dsrc.bincount(minlength=17100)[:,None]
    base=torch.zeros((17100,512),device=dst.device,dtype=torch.double).index_add_(0,dsrc,dst.double())
    assert (n[y]>count[source]).all()
    same=(sums[y]-base[source])/(n[y]-count[source])
    other=(sums.sum(0)-sums)/(len(dst)-n)
    return same-other[y]

def test(x,V,T,m,target):
    assert len(x)==len(V)==len(target)
    bias=V.mean(0)
    out=[]
    for i in range(0,len(x),64):
        sl=slice(i,i+64)
        L=(100*(x[sl]@T[0].T)).double()
        p=(L+m.log().double()).softmax(1)
        goal=100*(target[sl]@T[1].double().T)
        views=torch.cat([V[sl],V[sl]-bias],1)
        obs=views@T[0].double().T
        blocks=[]
        for sub in [slice(0,601),slice(601,None)]:
            z,r=L[:,sub].sort(dim=1,descending=True,stable=True)
            h=z[:,:-2]-z[:,2:]
            w=torch.where(h>0,(z[:,1:-1]-z[:,2:])/h,.5)
            assert w.min()>=0 and w.max()<=1
            def resid(A):
                u=A[:,:,sub].gather(2,r[:,None].expand(-1,A.size(1),-1))
                return u[:,:,1:-1]-w[:,None]*u[:,:,:-2]-(1-w[:,None])*u[:,:,2:]
            a=p[:,sub].gather(1,r[:,1:-1])
            Y=resid(goal[:,None,:])
            R=resid(obs)
            val=(R.sign()*Y*a[:,None]).sum(2)
            blocks.append(torch.cat([a.sum(1,keepdim=True),(a*h).sum(1,keepdim=True),val],1))
        out.append(torch.stack(blocks,1).cpu())
        if i%4096==0:print('measure',i,flush=True)
    return torch.cat(out).numpy()

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,m=rm.bank(c)
    (V,W),err=visual(c)
    X=c['q'].cuda();Z=c['g'].cuda()
    g=torch.from_numpy(r['g']).long().cuda();s=torch.from_numpy(r['s']).long().cuda()
    y=g[s];ix=torch.arange(len(g),device='cuda')
    A=test(X,V,T,m,targets(Z,g,ix,y,s))
    B=test(Z,W,T.flip(0),m,targets(X,y,s,g,ix))
    for key,v in [('sketch',A),('photo',B)]:
        print(key,v.sum((0,1))/v[:,:,0].sum(),flush=True)
    np.savez_compressed(io.OUT/'route_transfer.npz',q=A,g=B,err=err,code=io.sha(__file__),
        ref=io.sha(io.OUT/'native_support.npz'),nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),
        fixed=io.sha(io.fixed.__file__),fr=io.sha(freeze.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
