"""Single-image spatial variation vs leave-anchor-out natural redraw differences."""
from pathlib import Path
from .radial import io,torch,np,normalize
from . import native_ties as nt,ordered_route as m

def response(a,V,last,v):
    W=a.double();V=V.double()
    mass=W.sum(-1,keepdim=True)
    mean=(W.unsqueeze(2)@V)/mass.unsqueeze(-1)
    raw=(W.unsqueeze(-1)*(V-mean)).transpose(1,2).flatten(2)
    Z=raw@last.attn.out_proj.weight.double().T
    Y=((Z-Z.mean(2,keepdim=True))*v.ln_post.weight.double())@v.proj.double()
    return Y/Y.norm(dim=(1,2),keepdim=True)

def extract(c):
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    reader=io.visual.VisualReadouts(ck);v=reader.visual;last=reader.blocks[-1]
    bank=io.fixed.filters(reader)
    mean,sd=[torch.tensor(x,device='cuda')[:,None,None] for x in (io.CLIP_MEAN,io.CLIP_STD)]
    paths=io.paths()[0];out=[];err=torch.zeros(4,device='cuda',dtype=torch.double)
    for j,b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True)):
        sl=slice(64*j,64*(j+1))
        x=b.cuda().permute(0,3,1,2).contiguous().float()/255
        h=v.conv1((x-mean)/sd).flatten(2).transpose(1,2)
        seq=v.ln_pre(torch.cat((v.class_embedding.expand(len(h),1,-1),h),1)+v.positional_embedding).transpose(0,1)
        for layer in reader.blocks[:-1]:seq=layer(seq)
        w,value,f=m.terms(last,seq,bank)
        a=w[:,:,1:].double();total=a.sum(-1,keepdim=True)
        V=value[:,:,1:]
        states=[a,(total/49).expand_as(a),total*f.double().softmax(2)]
        R=torch.stack([response(t,V,last,v) for t in states],1)
        cls=normalize(v.ln_post(last(seq)[0])@v.proj,dim=-1)
        err[0]=torch.maximum(err[0],abs(cls-c['q'][sl].cuda()).max())
        err[1]=torch.maximum(err[1],abs(R.sum(2)).max())
        err[2]=torch.maximum(err[2],abs(R.norm(dim=(2,3))-1).max())
        if j%32==0:
            err[3]=torch.maximum(err[3],abs(R[:1,0]-response(a[:1],V[:1],last,v)).max())
            print('RGB',j,err,flush=True)
        out.append(R.float().cpu())
    assert err.max()<1.e-6
    return torch.cat(out),err.cpu().numpy()

def audit(R,Q,s,g):
    idx,src,n=s.unique(return_inverse=True,return_counts=True)
    y=g[idx]
    assert (y.bincount()==100).all()
    sums=Q.new_zeros((len(idx),512)).index_add_(0,src,Q)
    center=sums/n[:,None]
    means=Q.new_zeros((25,512)).index_add_(0,y,center)/100
    results=[];meta=[];maxerr=0.
    for k in range(25):
        sources=torch.where(y==k)[0];group=torch.where(g[s]==k)[0]
        valid=group[n[src[group]]>=3]
        ar=torch.arange(100,device=Q.device)
        loc=torch.searchsorted(sources,src[group]);freq=n[sources]
        E=Q[group]-center[src[group]]
        scale=2./(freq[loc]*(freq[loc]-1)).double().clamp_min(1)
        scale=scale*freq[loc].double()
        # 2/(n-1) * sum_i (x_i - mean)^2 is the mean squared pair difference.
        E=E*scale.sqrt()[:,None]
        C=means[k]+(means[k]-center[sources])/99
        others=means[torch.arange(25,device=Q.device)!=k]
        values=[]
        for a in valid.split(32):
            u=src[a];j=torch.searchsorted(sources,u)
            m=(sums[u]-Q[a])/(n[u,None]-1)
            same=(loc[None,:]==j[:,None]) & (group[None,:]!=a[:,None])
            D=(Q[group][None,:,:]-m[:,None,:])*same[:,:,None]
            M=center[sources][None]-m[:,None,:]
            M=M*(ar[None,:,None]!=j[:,None,None])
            B=others[None]-C[j,None,:]
            O=E[None].expand(len(a),-1,-1)*(loc[None,:,None]!=j[:,None,None])
            V=R[a.cpu()].cuda().double()
            V=V/V.norm(dim=(2,3),keepdim=True)
            A=V.flatten(1,2)
            def J(Z):
                u=(A@Z.transpose(1,2)).view(len(a),3,49,-1)
                numer=u.square().sum((2,3));denom=Z.square().sum((1,2))
                assert denom.min()>0
                return 512*numer/denom[:,None]
            t=torch.stack([J(z) for z in (D,O,M,B)],2)
            if len(values)==0:
                own=Q[group[same[0]]]
                assert len(own)==int(n[u[0]])-1
                ii,jj=torch.triu_indices(len(own),len(own),1,device=Q.device)
                dif=own[ii]-own[jj]
                raw=512*(V[0]@dif.T).square().sum((1,2))/dif.square().sum()
                maxerr=max(maxerr,float(abs(raw-t[0,:,0]).max()))
                torch.testing.assert_close(m[0],own.mean(0),atol=1e-11,rtol=0)
                torch.testing.assert_close(C[j[0]],center[sources[sources!=u[0]]].mean(0),atol=1e-11,rtol=0)
            values.append(t)
        z=torch.cat(values)
        count=(freq>=3).sum()
        out=(z/n[src[valid],None,None]).sum(0)/count
        results.append(out);meta.append([int(count),len(valid)])
        if k%5==0:print(k,out,flush=True)
    assert maxerr<1.e-8
    return torch.stack(results).cpu().numpy(),np.array(meta),maxerr

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3)
    r,c=nt.cached()
    R,err=extract(c)
    g=torch.from_numpy(r['g']).long().cuda();s=torch.from_numpy(r['s']).long().cuda()
    x,counts,mx=audit(R,c['q'].cuda().double(),s,g)
    print('final',counts.sum(0),x.mean(0),mx,flush=True)
    np.savez_compressed(io.OUT/'redraw_span.npz',x=x,counts=counts,mx=mx,err=err,
        code=io.sha(__file__),nt=io.sha(nt.__file__),m=io.sha(m.__file__),
        fixed=io.sha(io.fixed.__file__),ref=io.sha(io.OUT/'native_support.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
