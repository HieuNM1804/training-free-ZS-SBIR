"""Is the alignment of patch variation and class contrasts specific to the true class?"""
from pathlib import Path
from .radial import io,torch,np,normalize
from . import native_ties as nt,ordered_route as m,redraw_span as rs

def extract(c):
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    reader=io.visual.VisualReadouts(ck);v=reader.visual;last=reader.blocks[-1]
    bank=io.fixed.filters(reader)
    mean,sd=[torch.tensor(x,device='cuda')[:,None,None] for x in (io.CLIP_MEAN,io.CLIP_STD)]
    paths=io.paths()[0];out=[];axes=[];err=torch.zeros(3,device='cuda',dtype=torch.double)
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
        R=torch.stack([rs.response(t,V,last,v) for t in states],1)
        z=last.ln_1(seq).transpose(0,1)
        value0=torch.nn.functional.linear(z[:,1:],last.attn.in_proj_weight.chunk(3)[2])
        value0=value0.reshape(len(h),49,12,64).transpose(1,2)
        read=(a.unsqueeze(2)@value0.double()).flatten(1)
        P=read@last.attn.out_proj.weight.double().T
        U=((P-P.mean(1,keepdim=True))*v.ln_post.weight.double())@v.proj.double()
        cls=normalize(v.ln_post(last(seq)[0])@v.proj,dim=-1)
        Q=normalize(cls.double(),dim=-1)
        F=normalize(U-((Q*U).sum(1,keepdim=True)*Q),dim=-1)
        err[0]=torch.maximum(err[0],abs(cls-c['q'][sl].cuda()).max())
        err[1]=torch.maximum(err[1],abs(R.sum(2)).max())
        err[2]=torch.maximum(err[2],abs((Q*F).sum(1)).max())
        if j%96==0:print('RGB',j,err,flush=True)
        out.append(R.float().cpu());axes.append(torch.stack([Q,F],1).cpu())
    assert err.max()<1.e-6
    return torch.cat(out),torch.cat(axes),err.cpu().numpy()

def design(g,s):
    rng=np.random.default_rng(42)
    loc=np.full(len(g),-1,dtype=np.int32)
    src=np.unique(s);loc[src]=0
    for k in range(25):
        idx=src[g[src]==k];assert len(idx)==100
        loc[rng.permutation(idx)[:50]]=1
    for k in range(25):
        idx=rng.permutation(np.where((g==k)&(loc==-1))[0])
        cut=len(idx)//2
        loc[idx[:cut]]=2;loc[idx[cut:]]=3
    return loc

def targets(c,g,s,loc):
    Q=c['q'].cuda().double();P=c['g'].cuda().double()
    U=torch.zeros_like(P).index_add_(0,s,Q)/s.bincount(minlength=len(P)).clamp_min(1)[:,None]
    def avg(V,k):
        return torch.stack(
            [V[(loc==k)&(g==j)].mean(0) for j in range(25)])
    add=torch.stack([P[(loc>=2)&(g==j)].mean(0) for j in range(25)])
    return [torch.stack([avg(U,1-k),avg(P,1-k),add,avg(P,2),avg(P,3)]) for k in (0,1)]

def measure(R,axis,c,r):
    s=torch.as_tensor(r['s'],device='cuda',dtype=torch.long);g=torch.as_tensor(r['g'],device='cuda',dtype=torch.long)
    loc=torch.as_tensor(design(r['g'],r['s']),device='cuda')
    T=targets(c,g,s,loc);counts=s.bincount(minlength=len(g))
    a,b=torch.triu_indices(25,25,1,device='cuda')
    result=[];retained=[];mx=0.;m2=0.
    # Multiplying each row by C compares all 24 pairs involving a class with the 276 others.
    u=torch.arange(25,device='cuda')
    W=((a[:,None]==u)|(b[:,None]==u)).double()
    C=W/24-(1-W)/276
    for half in (0,1):
        M=T[half];L=normalize(M[:,a]-M[:,b],dim=2)
        cols=L.flatten(0,1).T
        res=torch.zeros((25,3,3,5,25),device='cuda',dtype=torch.double)
        norm=torch.zeros((25,3,3),device='cuda',dtype=torch.double)
        for j,q in enumerate(torch.where(loc[s]==half)[0].split(32)):
            Q=q.cpu();A=R[Q].cuda().double();H=axis[Q].cuda().double()
            out=[];power=[]
            for i in range(3):
                if i:
                    v=H[:,i-1,None,None,:]
                    A=A-(A*v).sum(-1,keepdim=True)*v
                    mx=max(mx,float((A*v).sum(-1).abs().max()))
                n=A.norm(dim=(2,3),keepdim=True)
                power.append(n.squeeze(-1).squeeze(-1).square())
                E=A/n
                S=512*((E.flatten(0,2)@cols).reshape(len(q),3,49,5,300)).square().sum(2)
                scores=S@C
                if j==0:
                    for k in (0,8,24):
                        mask=(a==k)|(b==k)
                        m2=max(m2,float((scores[0,:,:,k]-S[0][...,mask].mean(-1)+S[0][...,~mask].mean(-1)).abs().max()))
                out.append(scores)
            weight=1./(50*counts[s[q]].double())
            res.index_add_(0,g[s[q]],torch.stack(out,1)*weight[:,None,None,None,None])
            norm.index_add_(0,g[s[q]],torch.stack(power,1)*weight[:,None,None])
        print('half',half,'diag',res.diagonal(dim1=0,dim2=4).mean(-1),mx,m2,flush=True)
        result.append(res.cpu().numpy());retained.append(norm.cpu().numpy())
    assert mx<1.e-9 and m2<1.e-9
    return np.stack(result),np.stack(retained),mx,m2

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached()
    old=io.OUT/'redraw_span.npz';assert np.load(old)['code']==io.sha(rs.__file__)
    R,H,err=extract(c)
    file=io.META/'redraw_contrast_q.pt'
    torch.save(dict(R=R,axes=H),file)
    x,n,mx,m2=measure(R,H,c,r)
    np.savez_compressed(io.OUT/'redraw_contrast.npz',x=x,n=n,mx=mx,m2=m2,err=err,
        code=io.sha(__file__),nt=io.sha(nt.__file__),m=io.sha(m.__file__),rs=io.sha(rs.__file__),
        prior=io.sha(old),ref=io.sha(io.OUT/'native_support.npz'),gpu=torch.cuda.get_device_name(),
        features=io.sha(file))
if __name__=='__main__':run()
