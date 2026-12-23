"""Attribution only. Freeze z, factor weighted inversions into individual photo coefficients."""
from pathlib import Path
from .radial import io,torch,np,normalize
from . import native_ties as nt,refine_measure as rm,role_winner_v2 as win

def coefs(P,D):
    B,N=P.shape
    p=P.double()/P.sum(1,keepdim=True)/torch.arange(1,N+1,device=P.device)
    def scan(x):return x.cumsum(1)
    def after(x):return scan(x.flip(1)).flip(1)
    def same(d,x):
        ix=d.argsort(dim=1,stable=True)
        z=d.gather(1,ix);u=x.gather(1,ix);r=scan(u)
        b=torch.where(z==z.roll(1,1),0,r-u);b[:,0]=0
        return torch.zeros_like(r).scatter(1,ix,r-b.cummax(1).values)
    n=(~P).double();a=p*scan(n)-n*after(p)
    ok=D>=0;m=n*ok;w=p*ok
    b=w*(scan(m)-same(D,m))-m*(after(w)-same(D.flip(1),w.flip(1)).flip(1))
    A=torch.stack([a,b]);assert A.sum(2).abs().max()<1e-10
    return A

def groups(X,g,s):
    def add(ids,values,k):return values.new_zeros(k,values.size(1)).index_add_(0,ids,values)
    n=s.bincount(minlength=len(g));ids=n.nonzero().flatten();y=g[s]
    assert g[ids].bincount().eq(100).all()
    agg=add(s,X,len(g));src=agg[ids]/n[ids,None];cs=add(g[ids],src,25)
    outside=(cs.sum(0)-cs)/2400
    base=(cs[y]-agg[s]/n[s,None])/99
    peers=torch.where(n[s,None]>1,(agg[s]-X)/(n[s,None]-1).clamp_min(1),base)
    rows=torch.stack([outside[y],base-outside[y],peers-base,X-peers],1)
    torch.testing.assert_close(rows.sum(1),X,rtol=0,atol=1e-12)
    return rows,outside,n[s]==1

def isolated():
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    reader=io.visual.VisualReadouts(ck);v=reader.visual
    h=v.ln_pre(v.class_embedding+v.positional_embedding[0]).view(1,1,-1)
    for b in reader.blocks:h=b(h)
    return normalize(v.ln_post(h[0])@v.proj,dim=1).double()[0]

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c);null=isolated()
    X=c['q'].cuda();Q=rm.embed(X,T[0],mu,False).contiguous();G=rm.embed(c['g'].cuda(),T[1],mu,False).contiguous()
    g=torch.as_tensor(r['g'],device='cuda',dtype=torch.long);s=torch.as_tensor(r['s'],device='cuda',dtype=torch.long);y=g[s]
    H,base,single=groups(X.double(),g,s);t=T[0].double();prior=.5*mu.double().log();bias=100*null@t.T
    def center(z):return normalize((z-(z@mu.double())[:,None])*mu.double().sqrt(),dim=1)
    corr=(center(base@t.T)*center(bias[None])).sum(1)
    Glog=G.log();assert Glog.isfinite().all();Glog.mul_(G);rows=[];err=[]
    for l in range(0,len(Q),64):
        a=slice(l,l+64);L=Q[a];K=L@G.T;idx,v=win.dominant(L,G,K)
        o=((1+K.cpu())*.5).topk(len(g),dim=1,sorted=True).indices.cuda()
        D=idx.masked_fill(2*v<=K,-1);P=g[o]==y[a,None]
        A=coefs(P,D.gather(1,o));A=torch.zeros_like(A).scatter(2,o[None].expand_as(A),A)
        mass=A.clamp_min(0).sum(2);gap=(A*K.double().log()).sum(2)
        # Integrate posterior over photos before evaluating any diagnostic word contrast.
        V=((A/K).float()@G).double()*L.double()
        top=L.new_zeros(len(L),len(mu),dtype=torch.double).scatter_add_(1,idx,A[1]);V=torch.cat([V,top[None]])
        obs=(V*L.double().log()).sum(2);coeff=100*(V@t);parts=(coeff[:,:,None]*H[a]).sum(-1)
        pr=V@prior;fixed=V@bias;res=obs-pr-parts.sum(2)
        photo=(A*((L@Glog.T)/K).double()).sum(2)
        phit=(A[1]*G.T.gather(0,idx).double().log()).sum(1)
        photo=torch.cat([photo,phit[None]]);gap=gap[[0,1,1]];mass=mass[[0,1,1]]
        values=torch.cat([torch.stack([mass,gap,obs,photo,gap-obs-photo,pr],2),parts,torch.stack([fixed,res,mass*single[a]],2)],2)
        assert values.isfinite().all()
        if l%1024==0:
            # Direct posterior on a small cross section, double for verification only.
            u=L[0].double();b=G[::157].double();raw=u*b;p=raw/raw.sum(1,keepdim=True)
            logsum=(p*(u.log()[None]+b.log())).sum(1)+torch.special.entr(p).sum(1)
            torch.testing.assert_close(logsum,raw.sum(1).log(),atol=1e-10,rtol=0)
            err.append(torch.stack([res.abs().max(),(logsum-K[0,::157].double().log()).abs().max()]))
            print(l,err[-1].tolist(),flush=True)
        rows.append(values)
    vals=torch.cat(rows,1);A=vals.new_zeros(3,25,13).index_add_(1,y,vals)
    ref=np.load(io.OUT/'role_winner_v2.npz')['a'];np.testing.assert_allclose(A[:2,:,0].cpu().numpy(),ref[:,[0,4]].T,atol=1e-8,rtol=0)
    print('max residual',vals[:,:,11].abs().max().item(),A.sum(1),flush=True)
    np.savez_compressed(io.OUT/'role_origin.npz',a=A.cpu().numpy(),corr=corr.cpu().numpy(),err=torch.stack(err).amax(0).cpu().numpy(),mx=vals[:,:,11].abs().max().item(),code=io.sha(__file__),win=io.sha(win.__file__),rm=io.sha(rm.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
