"""Fixed-score diagnostic of the conditional patch mean response, Ext1 only."""
from .radial import io,torch,np,freeze,normalize
from . import native_ties as nt,refine_measure as rm

def factor(z):
    length=z.norm(dim=-1,keepdim=True);prob=length/length.sum(1,keepdim=True)
    u=normalize(z,dim=2);mu=(prob*u).sum(1,keepdim=True)
    return (prob.sqrt()*(u-mu)).float(), normalize(mu[:,0],dim=-1).float()

def features(role):
    v,o,op,meta=freeze.cached(role);op={k:t.double() for k,t in op.items()}
    X=torch.empty((len(v),49,512),device='cuda');M=X.new_empty(len(v),512)
    for j in range(0,len(v),64):
        a=slice(j,j+64);V=v[a].cuda().double();A=o['attention'][a].cuda().double()
        z=freeze.linear((V*A[...,None]).transpose(1,2).flatten(2),op)
        X[a],M[a]=factor(z)
        if j==0:
            t=z.new_ones(512)/512**.5
            b=z.norm(dim=2).log();u=normalize(z,dim=2)
            def avg(e):return ((b+e*(u@t)).softmax(1)[...,None]*u).sum(1)
            direct=(avg(.0001)-avg(-.0001))/.0002
            torch.testing.assert_close((X[a].double().mT@(X[a].double()@t)[:,:,None])[:,:,0],direct,rtol=1e-5,atol=1e-8)
    print(role,len(X),flush=True)
    return X,M

def response(V,T):
    h=V.mT@(V@T)
    assert torch.isfinite(h).all() and h.norm(dim=1).min()>0
    return normalize(h,dim=1).permute(2,0,1).contiguous()

def source(W,Z,B,ids,ii,loc):
    # B is the mask that w contributes more than half for each query/photo.
    cnt=loc.bincount()[loc].double();weight=(loc[:,None]!=loc[None,:])/(9900*cnt[:,None]*cnt[None,:])
    assert abs(weight.sum()-1)<1e-10
    cover=B[:,loc]&B[:,loc].diag()[:,None];both=cover&cover.T&(W[:,None]==W[None,:])
    D=Z[:,:,loc]-Z.gather(2,loc[None,:,None].expand(len(Z),-1,-1))
    a=.5-.5*D.sign();b=a.mT
    def add(x,mask):return (x*(weight*mask)).sum((1,2))
    return torch.stack([add(a*0+1,cover),add(a,cover),add(a*0+1,both),add(a,both),add(a*b,both),add(a*(1-b)+b*(1-a),both)])

import cupy as cp
kernel=cp.RawKernel(r'''
extern "C" __global__ void losses(const float* x, const bool* pos, const bool* flag,
 int N,int B,const long long* ij,double* out){
 int l=blockIdx.x,q=ij[l*2],r=ij[l*2+1],tid=threadIdx.x;
 int a=q*N+r;
 int u=0,v=0,w=0,c=0;
 if(flag[a])for(int i=tid;i<r;i+=blockDim.x){
   int h=q*N+i;
   if(pos[h]||!flag[h])continue;
   c++;
   u+=(x[a]>x[h])+(x[a]>=x[h]);
   v+=(x[a+B*N]>x[h+B*N])+(x[a+B*N]>=x[h+B*N]);
   w+=(x[a+2*B*N]>x[h+2*B*N])+(x[a+2*B*N]>=x[h+2*B*N]);
 }
 for(int d=16;d>0;d/=2){
   c+=__shfl_down_sync(0xffffffff,c,d);u+=__shfl_down_sync(0xffffffff,u,d);
   v+=__shfl_down_sync(0xffffffff,v,d);w+=__shfl_down_sync(0xffffffff,w,d);
 }
 if(tid==0){double t=1./(r+1);out[4*l]=t*c;out[4*l+1]=.5*t*u;out[4*l+2]=.5*t*v;out[4*l+3]=.5*t*w;}
}''','losses')

def inversion(x,pos,flag,idx):
    B,N=pos.shape;P=pos.gather(1,idx);F=flag.gather(1,idx);X=x.gather(2,idx[None].expand(3,-1,-1))
    ij=P.nonzero().contiguous();out=X.new_empty((len(ij),4),dtype=torch.double)
    assert all(a.is_contiguous() for a in [X,P,F,ij,out]) and X.dtype==torch.float32
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        ptr=lambda a:np.uint64(a.data_ptr())
        kernel((len(ij),),(32,),(ptr(X),ptr(P),ptr(F),np.int32(N),np.int32(B),ptr(ij),ptr(out)))
    total=out.new_zeros(B,4).index_add_(0,ij[:,0],out)/P.sum(1)[:,None]
    i,j=ij.T;err=1-P.cumsum(1)[i,j].double()/(j+1)
    loss=out.new_zeros(B).index_add_(0,i,err)/P.sum(1)
    assert (total[:,0]<=loss+1e-10).all() and (total[:,1:]<=total[:,:1]+1e-10).all()
    return torch.cat([loss[:,None],total],1)

def probe(Q,G,T,mu):
    W=Q.argmax(1);words,rev=W.unique(return_inverse=True)
    rng=np.random.default_rng(42);perm=np.r_[rng.permutation(601),601+rng.permutation(len(mu)-601)]
    J=torch.stack([words,torch.tensor(perm,device='cuda')[words]],1)
    print('words',len(J),flush=True)
    def centered(k):return (T[k,J]-mu@T[k]).flatten(0,1).T.contiguous()
    tq=centered(0);tg=centered(1)
    A,M=features('sketch');D=[]
    for j in range(0,len(Q),128):
        a=slice(j,j+128);X=A[a];t=tq.T.reshape(-1,2,512)[rev[a]].mT
        D.append(normalize(X.mT@(X@t),dim=1).mT.contiguous())
    D=torch.cat(D);del A
    B,N=features('photo');probes=B.new_empty(3,len(Q),len(G))
    probes[2]=M@N.T
    for j in range(0,len(J),32):
        z=tg[:,2*j:2*(j+32)];I=((rev>=j)&(rev<j+32)).nonzero().flatten()
        sel=2*(rev[I]-j)[:,None]+torch.arange(2,device=I.device)
        for l in range(0,len(B),512):
            a=slice(l,l+512);Y=response(B[a],z)
            assert Y.shape==(z.size(1),len(B[a]),512)
            if j==0 and (l==0 or l+512>=len(B)):
                test=normalize((B[l].double().T@(B[l].double()@z.double())).T,dim=1)
                torch.testing.assert_close(Y[:,0].double(),test,atol=2e-6,rtol=1e-4)
            for ix in torch.arange(len(I),device=I.device).split(32):
                G0=Y[sel[ix]]
                K=(G0@D[I[ix],:,:,None]).squeeze(-1)
                probes[:2,I[ix],a]=K.transpose(0,1)
    for i in (0,1,len(Q)-1):
        for l in (0,511,512,len(G)-1):
            ref=normalize((B[l].double().T@(B[l].double()@tg.T.reshape(-1,2,512)[rev[i]].double().T)).T,dim=1)
            torch.testing.assert_close(probes[:2,i,l].double(),(D[i].double()*ref).sum(1),atol=3e-6,rtol=1e-4)
    del B,Y,G0
    for chunk in probes.split(128,dim=1):assert chunk.isfinite().all()
    return W,probes

def boundary(K,y,P,F,order):
    h=y.gather(1,order);rank=torch.arange(h.size(1),device=h.device).expand_as(h)
    i,j=h.nonzero(as_tuple=True)
    l=torch.where(h,-1,rank).cummax(1).values[i,j]
    r=torch.where(h,h.size(1),rank).flip(1).cummin(1).values.flip(1)[i,j]
    valid=(l>=0)&(r<h.size(1));a=order[i,l.clamp_min(0)];c=order[i,r.clamp_max(h.size(1)-1)];b=order[i,j]
    valid&=(K[i,a]>K[i,b])&(K[i,b]>K[i,c])&F[i,a]&F[i,b]&F[i,c]
    score=.5+.25*((P[:,i,b]-P[:,i,a]).sign()+(P[:,i,b]-P[:,i,c]).sign())
    m=valid.double();loss=1-h.cumsum(1)[i,j].double()/(j+1)
    rows=torch.stack([m,loss*m,*[m*t for t in score]],1)
    w=rows.new_zeros(len(h),5).index_add_(0,i,rows)
    return torch.cat([w[:,:1].gt(0),w[:,1:2]/h.sum(1,keepdim=True),w[:,2:]/w[:,:1].clamp_min(1)],1)

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    Q=rm.embed(c['q'].cuda(),T[0],mu,False);G=rm.embed(c['g'].cuda(),T[1],mu,False)
    W,P=probe(Q,G,T,mu)
    g=torch.as_tensor(r['g'],device='cuda',dtype=torch.long);s=torch.as_tensor(r['s'],device='cuda',dtype=torch.long)
    y=g[s];src=s.unique();rows=[];mask=[];small=[]
    for j in range(0,len(Q),64):
        a=slice(j,j+64);K=Q[a]@G.T;Y=y[a,None]==g[None,:]
        F=2*Q[a].gather(1,W[a,None])*G.T[W[a]]>K;mask.append(F)
        order=((1+K.cpu())*.5).topk(len(g),dim=1,sorted=True).indices.cuda()
        inv=inversion(P[:,a],Y,F,order)
        b=boundary(K,Y,P[:,a],F,K.argsort(1,descending=True))
        rows.append(torch.cat([inv,b],1))
        if j==0:
            for i in range(4):
                idx=order[i];o=idx[Y[i,idx]&F[i,idx]];z=idx[~Y[i,idx]&F[i,idx]];R=idx.argsort()
                cost=(R[z][None,:]<R[o][:,None]).double()/(R[o][:,None]+1)/Y[i].sum()
                vals=.5+.5*(P[:,i,o,None]-P[:,i,z][:,None,:]).sign()
                torch.testing.assert_close(inv[i],torch.stack([inv[i,0],cost.sum(),*(cost*vals).sum((1,2))]),rtol=0,atol=1e-9)
    H=torch.cat(mask);v=torch.cat(rows);A=v.new_zeros(25,10).index_add_(0,y,v)
    for k in range(25):
        ii=torch.where(y==k)[0];jj=src[g[src]==k];loc=torch.searchsorted(jj,s[ii]);small.append(source(W[ii],P[:,ii[:,None],jj[None,:]],H[ii[:,None],jj[None,:]],jj,ii,loc))
    X=torch.stack(small);print(A.sum(0),X.mean(0),flush=True)
    np.savez_compressed(io.OUT/'role_tilt.npz',x=X.cpu().numpy(),a=A.cpu().numpy(),words=len(W.unique()),code=io.sha(__file__),rm=io.sha(rm.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
