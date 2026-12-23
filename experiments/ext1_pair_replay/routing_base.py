"""Labeled pair diagnostic only, no deployment representation or retrieval rank."""
from .head_pairs import io,freeze,torch,np
from experiments.ext1_visual_error_audit.mvp import score

@torch.inference_mode()
def run():
 io.setup();q,p=[freeze.source(r)[0]['visual'].cuda() for r in ['sketch','photo']]
 _,g,src=io.labels();G=g.long().cuda();I=src.cuda();Y=G[I];res=[]
 C=torch.stack([q[Y==l].double().mean(0) for l in range(25)])@p.double().T
 N=len(G);idx=torch.arange(N,device='cuda');L=torch.bincount(G);M=int(L.max())
 cols=idx.expand(25,-1).masked_fill(G[None,:]!=torch.arange(25,device='cuda')[:,None],N).topk(M,1,largest=False).values
 for start in range(0,len(q),64):
    sl=slice(start,start+64);k=Y[sl];B=len(k);row=torch.arange(B,device='cuda');t=I[sl];m=G[None,:]==k[:,None]
    s=q[sl]@p.T;o=((s.cpu()+1)*.5).clamp(min=torch.finfo(s.dtype).eps,max=1.).topk(N,1,sorted=True).indices.cuda()
    R=torch.empty_like(o).scatter_(1,o,idx.expand_as(o)+1);U=m.gather(1,o).long().cumsum(1).gather(1,R-1)
    A=C.sum(0)-C[k];V=s.double()-A/24
    win=(((V<V[row,t,None])+.5*(V==V[row,t,None]))*m).sum(1)-.5
    pieces=[];D=s.double()-(A-C[G,idx])/23
    for j in range(0,M,32):
        i=cols[k,j:j+32];valid=i<N;i=i.clamp_max(N-1)
        a=s.gather(1,i)[:,None,:].double()-(A.gather(1,i)[:,None,:]-C[:,i].permute(1,0,2))/23
        dv=a[:,G,:]-D[:,:,None];r=R.gather(1,i);u=U.gather(1,i);b=r-u
        lost=R[:,:,None]<r[:,None,:];neg=~m[:,:,None]
        fix=(((dv>0)&lost&neg).sum(1)+.5*((dv==0)&lost&neg).sum(1)).double()
        harm=(((dv<0)&~lost&neg).sum(1)+.5*((dv==0)&~lost&neg).sum(1)).double()
        assert (fix[valid]<=b[valid]).all();v=u.double()/r;w=v/(r-fix+harm)
        pieces.append(torch.stack([v,fix*w,harm*w,u/(r-fix+harm)],-1)*valid[:,:,None])
    x=torch.cat(pieces,1).sum(1)/L[k,None]
    torch.testing.assert_close(x[:,0]+x[:,1]-x[:,2],x[:,3],rtol=1e-12,atol=1e-12)
    wr=(L[k]-U[row,t]).double()/(L[k]-1)
    res.append(torch.column_stack([x,wr,win/(L[k]-1)]).cpu())
    if start%4096==0:print(start,flush=True)
 np.savez_compressed(io.OUT/'routing_base.npz',x=torch.cat(res).numpy(),code=io.sha(__file__),gpu=torch.cuda.get_device_name(),evaluator=io.sha(score.evaluate.__file__))
if __name__=='__main__':run()
