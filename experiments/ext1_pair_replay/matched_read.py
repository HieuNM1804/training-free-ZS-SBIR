from .tied_exact import solver,io,freeze,torch,np,cp,nnls,normalize,ranks,score
@torch.inference_mode()
def run():
    io.setup();v,o,op,meta=freeze.cached('sketch');P=freeze.source('photo')[0]['visual'].cuda().double()
    _,gl,src=io.labels();Y=gl[src];lab=gl.int().cuda();rng=np.random.default_rng(42)
    ix=torch.full((25,800),-1,device='cuda',dtype=torch.int32)
    donor=np.zeros((len(P),2),np.int64);rows=[];err=0.
    for k in range(25):
        ids=np.flatnonzero(gl.numpy()==k);ix[k,:len(ids)]=torch.tensor(ids,device='cuda')
        donor[ids,0]=ids[(np.arange(len(ids))+rng.integers(1,len(ids),len(ids)))%len(ids)]
        donor[ids,1]=rng.choice(np.flatnonzero(gl.numpy()!=k),len(ids))
    chosen=torch.from_numpy(donor)[src]
    fallback=0;paths=io.paths()
    for l in range(0,len(v),64):
        sl=slice(l,l+64);a=o['attention'][sl].cuda();b=a.mean(1);B=len(a);N=len(P)
        m=freeze.linear((v[sl].cuda()*a[...,None]).transpose(1,2).flatten(2),op).double()
        idx=b.argsort(dim=1,descending=True,stable=True)
        R=normalize((m/b.double()[...,None]).gather(1,idx[:,:,None].expand_as(m)).cumsum(1),dim=-1)
        G=(R@R.mT).contiguous();S=(R.flatten(0,1)@P.T).view(B,49,N).contiguous()
        out=S.new_empty(B,N);coef=S.new_zeros(B,N,49)
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            solver(((N+127)//128,B),(128,),tuple(cp.asarray(x) for x in (G,S,out,coef))+(np.int32(N),))
        for i,j in (out==-2).nonzero().tolist():
            fallback+=1;A=R[i].cpu().numpy().T.copy();t=P[j].cpu().numpy();w,_=nnls(A,t,maxiter=1000)
            if not w.any():w[(A.T@t).argmax()]=1.
            coef[i,j]=torch.from_numpy(w/np.linalg.norm(A@w)).cuda();out[i,j]=coef[i,j]@S[i,:,j]
        err=max(err,(out-(coef*S.mT).sum(2)).abs().max().item(),((coef@G*coef).sum(2)-1).abs().max().item())
        assert err<1e-7 and coef.min()>=0
        y=Y[sl];F=o['visual'][sl].cuda()@P.float().T;M=out.float();hit=lab[None]==y.cuda()[:,None]
        rf=ranks(F);rm=ranks(M);z=torch.arange(B,device='cuda');h=chosen[sl,0].cuda();i=src[sl].cuda();gain=M-F
        dist=torch.maximum((F-F[z,h,None]).abs(),(gain-gain[z,h,None]).abs()).masked_fill(hit,torch.inf)
        g=dist.argmin(1);jf=rf.masked_fill(hit,20000).argmin(1);jm=rm.masked_fill(hit,20000).argmin(1)
        j=torch.where(rf[z,i]>rf[z,jf],jf,jm)
        C=S[z,:,i]-S[z,:,j];best=C.max(1).values;own=(C*coef[z,i]).sum(1)
        def common(k):return (coef[z,k,None,:]@S).squeeze(1).float()
        def ap(Q):return score.evaluate.batched_metrics(Q.cpu(),y,gl,0,100)[:,0].cuda()
        def forced(Q):
            rank=ranks(Q);r=rank+(rank<rank[z,g,None]).int()-(rank>rank[z,h,None]).int()
            r[z,g]=1;r[z,h]=17100
            pick=hit.gather(1,r.argsort(1));prec=pick.cumsum(1)/torch.arange(1,N+1,device='cuda',dtype=torch.float64)
            return (prec*pick).sum(1)/pick.sum(1)
        U=common(h);V=common(g)
        values=[i,h,g,j,jf,jm,rf[z,i],rf[z,j],rm[z,i],rm[z,j],F[z,i],F[z,j],M[z,i],M[z,j],best,own,F[z,h],F[z,g],gain[z,h],gain[z,g],ap(F),ap(M),ap(U),ap(V),forced(F),forced(U),forced(V),ranks(U)[z,i],ranks(U)[z,j],(coef[z,h]*C).sum(1)]
        rows.append(torch.column_stack([t.double() for t in values]).cpu())
        if l%2048==0:print('matched',l,err,fallback,flush=True)
    np.savez_compressed(io.OUT/'matched_read.npz',x=torch.cat(rows).numpy(),q=paths[0],p=paths[1],err=err,code=io.sha(__file__),cache=meta['sha256'],gpu=torch.cuda.get_device_name(),evaluator=io.sha(score.evaluate.__file__))
if __name__=='__main__':run()