"""Gallery-matched rotation controls that keep f and the within-sketch Gram matrix."""
from selall import *
from selindex import Index

@t.inference_mode()
def run(j):
    V,G=loadall(j);m=Index(G);rows=[];err=0.;seeds=[42,43,44]
    rotations=[]
    for seed in seeds:
        gen=t.Generator().manual_seed(seed)
        Q,R=t.linalg.qr(t.randn(512,512,generator=gen,dtype=t.float64))
        rotations.append((Q*R.diag().sign()).float().cuda())
    for batch in V.split(96):
        x=batch.cuda();f=x[:,:1];p=x[:,1:];idx,u=m.choose(x);q=t.arange(len(x),device=x.device)
        near=(p*f).sum(2).argsort(dim=1,descending=True,stable=True)[:,:12]
        ref=m.X[(u@m.H.T).topk(400,1).indices].mean(1)[:,None];vec=[f[:,0],x[q,idx]]
        for Q in rotations:
            z=x@Q;w=t.nn.functional.normalize(z[:,:1]-f,dim=2);r=z-2*(z*w).sum(-1,True)*w
            err=max(err,float((x@x.transpose(1,2)-r@r.transpose(1,2)).abs().max()),float((r[:,:1]-f).abs().max()))
            c=r[:,1:];zscore=(c*ref).sum(2)/((c@m.cov)*c).sum(2).sqrt()
            k=near.gather(1,zscore.gather(1,near).argmax(1,True))[:,0]
            vec.append(c[q,k])
        rows.append(t.stack(vec,1).cpu())
    assert err<1e-5
    vec=t.cat(rows);_,_,y,gl=labels(j);Y=t.tensor(y,device='cuda');L=t.tensor(gl,device='cuda');a=[]
    for i in range(0,len(y),128):
        s=vec[i:i+128].cuda()@G.T
        ids=((s+1)*.5).argsort(dim=-1,descending=True,stable=True)[:,:,:len(G) if j=='1' else 200]
        hit=L[ids].eq(Y[i:i+len(s),None,None]).float();cnt=hit.cumsum(-1)
        a.append(((hit*cnt/t.arange(1,hit.shape[2]+1,device='cuda')).sum(-1)*100/cnt[:,:,-1].clamp_min(1)).cpu())
    vals=t.cat(a).numpy().astype(float);real=vals[:,1];ctrl=vals[:,2:]
    save('selrotate',j,dict(seeds=seeds,fp=vals[:,0].mean(),patch=real.mean(),controls=ctrl.mean(0).tolist(),delta=ci(real-ctrl.mean(1),y),gram_and_fp_error=err))
init()
for j in '12':run(j)
print('DONE')
