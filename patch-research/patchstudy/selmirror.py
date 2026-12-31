from selall import *
from selindex import Index
@t.inference_mode()
def run(j):
    V,G=loadall(j);m=Index(G);rows=[];picks=[];err=0.
    for batch in V.split(96):
        x=batch.cuda();f=x[:,:1];p=x[:,1:];cos=(p*f).sum(-1,True)
        rev=2*cos*f-p
        err=max(err,float((p@p.transpose(1,2)-rev@rev.transpose(1,2)).abs().max()))
        b=t.arange(len(x),device=x.device);ix,u=m.choose(x);v=x[b,ix]
        near=cos.squeeze(2).argsort(dim=1,descending=True,stable=True)[:,:12]
        ref=(u@m.H.T).topk(400,1).indices
        alt=(rev*m.X[ref].mean(1)[:,None]).sum(-1)/((rev@m.cov)*rev).sum(-1).sqrt()
        flip=near.gather(1,alt.gather(1,near).argmax(1,True))[:,0]
        rows.append(t.stack([f[:,0],v,rev[b,flip],rev[b,ix-1]],1).cpu());picks.append(ix.cpu())
    assert err<1e-5
    vec=t.cat(rows);_,_,y,gl=labels(j);Y=t.tensor(y,device='cuda');L=t.tensor(gl,device='cuda');a=[]
    for i in range(0,len(y),128):
        s=vec[i:i+128].cuda()@G.T
        ids=((s+1)*.5).argsort(dim=-1,descending=True,stable=True)[:,:,:len(G) if j=='1' else 200]
        hit=L[ids].eq(Y[i:i+len(s),None,None]).float();cnt=hit.cumsum(-1)
        a.append(((hit*cnt/t.arange(1,hit.shape[2]+1,device='cuda')).sum(-1)*100/cnt[:,:,-1].clamp_min(1)).cpu())
    f,p,r,s=t.cat(a).numpy().astype(float).T
    save('selmirror',j,dict(fp=f.mean(),patch=p.mean(),reselect=r.mean(),fixed=s.mean(),vs_reselect=ci(p-r,y),vs_fixed=ci(p-s,y),gram_err=err,picked=hashlib.sha256(t.cat(picks).numpy().tobytes()).hexdigest()))
init()
for j in '12':run(j)
print('DONE')
