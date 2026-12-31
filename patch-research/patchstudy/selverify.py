from selall import *
from selindex import Index
@t.inference_mode()
def run(j):
 V,G=loadall(j);m=Index(G);idx=[];stats=[]
 for b in V.split(128):
    x=b.cuda();f=x[:,0];p=x[:,1:];pick,u=m.choose(x);v=x[t.arange(len(x)),pick];seed=(u@m.H.T).topk(400,1).indices
    # Test two witnesses on the same gallery support. Keep the 200 images ranked highest by each.
    ref=m.H[seed];g=G[seed];r=t.arange(len(x),device='cuda')[:,None]
    seq=[u,ref.mean(1)]
    for w in [f,v,p.gather(1,(p*f[:,None]).sum(-1).argmax(1)[:,None,None].expand(-1,1,512)).squeeze(1)]:
        ix=(w[:,None]*g).sum(2).topk(200,1).indices
        seq.append(ref[r,ix].mean(1))
    seq.append(m.H[(v@G.T).topk(200,1).indices].mean(1))
    idx.append(t.stack(seq,1).cpu())
 U=t.cat(idx);_,_,y,gl=labels(j);L=t.tensor(gl,device='cuda');Y=t.tensor(y,device='cuda')
 for i in range(0,len(y),128):
    s=U[i:i+128].cuda()@m.H.T
    ranks=((s+1)*.5).argsort(dim=-1,descending=True,stable=True)[:,:,:len(G) if j=='1' else 200]
    hits=L[ranks].eq(Y[i:i+len(s),None,None]).float();cum=hits.cumsum(-1)
    stats.append(((hits*cum/t.arange(1,hits.shape[-1]+1,device='cuda')).sum(-1)*100/cum[:,:,-1].clamp_min(1)).cpu())
 a=t.cat(stats).numpy().astype(float);out={}
 for k,x in zip(['one','two','fp','selected','nearest','patch_expanded'],a.T):out[k]=[x.mean(),ci(x-a[:,0],y),ci(x-a[:,2],y)]
 save('selverify',j,out)
init()
for j in '12':run(j)
print('DONE')
