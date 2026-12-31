"""Compare neighbors in expansion ranking on held-out photos. No label enters Index."""
from selall import *
from selindex import Index
@t.inference_mode()
def run(j):
    V,G=loadall(j);perm=np.random.default_rng(42).permutation(len(G));A,B=np.array_split(perm,2);traces=[]
    for src,dst in [(A,B),(B,A)]:
        assert not np.intersect1d(src,dst).size
        m=Index(G[src]);gallery=G[np.sort(dst)];H=t.nn.functional.normalize(gallery-m.mu,dim=1)
        scores=[];pairs=[]
        for b in V.split(128):
            x=b.cuda();f=x[:,0];k,u=m.choose(x,100);p=x[t.arange(len(b)),k];r=(u@H.T).topk(200,1).indices
            ix=r.reshape(len(b),100,2);pairs.append(t.tensor(np.sort(dst),device='cuda')[ix].cpu())
            val=t.stack([f@gallery.T,p@gallery.T],1).gather(2,r[:,None].expand(-1,2,-1)).view(len(b),2,100,2)
            scores.append((val[:,:,:,0]-val[:,:,:,1]).sign().cpu())
        traces.append((t.cat(pairs).numpy(),t.cat(scores).numpy()))
    _,_,y,gl=labels(j);ix=np.concatenate([v[0] for v in traces],1);s=np.concatenate([v[1] for v in traces],2)
    hit=(gl[ix]==y[:,None,None]).astype(int);gt=hit[:,:,0]-hit[:,:,1];keep=gt!=0;N=keep.sum(1);m=N>0
    def acc(d):return ((.5+.5*d*gt)*keep).sum(1)[m]/N[m]
    fp,pt,qe=acc(s[:,0]),acc(s[:,1]),acc(1)
    out=dict(queries=int(m.sum()),pairs=int(N.sum()),expansion=qe.mean(),fp=fp.mean(),patch=pt.mean(),vs_fp=ci(100*(pt-fp),y[m]),vs_expansion=ci(100*(pt-qe),y[m]))
    save('seladjacent',j,out)
init()
for j in '12':run(j)
print('DONE')
