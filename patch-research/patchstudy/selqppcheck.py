"""Paired error audit. Separate selection and scoring galleries by photo index."""
from selall import *
from selindex import Index
@t.inference_mode()
def run(j):
 V,G=loadall(j);perm=np.random.default_rng(42).permutation(len(G));A,B=np.array_split(perm,2);full=np.arange(len(G));o={}
 for key,src,dst,k in [('full',full,full,200),('AtoB',A,np.sort(B),100),('BtoA',B,np.sort(A),100)]:
    m=Index(G[src]);scores=[];ids=[]
    if key!='full':assert not np.intersect1d(src,dst).size
    for b in V.split(96):
        x=b.cuda();f=x[:,0];chosen,_=m.choose(x,k);q=t.arange(len(x),device=x.device)
        near=(x[:,1:]*x[:,:1]).sum(2).argsort(dim=1,descending=True,stable=True)[:,:12]+1
        s=x[q[:,None],near]@m.G.T
        self_score=(s.topk(2*k,2).values.mean(2)-s.mean(2))/s.std(2)
        other=near[q,self_score.argmax(1)];ids.append(chosen.cpu())
        scores.append((t.stack([f,x[q,chosen],x[q,other]],1)@G[dst].T).cpu())
    _,_,y,gl=labels(j);L=t.tensor(gl[dst],device='cuda');Y=t.tensor(y,device='cuda');ap=[]
    for i,b in enumerate(scores):
        ix=((b.cuda()+1)*.5).argsort(dim=-1,descending=True,stable=True)[:,:,:len(dst) if j=='1' else 200]
        hit=L[ix].eq(Y[96*i:96*i+len(b),None,None]).float();cnt=hit.cumsum(2)
        ap.append(((hit*cnt/t.arange(1,hit.shape[2]+1,device='cuda')).sum(2)*100/cnt[:,:,-1].clamp_min(1)).cpu())
    f,p,s=t.cat(ap).numpy().astype(float).T
    r=dict(map=[f.mean(),p.mean(),s.mean()],delta=ci(p-s,y),picked=hashlib.sha256(t.cat(ids).numpy().tobytes()).hexdigest())
    for cut in [5,10,20]:
        a=(p<=f-cut);b=(s<=f-cut);r[str(cut)]=[int(a.sum()),int(b.sum()),int((b&~a).sum()),int((a&~b).sum()),ci(100.*b-100.*a,y)]
    o[key]=r
 save('selqppcheck',j,o)
init()
for j in '12':run(j)
print('DONE')
