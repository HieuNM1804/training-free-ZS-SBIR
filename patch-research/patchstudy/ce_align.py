from ce_eval import *

def rankprob(s):
    # Null tail probability, midpoints avoid infinities.
    idx=s.argsort(1,descending=True);rank=t.empty_like(s);rank.scatter_(1,idx,t.arange(len(s.T),device=s.device,dtype=s.dtype).expand_as(s))
    return (rank+.5)/s.shape[1]

def evidence(f,s,m,perm):
    visual=(f-m.mu)@m.G.T
    u,v=rankprob(visual),rankprob(s)
    a,b=-u.log(),-v.log()
    both=a*b;avg=a+b
    for name,w in [('add',avg),('mul',both),('joint_tail',-t.maximum(u,v)),('shuffled',a*b[:,perm])]:
        yield name,m.H[w.topk(200,1).indices].mean(1)@m.H.T
    # for photo i, contribution from paired above-null deviations on the same distinct photo j. Remove diagonal.
    for name,w in [('paired',(a-1).relu()*(b-1).relu()),('independent',(a-1).relu()+(b-1).relu()),('negative',(a-1).relu()*(b[:,perm]-1).relu())]:
        yield name,(w@m.H)@m.H.T-w
    yield 'lexonly',((b-1).relu()@m.H)@m.H.T-(b-1).relu()
    yield 'direct',avg

@t.inference_mode()
def run(j):
 V,m,F,A,G,T,Q,B=load(j); L,Y=target(j);P=post(B,T);o={};mask=[];perm=t.randperm(len(G),device='cuda',generator=t.Generator(device='cuda').manual_seed(42))
 for i in range(0,len(F),128):
    b=slice(i,i+128);y=Y[b];f=F[b];s=post(Q[b],T)@P.T
    seed=((f-m.mu)@m.G.T).topk(200,1).indices
    mask.append((L[seed]==y[:,None]).sum(1).cpu()<100)
    for name,score in evidence(f,s,m,perm):o.setdefault(name,[]).append(metric(score,L,y,j).cpu())
 hard=t.cat(mask).numpy();d=evaluate(j,o,'align');out=results(d,hard)
 out.update(hard=int(hard.sum()),archive=digest(f'ce_apalign{j}.npz'));save('ce_align',j,out)
if __name__=='__main__':
 init()
 for j in '12':run(j)
 print('DONE')
