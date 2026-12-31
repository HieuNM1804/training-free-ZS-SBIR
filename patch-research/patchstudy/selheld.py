from selall import *
from selindex import Index

@t.inference_mode()
def run(j):
 V,G=loadall(j);m=Index(G);choices=[];ref=[];rank=[]
 for b in V.split(128):
    x=b.cuda();f=x[:,0];p=x[:,1:];pick,u=m.choose(x);v=x[t.arange(len(x)),pick]
    near=(p*f[:,None]).sum(-1).argsort(dim=1,descending=True,stable=True)[:,:12]
    cand=near.gather(1,((p*u[:,None]).sum(2)).gather(1,near).argmax(1,True))[:,0]+1
    seed=((f-m.mu)@G.T).topk(200,1).indices;pool=(u@m.H.T).topk(400,1).indices
    choices.append(t.stack([pick,cand],1).cpu());ref.append(t.cat([seed,pool],1).cpu())
    scores=t.stack([f@G.T,v@G.T,u@m.H.T],1)
    scores.scatter_(2,t.cat([seed,pool],1)[:,None].expand(-1,3,-1),-t.inf)
    rank.append(scores.topk(200,2).indices.cpu())
 ix=t.cat(choices).numpy();idx=t.cat(ref).numpy();r=t.cat(rank).numpy()
 _,_,y,gl=labels(j);z=np.load('pair47_'+j+'.npz');a=z['ap'].astype(float);q=np.arange(len(a));new=a[q,ix[:,0]];d=new-a[:,0]
 hit=gl[r]==y[:,None,None];pr=100*hit.mean(2);pur=(gl[idx[:,:200]]==y[:,None]).mean(1)
 out=dict(remaining_p200=pr.mean(0).tolist(),vs_fp=ci(pr[:,1]-pr[:,0],y),vs_exp=ci(pr[:,1]-pr[:,2],y),top3=float(np.clip((3-(a[:,1:]>new[:,None]).sum(1))/(a[:,1:]==new[:,None]).sum(1),0,1).mean()),won=int(sum(d>0)),lost=int(sum(d<0)))
 for k,s in [('minority',pur<.5),('majority',pur>=.5)]:
    out[k]=[int(sum(s)),a[s,0].mean(),new[s].mean(),d[s].mean(),int(sum(d[s]<=-10))]
 save('selheld',j,out)
init()
for j in '12':run(j)
print('DONE')
