from selsupport import *
from tf_sbir import metrics
@t.inference_mode()
def run(j):
 v,G=inputs(j);mu=G.mean(0);H=t.nn.functional.normalize(G-mu,dim=1);index=[];seeds=[];targets=[]
 for b in v.split(128):
    f=b[:,0]-mu;first=(f@G.T).topk(200,1).indices;u=H[first].mean(1);s=u@H.T
    s0=s.clone();s0.scatter_(1,first,-t.inf)
    target=t.stack([s.topk(200,1).indices,s0.topk(200,1).indices,first],1)
    z=b[:,1:]@G.T;z=(z-z.mean(2,True))/z.std(2,keepdim=True)
    a=z.gather(2,target.flatten(1)[:,None].expand(-1,12,-1)).view(len(b),12,3,200).mean(3)
    index.append(a.argmax(1).cpu()+1);targets.append(target.cpu());seeds.append(t.nn.functional.normalize(u,dim=1).cpu())
 ix=t.cat(index).numpy();idx=t.cat(targets).numpy();U=t.cat(seeds).cuda()
 a,p,y,gl=labels(j);q=np.arange(len(y));hit=gl[idx]==y[:,None,None];out={}
 for i,k in enumerate(['all','disjoint','first']):
    r=report(ix[:,i],a,p,y);r['purity']=hit[:,i].mean();r['vs_all']=ci(a[q,ix[:,i]]-a[q,ix[:,0]],y);out[k]=r
 for k,M in [('expanded',H),('expanded_raw',G)]:
    x=(U@M.T).cpu();kd=t.cat(list(metrics.metric_batches(zip(x,t.from_numpy(y)),t.from_numpy(gl),0 if j=='1' else 200,100 if j=='1' else 200,3))).numpy()*100
    out[k]=[float(kd[:,0].mean()),float(kd[:,1].mean()),ci(kd[:,0]-a[q,ix[:,0]],y)]
 save('selout',j,out)
init()
for j in '12':run(j)
print('DONE')
