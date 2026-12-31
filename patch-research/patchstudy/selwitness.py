from selsupport import *
@t.inference_mode()
def run(j):
 v,G=inputs(j);mu=G.mean(0);X=G-mu;H=t.nn.functional.normalize(X,dim=1);K=(H@H.T);K.fill_diagonal_(-1);nn=K.topk(50,1).indices;del K
 # Which reference removes reliance on the patch's own scalar evidence?
 L=H[nn].mean(1);L=t.nn.functional.normalize(L,dim=1)
 cols=[];pur=[];samples=[]
 for b in v.split(96):
    s=b@G.T;z=(s[:,1:]-s[:,1:].mean(-1,True))/s[:,1:].std(-1,keepdim=True)
    f=b[:,0]-mu;resp=f@G.T;ind=resp.topk(200,1).indices
    a=H[ind].mean(1);orth=a-((a*f).sum(1)/(f*f).sum(1))[:,None]*f
    # Original, length correction, leave-one-out photo representation, consensus, perpendicular evidence.
    W=t.stack([resp,f@H.T,f@L.T,a@H.T,orth@H.T],1);idx=W.topk(200,2).indices
    ix=idx.flatten(1);win=z.gather(2,ix[:,None].expand(-1,12,-1)).view(len(b),12,-1,200).mean(3)
    cols.append(win.argmax(1).cpu()+1);pur.append(idx.cpu());samples.append(resp.cpu())
 ix=t.cat(cols).numpy();ids=t.cat(pur).numpy();a,p,y,gl=labels(j);out={};q=np.arange(len(y))
 hit=gl[ids]==y[:,None,None];few=hit[:,0].sum(1)<100
 for i,n in enumerate(['center','length','loo50','centroid','orth']):
    d=report(ix[:,i],a,p,y);d['purity']=hit[:,i].mean();d['few']=a[q,ix[:,i]][few].mean();out[n]=d
 from tf_sbir import metrics
 for n,x in [('fp_center',t.cat(samples))]:
    kd=t.cat(list(metrics.metric_batches(zip(x,t.from_numpy(y)),t.from_numpy(gl),0 if j=='1' else 200,100 if j=='1' else 200,3))).numpy()*100
    out[n]=[float(kd[:,0].mean()),float(kd[:,1].mean()),ci(kd[:,0]-a[:,0],y)]
 save('selwitness',j,out)
init()
for j in '12':run(j)
print('DONE')
