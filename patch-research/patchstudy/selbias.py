from selsupport import *
@t.inference_mode()
def run(j):
 v,G=inputs(j);mu=G.mean(0);X=G-mu;var=X.T@X/len(G);bg=G@mu;sd=((G@var)*G).sum(1).sqrt();q=mu/mu.norm();order=[];top=[]
 for b in v.split(128):
    s=b@G.T;z=(s[:,1:]-s[:,1:].mean(-1,True))/s[:,1:].std(-1,keepdim=True).clamp_min(1e-7)
    raw=s[:,0];f=b[:,0];proj=raw-(f@q)[:,None]*(q@G.T)[None];center=raw-bg
    # Regression removes only score variation predictable by the photo mean on this gallery.
    cov=bg-bg.mean();r=raw-((raw-raw.mean(1,True))@cov/(cov@cov))[:,None]*cov
    ctrl=t.stack([raw,center,proj,r,center/sd,raw/sd],1);ix=ctrl.topk(200,dim=2).indices;top.append(ix.cpu())
    vote=z.gather(2,ix.flatten(1)[:,None].expand(-1,12,-1)).view(len(b),12,len(ctrl[0]),200).mean(-1);order.append(vote.argmax(1).cpu()+1)
 ids=t.cat(top).numpy();choices=t.cat(order).numpy();a,p,y,gl=labels(j);out={};hit=(gl[ids]==y[:,None,None]);few=hit[:,0,:].sum(1)<100
 for i,n in enumerate(['raw','center','orth','regression','bgstandard','sd']):
    ix=choices[:,i];d=report(ix,a,p,y);d['purity']=hit[:,i,:].mean();d['few']=a[np.arange(len(y)),ix][few].mean();out[n]=d
 save('selbias',j,out)
init()
for j in '12':run(j)
print('DONE')
