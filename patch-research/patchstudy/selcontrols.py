from selall import *
from selindex import Index
@t.inference_mode()
def test(j):
    V,G=loadall(j); m=Index(G); seq=[]; h=t.Generator(device='cuda').manual_seed(42)
    for v in V.split(128):
        x=v.cuda();f=x[:,0];p=x[:,1:];choice,u=m.choose(x)
        near=(p*f[:,None]).sum(-1).argsort(dim=1,descending=True,stable=True)[:,:12]
        sd=((p@m.cov)*p).sum(-1).sqrt(); ref=(u@m.H.T).topk(400,1).indices
        ctr=m.X[ref].mean(1);noise=t.randint(len(G),(len(x),400),device='cuda',generator=h)
        dot=(p*ctr[:,None]).sum(2)
        candidates=[(p*u[:,None]).sum(2),dot,dot/sd,(p*m.X[noise].mean(1)[:,None]).sum(2)/sd,(p*G[ref].mean(1)[:,None]).sum(2), (p*ctr[:,None]).sum(2)/sd-(p*f[:,None]).sum(2)*(f*ctr).sum(1,True)/sd]
        r=t.stack(candidates,2).gather(1,near[:,:,None].expand(-1,-1,len(candidates))).argmax(1)
        ix=near.gather(1,r)+1;assert t.equal(ix[:,2],choice);seq.append(ix.cpu())
    ix=t.cat(seq).numpy();z=np.load('pair47_'+j+'.npz');a=z['ap'].astype(float);y=z['y'];out={};q=np.arange(len(a))
    for label,r in zip(['cos_expansion','no_scale','main','random','raw','residual_only'],ix.T):
        ap=a[q,r];out[label]=[ap.mean(),ci(a[q,ix[:,2]]-ap,y),float((ix[:,2]==r).mean())]
    save('selcontrols',j,out)
init()
for j in '12':test(j)
print('DONE')
