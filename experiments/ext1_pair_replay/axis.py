"""Diagnostic projections across a frozen sketch path, no retrieval intervention."""
import numpy as np, torch
from experiments.ext1_visual_error_audit import trajectory as tr,capture as io

@torch.inference_mode()
def run():
    io.setup();Q,qs=tr.read('sketch','patch');G,gs=tr.read('photo','patch')
    q=Q.double().cuda();g=G[-1].double().cuda();_,labels,src=io.labels();labels=labels.numpy();src=src.numpy();y=labels[src]
    classes=range(25);rng=np.random.default_rng(42);rp=np.random.default_rng(43)
    delta=torch.stack([q[:,y==k].mean(1)-g[labels==k].mean(0) for k in classes])
    data=np.zeros((len(y),2,2,23,2));test=np.zeros((25,2,23,3))
    for k in classes:
        cls=rng.permutation(np.delete(np.arange(25),k));P=np.array_split(rp.permutation(np.flatnonzero(labels==k)),2)
        ii=np.flatnonzero(y==k);z=q[:,ii];photo=g[labels==k];directions=[]
        for b,c in enumerate(np.split(cls,2)):
            d=delta[c].mean(0);d=d/d.norm(dim=-1,keepdim=True);directions.append(d)
            m=(z*d[:,None]).sum(-1);s=(photo@d.T).T.contiguous().sort(1).values
            test[k,b,:,0]=(torch.searchsorted(s,m).double().mean(1)/len(photo)).cpu()
            test[k,b,:,1]=(m.mean(1)-s.mean(1)).cpu()
            neg=g[np.isin(labels,c)].mean(0)
            for a,pp in enumerate(P):
                same=torch.as_tensor(np.isin(src[ii],pp),device=g.device)[:,None]
                v=(g[pp].sum(0)-same.double()*g[src[ii]])/(len(pp)-same.long())-neg
                data[ii,a,b,:,0]=(z*v[None]).sum(-1).T.cpu()
                data[ii,a,b,:,1]=(m*(v@d.T).T).T.cpu()
        test[k,:,:,2]=(directions[0]*directions[1]).sum(1).cpu()
    saved=np.load(io.OUT/'disjoint.npz')['values']
    error=abs(saved[...,1]-saved[...,2]-data[...,22,0]).max()
    assert error<1e-6 and np.isfinite(test).all()
    np.savez_compressed(io.OUT/'axis.npz',values=data,domain=test,err=error,sketch=qs['sha256'],photo=gs['sha256'],code=io.sha(__file__))
    print('checked',error,test.mean((0,1))[-1],flush=True)

if __name__=='__main__':run()
