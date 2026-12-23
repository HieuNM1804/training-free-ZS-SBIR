"""Ext-1 readouts across ranking depths. Features independent of labels and gallery."""
from . import radial as r
from .radial import torch,np,metric,io

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);ij=torch.triu_indices(512,512,device='cuda');scale=(1+(ij[0]!=ij[1]).double()).sqrt()
    _,g,s=io.labels();y=g[s];assert (len(y),len(g))==(14179,17100)
    bank=torch.empty((len(g),len(scale)),dtype=torch.float32,device='cuda');sums=[];err=0.
    for k in 'GCR':
        for l,_,z,photo in r.extract('photo',ij,scale,k):bank[l:l+len(z)]=z
        assert l+len(z)==len(g)
        rows=[]
        for l,_,q,sketch in r.extract('sketch',ij,scale,k):
            v=(q@bank.T).cpu();assert torch.isfinite(v).all();labels=y[l:l+len(q)];both=[]
            for mk,pk in [(0,100),(200,200)]:
                a=metric.evaluate.batched_metrics(v,labels,g,mk,pk)
                ref=metric.metrics.evaluate_batch([(v[-1],labels[-1])],g,mk,pk)
                err=max(err,float((a[-1]-ref[0]).abs().max()));assert err<1e-6
                both.append(a)
            rows.append(torch.cat(both,1))
        u=torch.cat(rows).double();assert len(u)==len(y)
        sums.append(torch.stack([u[y==j].sum(0) for j in range(25)]).numpy())
        print(k,u.mean(0).tolist(),err,flush=True)
    np.savez_compressed(io.OUT/'role_visualdepth.npz',sums=sums,n=y.long().bincount().numpy(),err=err,photo=photo,sketch=sketch,
        code=io.sha(__file__),rad=io.sha(r.__file__),ev=io.sha(metric.evaluate.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
