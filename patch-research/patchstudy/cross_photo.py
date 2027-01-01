"""Test a single cross-view confirmation rule, plus controls using the same sources."""
from pair_contrast import inputs
from shape_test import bank,centered
from cond_grade import measure,interval
from selcore import init,save
from gallery import paths
import torch as t
import numpy as np


def standard(x):
    return (x-x.mean(-1,True))/x.std(-1,keepdim=True).clamp_min(1e-7)


def graph(g,k=200):
    rows=[]
    for i in range(0,len(g),1024):
        s=g[i:i+1024]@g.T
        s[:,i:i+len(s)].fill_diagonal_(-3.)
        rows.append(s.topk(k,1).indices)
    ids=t.cat(rows)
    assert (ids!=t.arange(len(g),device=g.device)[:,None]).all()
    # Matrix form is efficient on A100. No multistep diffusion.
    return t.zeros(len(g),len(g),device=g.device).scatter_(1,ids,1/k)


def response(a,b,H,W,perm,k=200):
    x,y=standard(a),standard(b)
    ab=t.cat((x,y,y[:,perm]))@W.T
    u,v,h=ab.chunk(3)
    def expand(score):
        return H[score.topk(k,dim=1).indices].mean(1)
    def weighted(idx,verifier):
        val=standard(verifier.gather(1,idx)).softmax(1)
        return (val[:,None]@H[idx]).squeeze(1)
    rx=x.topk(k,1).indices
    ey=y.topk(k,1).indices
    combined=x+y
    return dict(test=(weighted(rx,v)+weighted(ey,u))@H.T,
        mean=(H[rx].mean(1)+H[ey].mean(1))@H.T,
        early=combined,early_qe=expand(combined)@H.T,
        matched=(weighted(rx,y)+weighted(ey,x))@H.T,
        same=(weighted(rx,u)+weighted(ey,v))@H.T,
        permuted=(weighted(rx,h)+weighted(y[:,perm].topk(k,1).indices,u))@H.T,
        smooth=u+v,smooth_qe=expand(u+v)@H.T,
        rgb_qe=H[rx].mean(1)@H.T,edge_qe=H[ey].mean(1)@H.T)


@t.inference_mode()
def run(j):
    V,m,_,G=inputs(j)
    _,B=bank(j)
    f=V[:,0].cuda()
    q,B=centered(f,B)
    r,H=centered(f,m.G)
    W=graph(G)
    perm=t.tensor(np.random.default_rng(42).permutation(len(G)),device=G.device)
    _,_,L,_,Y=paths('sketchy_'+j)
    gl=L.cuda()
    rows=[]
    hard=[]
    for i in range(0,len(V),256):
        sl=slice(i,i+256)
        seed=((f[sl]-m.mu)@m.G.T).topk(200,1).indices
        all_=dict(fp=f[sl]@m.G.T,qe=m.H[seed].mean(1)@m.H.T)
        all_.update(response(r[sl]@H.T,q[sl]@B.T,H,W,perm))
        y=Y[sl].cuda()
        hard.append(((gl[seed]==y[:,None]).sum(1)<100).cpu())
        rows.append(measure(t.stack(list(all_.values()),1),gl,y,j).cpu())
    v=t.cat(rows).double().numpy()
    assert np.isfinite(v).all()
    a={k:v[:,i] for i,k in enumerate(all_)}
    out=dict(device=t.cuda.get_device_name(),n=len(v),peak=int(t.cuda.max_memory_allocated()))
    for name,mask in [('full',np.ones(len(v),bool)),('hard',t.cat(hard).numpy())]:
        info=dict(n=int(mask.sum()),metrics={k:s[mask].mean(0).tolist() for k,s in a.items()},
            diff={k:interval((a['test']-s)[mask,0],Y.numpy()[mask]) for k,s in a.items() if k!='test'})
        out[name]=info
        print(j,name,{k:round(s[0],3) for k,s in info['metrics'].items()})
    save('cross_photo',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
