"""Each sketch patch proposes a photo group. Only evaluation sees class labels."""
from cond_grade import interval,measure,load_base
from gallery import paths
from selcore import init,save
import numpy as np
import torch as t
from torch.nn.functional import normalize as unit


def center(m,q):
    return unit(q-m.mu,dim=-1)


def orthogonal():
    r=t.Generator().manual_seed(42)
    q,u=t.linalg.qr(t.randn(512,512,generator=r,dtype=t.float64))
    return (q*u.diag().sign()).float().cuda()


def proposals(m,x,Q,k=200):
    row=t.arange(len(x),device=x.device)
    f=x[:,0]
    h=center(m,f)
    p=x[:,1:]
    near=(p*f[:,None]).sum(-1).argsort(dim=1,descending=True,stable=True)[:,:12]
    p=p[row[:,None],near]
    chosen,u=m.choose(x,k)
    old=((f-m.mu)@m.G.T).topk(k,1).indices
    seed=(h@m.H.T).topk(k,1).indices
    scores=dict(fp=f@m.G.T,previous=x[row,chosen]@m.G.T,qe=u@m.H.T,
                centered=h@m.H.T,unit_qe=m.H[seed].mean(1)@m.H.T)
    trace=dict(seed=old,seed_unit=seed)
    mirrored=2*(p*f[:,None]).sum(-1,True)*f[:,None]-p
    v=unit(f@Q-f)[:,None]
    rot=p@Q
    rot=rot-2*(rot*v).sum(-1,True)*v
    for name,z in [('real',p),('mirror',mirrored),('random',rot)]:
        cand=center(m,z)
        ids=(cand@m.H.T).topk(k,2).indices
        proto=unit(m.H[ids].mean(2),dim=-1)
        best=(proto*h[:,None]).sum(-1).argmax(1)
        scores[name]=proto[row,best]@m.H.T
        trace[name]=ids[row,best]
        if name=='real':
            scores['average']=proto.mean(1)@m.H.T
            scores['nearest']=proto[:,0]@m.H.T
            trace['all']=ids
    return scores,trace


@t.inference_mode()
def run(j):
    V,m=load_base(j)
    Q=orthogonal()
    _,_,L,_,Y=paths('sketchy_'+j)
    gl=L.cuda()
    rows=[]
    for i in range(0,len(V),128):
        sl=slice(i,i+128)
        scores,trace=proposals(m,V[sl].cuda(),Q)
        y=Y[sl].cuda()
        stats=measure(t.stack(list(scores.values()),1),gl,y,j)
        hits={k:(gl[idx]==y.reshape([len(y)]+[1]*(idx.ndim-1))).float().mean(-1)*100 for k,idx in trace.items()}
        hits['all']=hits['all'].max(1).values
        rows.append(t.cat([stats.flatten(1),t.stack(list(hits.values()),1)],1).cpu())
    v=t.cat(rows).double().numpy()
    assert np.isfinite(v).all()
    names=list(scores)
    a={k:v[:,2*i:2*i+2] for i,k in enumerate(names)}
    h={k:v[:,2*len(a)+i] for i,k in enumerate(hits)}
    hard=h['seed']<50
    out=dict(device=t.cuda.get_device_name(),n=len(v))
    for name,mask in [('full',np.ones(len(v),bool)),('hard',hard)]:
        ok=mask&(h['all']>50)
        info=dict(n=int(mask.sum()),metrics={k:s[mask].mean(0).tolist() for k,s in a.items()},
            diff={k:interval((a['real']-s)[mask,0],Y.numpy()[mask]) for k,s in a.items() if k!='real'},
            mean_hit={k:s[mask].mean() for k,s in h.items()},majority={k:int((s[mask]>50).sum()) for k,s in h.items()},
            chose_if_exists=float((h['real'][ok]>50).mean()))
        out[name]=info
        print(j,name,{k:round(s[0],3) for k,s in info['metrics'].items()},info['majority'])
    save('proposal',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
