"""Ask whether a region-proposed RGB group agrees with an independent shape score."""
from pair_contrast import inputs
from proposal import orthogonal,center
from cond_grade import measure,interval
from cr_ballot import wait_for,file_hash
from selcore import init,save
from gallery import paths
from torch.nn.functional import normalize as unit
import numpy as np
import torch as t


def bank(j):
    rec=wait_for('shape_bank',j)
    assert rec['sha']==file_hash('shape'+j+'.npy')
    shape=t.tensor(np.load('shape'+j+'.npy'),device='cuda')
    return unit(shape.mean(1),dim=-1).unbind(1)


def centered(q,g):
    mu=g.mean(0)
    return unit(q-mu),unit(g-mu)


def predict(x,m,q,H,r,B,perm,Q):
    row=t.arange(len(x),device=x.device)
    f=x[:,0]
    p=x[:,1:]
    near=(p*f[:,None]).sum(-1).argsort(1,descending=True)[:,:12]
    p=p[row[:,None],near]
    v=unit(f@Q-f)[:,None]
    rot=p@Q
    rot=rot-2*(rot*v).sum(-1,True)*v
    seed=((f-m.mu)@m.G.T).topk(200,1).indices
    s=dict(fp=f@m.G.T,qe=m.H[seed].mean(1)@m.H.T,edge=q@H.T,edge_fp=r@B.T)
    groups={'seed':seed}
    for name in ('edge','edge_fp'):
        ids=s[name].topk(200,1).indices
        s[name+'_transfer']=m.H[ids].mean(1)@m.H.T
        groups[name+'_transfer']=ids
    for name,pp in [('test',p),('rotation',rot)]:
        ids=(center(m,pp)@m.H.T).topk(200,2).indices
        u=unit(m.H[ids].mean(2),dim=-1)
        choices=[(name,q,H)]
        if name=='test':
            choices+=[('shuffled',q,H[perm]),('test_fp',r,B),('rgb',center(m,f),m.H)]
            groups['all']=ids
        for tag,z,g in choices:
            best=(unit(g[ids].mean(2),dim=-1)*z[:,None]).sum(-1).argmax(1)
            s[tag]=u[row,best]@m.H.T
            groups[tag]=ids[row,best]
    return s,groups


@t.inference_mode()
def run(j):
    V,m,native,_=inputs(j)
    H,B=bank(j)
    q,H=centered(native,H)
    r,B=centered(V[:,0].cuda(),B)
    perm=t.tensor(np.random.default_rng(42).permutation(len(H)),device=H.device)
    Q=orthogonal()
    _,_,L,_,Y=paths('sketchy_'+j)
    gl=L.cuda()
    rows=[]
    for i in range(0,len(V),128):
        sl=slice(i,i+128)
        scores,groups=predict(V[sl].cuda(),m,q[sl],H,r[sl],B,perm,Q)
        y=Y[sl].cuda()
        stats=measure(t.stack(list(scores.values()),1),gl,y,j)
        hits={k:(gl[idx]==y.reshape([len(y)]+[1]*(idx.ndim-1))).float().mean(-1)*100 for k,idx in groups.items()}
        hits['all']=hits['all'].max(1).values
        rows.append(t.cat([stats.flatten(1),t.stack(list(hits.values()),1)],1).cpu())
    v=t.cat(rows).double().numpy()
    assert np.isfinite(v).all()
    a={k:v[:,2*i:2*i+2] for i,k in enumerate(scores)}
    h={k:v[:,2*len(a)+i] for i,k in enumerate(hits)}
    hard=h['seed']<50
    out=dict(device=t.cuda.get_device_name(),n=len(v))
    for name,mask in [('full',np.ones(len(v),bool)),('hard',hard)]:
        ok=mask&(h['all']>50)
        info=dict(n=int(mask.sum()),metrics={k:s[mask].mean(0).tolist() for k,s in a.items()},
             diff={k:interval((a['test']-s)[mask,0],Y.numpy()[mask]) for k,s in a.items() if k!='test'},
             mean_hit={k:s[mask].mean() for k,s in h.items()},majority={k:int((s[mask]>50).sum()) for k,s in h.items()},
             chose_if_exists=float((h['test'][ok]>50).mean()))
        out[name]=info
        print(j,name,{k:round(s[0],3) for k,s in info['metrics'].items()},info['majority'])
    save('shape_test',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
