"""Leave the target image out of a relative profile. Re-evaluate the complete gallery."""
from pair_contrast import inputs
from shape_test import bank,centered
from cond_grade import measure,interval
from selcore import init,save
from gallery import paths
from torch.nn.functional import normalize as unit
import numpy as np
import torch as t


def profile(H,Z):
    # Column j = sum_{i!=j} H_i cos(Z_i,Z_j), divided by the norm of that cosine profile.
    all_=Z@(Z.T@H)
    diag=Z.square().sum(1,keepdim=True)
    ss=((Z@(Z.T@Z))*Z).sum(1,keepdim=True)
    out=(all_-diag*H)/(ss-diag.square()).clamp_min(1e-8).sqrt()
    direct=Z[:12]@Z.T
    direct[:,:12].fill_diagonal_(0)
    err=(unit(direct)@H-out[:12]).abs().max()
    assert err<2e-5
    return out,all_/ss.sqrt(),float(err)


@t.inference_mode()
def run(j):
    V,m,_,G=inputs(j)
    _,B=bank(j)
    f=V[:,0].cuda()
    q,B=centered(f,B)
    r,H=centered(f,m.G)
    Z=unit(G-G.mean(0))
    perm=t.tensor(np.random.default_rng(42).permutation(len(G)),device=G.device)
    _,_,L,_,Y=paths('sketchy_'+j)
    gl=L.cuda()
    methods={'center':(r,H)}
    errs={}
    for name,x,A,D in [('native',r,H,Z),('self',r,H,H),('perm',r,H,Z[perm]),
                        ('outline',r,H,B),('rev',q,B,H)]:
        p,b,errs[name]=profile(A,D)
        methods[name]=(x,p)
        if name=='native':methods['inclusive']=(x,b)
    rows=[]
    for i in range(0,len(V),384):
        sl=slice(i,i+384)
        seed=((f[sl]-m.mu)@m.G.T).topk(200,1).indices
        scores=dict(fp=f[sl]@m.G.T,qe=m.H[seed].mean(1)@m.H.T)
        for k,(x,z) in methods.items():
            s=x[sl]@z.T
            scores[k]=s
            scores[k+'_qe']=H[s.topk(200,1).indices].mean(1)@H.T
        rows.append(measure(t.stack(list(scores.values()),1),gl,Y[sl].cuda(),j).cpu())
    v=t.cat(rows).double().numpy()
    assert np.isfinite(v).all()
    a={k:v[:,i] for i,k in enumerate(scores)}
    out=dict(device=t.cuda.get_device_name(),n=len(v),errors=errs,metrics={k:s.mean(0).tolist() for k,s in a.items()})
    for key in ('native','native_qe'):
        out[key]={k:interval(a[key][:,0]-s[:,0],Y.numpy()) for k,s in a.items() if k!=key}
    print(j,{k:round(s[0],3) for k,s in out['metrics'].items()})
    save('paired_profile',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
