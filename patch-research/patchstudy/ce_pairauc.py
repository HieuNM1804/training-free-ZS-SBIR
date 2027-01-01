"""Post-hoc: score separation on identifiable sketches and AP outside the paired set.
Labels are used to define retrospective strata. No new decision rule or fitting.
"""
from ce_rivaleval import NAMES, checked
from ce_rivals import target
from selcore import *

def check_archive(name,tag,j):
    p=f'{name}{j}.npz'
    checked(p,json.loads(Path(f'{tag}_{j}.json').read_text())['sha'])
    return np.load(p)

def auc(positive,negative):
    # Columns index controls. P(draw a good swap above a harmful swap), ties split.
    a=positive[:,None,:]
    b=negative[None,:,:]
    return ((a>b)+.5*(a==b)).mean(axis=(0,1))*100

def pair_info(j,name,L,Y,v):
    meta=json.loads(Path(f'ce_decision_{j}.json').read_text())[name]
    path=f'ce_paired_{name}{j}.npz'
    src=f'ce_ordered_{name}{j}.npy'
    checked(src,meta['rank'])
    checked(path,meta['flags'])
    z=np.load(path)
    g=L[z['ids']].cpu().numpy()
    y=Y.cpu().numpy()
    tail=z['tail'].astype(np.int32)
    n,k=tail.shape
    order=np.load(src,mmap_mode='r')
    valid=tail>0
    eligible=valid&(z['log_ratio']>0)
    s=z['scores']
    row=np.arange(n)[:,None]
    a=g[order[:,:k]]==y[:,None]
    b=g[order[row,tail]]==y[:,None]
    good=valid&~a&b
    bad=valid&a&~b
    assert np.array_equal((good&eligible).sum(1),v[:,NAMES.index('flip'),3])
    assert np.array_equal((bad&eligible).sum(1),v[:,NAMES.index('flip'),4])
    out={}
    for key,mask in [('all',valid),('reversed',eligible)]:
        pos=good&mask
        neg=bad&mask
        idx=np.flatnonzero(pos.any(1)&neg.any(1))
        data=np.stack([auc(s[i,pos[i]],s[i,neg[i]]) for i in idx])
        mix=data[:,5:].mean(1)
        # Some classes have zero such sketches. Bootstrap only represented classes.
        _,cls=np.unique(y[idx],return_inverse=True)
        out[key]=dict(n=len(idx),classes=int(cls.max()+1),auc=data.mean(0).tolist(),
              vs_mix=ci(data[:,0]-mix,cls),vs_fp=ci(data[:,0]-data[:,1],cls),
              vs_shuffle=ci(data[:,0]-data[:,4],cls))
    return out,(~a.any(1))&(~good.any(1))

def run(j):
    L,Y=target(j)
    y=Y.cpu().numpy()
    frozen=check_archive('ce_aprival','ce_rivaleval',j)
    ref=check_archive('ce_constrained_local','ce_constrained',j)
    assert np.array_equal(y,frozen['y']) and np.array_equal(y,ref['y'])
    data=ref['data']
    q=frozen['full'][:,0,:3]
    out={'auc_columns':NAMES[1:9]}
    for name in ['full','ab','ba']:
        out[name],absent=pair_info(j,name,L,Y,frozen[name])
        if name=='full':
            assert np.all(q[absent,2]==0)
            assert np.allclose(q[absent,0],frozen[name][absent,1,0])
            z=absent
    ref=check_archive('ce_apminimal','ce_minimal',j)
    assert np.allclose(q,ref['qg'],atol=.0001)
    assert np.array_equal(ref['y'],y)
    # Only compare stored original rankings. Conditional on observed failures.
    def profile(ix):
        rows=data[ix]
        _,cls=np.unique(y[ix],return_inverse=True)
        ap=q[ix,0]
        f=rows[:,0,0]
        best=rows[:,0,1]
        sel=rows[:,0,3]
        mix=rows[:,1:,1].mean(1)
        ctrl=rows[:,1:,3].mean(1)
        return dict(n=len(ap),classes=int(cls.max()+1),
            means=[float(r.mean()) for r in [ap,f,sel,ctrl,best,mix]],
            best_vs_mix=ci(best-mix,cls),selected_vs_mix=ci(sel-ctrl,cls),
            ideal_above_fp_and_qg=float(np.maximum(best-np.maximum(f,ap),0).sum()/len(y)))
    out['ap_columns']=['qg','fp','selected','selected_mix','oracle_fp_or_49','oracle_fp_or_49_mix']
    out['miss_both']=profile(z)
    out['zero_base_with_rival']=profile((q[:,2]==0)&~z)
    save('ce_pairauc',j,out)

if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
