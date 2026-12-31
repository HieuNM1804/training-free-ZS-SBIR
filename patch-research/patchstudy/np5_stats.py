"""Paired class bootstrap over full sketch sets. Only AP evaluation sees labels."""
def stats():
    from pathlib import Path
    import hashlib,json,numpy as np
    root=Path('/content/fp80_b32/patchstudy')
    log=(root/'np5.log').read_text()
    if 'DONE np5' not in log:
        print(log[-1700:]);return
    results=[];pairs=[];parts=[]
    for j in '12':
        f=root/f'np5_{j}.npz';sha=hashlib.sha256(f.read_bytes()).hexdigest();assert sha in log
        z=np.load(f);ref=np.load(root/f'ensemble49_{j}.npz')
        assert np.array_equal(z['y'],ref['y']) and str(z['rgb'])==str(ref['rgb'])
        y=z['y'];n=len(y);u,idx=np.unique(y,return_inverse=True);idx=idx.reshape(-1);k=len(u)
        w=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000);den=w@np.bincount(idx)
        ap=dict(zip(z['names'].tolist(),z['ap'].T.astype(float)))
        for key,p in zip(ap,z['pr'].T):
            results.append([j,key,n,k,ap[key].mean(),p.mean(dtype=float),sha])
        parts.append([j,z['overlap'].mean(),*(np.bincount(z['overlap'],minlength=6).tolist())])
        for l,r in [('NP_NP_maxNP','NP_NP'),('NP_NP_maxNP','FP_FP'),('NP_NP_maxNP','FP_FP_maxFP'),('NP_FP_maxNP','NP_FP'),('NP_FP_maxNP','FP_FP_maxFP'),('NP_NP_maxNP','NP_NP_meanNP'),('NP_NP_maxFP','NP_NP_maxNP'),('FP_FP_maxNP','FP_FP_maxFP'),('FP_FP_maxFP','FP_FP'),('NP_FP_maxFP','FP_FP_maxFP')]:
            d=ap[l]-ap[r];s=np.bincount(idx,weights=d)
            lo,hi=np.quantile((w@s)/den,[.025,.975])
            pairs.append([j,l,r,d.mean(),lo,hi,int((s>0).sum()),k,float((d>=10).mean()*100),float((d<=-10).mean()*100)])
    return results,pairs,parts
