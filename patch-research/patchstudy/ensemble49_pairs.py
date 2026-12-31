from pathlib import Path
import numpy as np, hashlib
base=Path('/content/fp80_b32/patchstudy')
for j in '12':
    file=base/f'ensemble49_{j}.npz'
    assert hashlib.sha256(file.read_bytes()).hexdigest() in (base/'ensemble49.log').read_text()
    z=np.load(file);ref=np.load(base/f'profile49_{j}.npz')
    assert np.array_equal(ref['y'],z['y'])
    a=dict(zip(z['names'].tolist(),z['ap'].astype(float).T))
    q=np.sort(ref['ap'][:,1:].astype(float),axis=1)[:,::-1]
    a['oracle_random3']=q[:,:3].mean(1)
    cl,idx=np.unique(z['y'],return_inverse=True);k=len(cl);idx=idx.reshape(-1)
    w=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000)
    for left,right in [('FP+att5_max','FP+att5'),('FP+att5_max','FP'),('att5','FP'),('oracle_top3','oracle_random3'),('oracle_top3','oracle_best')]:
        d=a[left]-a[right];tot=np.bincount(idx,weights=d);cnt=np.bincount(idx)
        lo,hi=np.quantile((w@tot)/(w@cnt),[.025,.975])
        print('PAIR49',j,left,right,len(d),k,(tot>0).sum(),d.mean(),lo,hi,sep=',')
    valid=q[:,2]>q[:,3]
    print('TIE49',j,valid.sum(),a['oracle_top3'][valid].mean(),a['oracle_random3'][valid].mean())
