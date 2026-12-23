"""Ext-1. Predict changed preference on all pairs, without changing retrieval."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
f=np.load(d/'mass_self.npz');g=np.load(d/'mass_vote.npz');meta=np.load(d/'word_collision.npz')
assert f['code']==sha256(p.with_name('mass_self.py').read_bytes()).hexdigest()
for key in ['source','evaluator']:assert f[key]==g[key]
assert f['x'].shape==(17100,2) and np.isfinite(f['x']).all()
h=np.diff(f['x'].astype(float),axis=1).ravel();src=meta['src'];lab=meta['gl'][src]
i,n,j,m,r,_=g['x'].transpose(3,0,1,2);c=i/n+j/m-1
aa,bb=np.triu_indices(100,1);direction=[]
for k in range(25):
    ids,num=np.unique(src[lab==k],return_counts=True)
    for mode in range(2):
        np.testing.assert_array_equal(n[k,mode],num[aa]);np.testing.assert_array_equal(m[k,mode],num[bb])
    direction.append(np.sign(h[ids[aa]]-h[ids[bb]]))
u=np.stack(direction);assert u.shape==(25,4950)
print(f['code'],f['gpu'],sha256((d/'mass_self.npz').read_bytes()).hexdigest());print('ties',sum((u==0).flatten()))
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);passed=True
assert not (u==0).any()
exact=[];nearest=[];cover=[];gaps=[]
for k in range(25):
    # Order within each row by candidate first, then competitor.
    N,M,I,J=(v[k,0] for v in (n,m,i,j))
    key=np.vstack((np.stack((N,M,I,J),1),np.stack((M,N,M-J,N-I),1)))
    hi=np.r_[u[k],-u[k]]>0
    vals=np.stack((c[k,0],r[k,0],c[k,1]-c[k,0],r[k,1]-r[k,0]),1)/2
    Y=np.vstack((vals,-vals));_,ids=np.unique(key,axis=0,return_inverse=True);ids=ids.ravel()
    def means(mask):
        t=ids[mask];N=ids.max()+1;cnt=np.bincount(t,minlength=N)
        return cnt,np.stack([np.bincount(t,col,minlength=N) for col in Y[mask].T],1)/np.maximum(cnt,1)[:,None]
    H,A=means(hi);L,B=means(~hi);weights=np.minimum(H,L);assert weights.sum()>0
    exact.append(np.average(A-B,axis=0,weights=weights)/2);cover.append([weights.sum(),H[L>0].sum()])
    # Nearest controls, averaging exact and equidistant ties.
    X=Y[hi];Z=Y[~hi];grid,gid=np.unique(Z[:,1].round(13),return_inverse=True);gid=gid.ravel()
    avg=np.stack([np.bincount(gid,col) for col in Z.T],1)/np.bincount(gid)[:,None]
    pos=np.searchsorted(grid,X[:,1]);l=np.maximum(0,pos-1);q=np.minimum(pos,len(grid)-1)
    dl=abs(grid[l]-X[:,1]);dr=abs(grid[q]-X[:,1]);tied=abs(dl-dr)<1e-12
    ctrl=avg[np.where(dl<dr,l,q)];ctrl[tied]=(avg[l[tied]]+avg[q[tied]])/2
    gaps.append(abs(ctrl[:,1]-X[:,1]));nearest.append((X-ctrl).mean(0)/2)
print('exact mass and high with support',np.sum(cover,0),'out of 123750')
print('nearest absolute B gap pp mean max',np.mean(gaps)*100,np.max(gaps)*100)
for k,rows in [('exact',exact),('nearest',nearest)]:
    for col,t in zip(['baseline own','baseline outside','delta own','delta outside'],100*np.array(rows).T):
        lo,up=np.quantile(w@t/25,[.025,.975]);print(k,col,'%.6f [%.6f, %.6f] %d/25'%(t.mean(),lo,up,sum(t>0)))
        if col.startswith('delta'):passed=passed and lo>0
print('gate',bool(passed))
