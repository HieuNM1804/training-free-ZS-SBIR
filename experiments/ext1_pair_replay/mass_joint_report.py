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
exact=[];nearest=[];cover=[];gaps=[];U=np.r_[aa,bb];V=np.r_[bb,aa]
for k in range(25):
    # Order within each row by candidate first, then competitor.
    N,M,I,J=(v[k,0] for v in (n,m,i,j))
    key=np.vstack((np.stack((N,M,I,J),1),np.stack((M,N,M-J,N-I),1)))
    hi=np.r_[u[k],-u[k]]>0
    vals=np.stack((c[k,0],r[k,0],c[k,1]-c[k,0],r[k,1]-r[k,0]),1)/2
    Y=np.vstack((vals,-vals));_,ids=np.unique(key,axis=0,return_inverse=True);ids=ids.ravel()
    def optimum(A,B):
        if len(A)>len(B):return -optimum(B,A)
        A,B=[arr[np.argsort(arr[:,1])] for arr in (A,B)]
        # Minimum L1 cost among increasing injections of A into B.
        width=len(B)-len(A)+1;d=np.zeros(width);paths=[]
        for z,val in enumerate(A[:,1]):
            costs=d+abs(B[z:z+width,1]-val);d=np.minimum.accumulate(costs)
            paths.append(np.maximum.accumulate(np.where(costs==d,np.arange(width),0)))
        pos=width-1;take=[]
        for path in paths[::-1]:
            pos=path[pos];take.append(pos)
        matched=B[np.arange(len(A))+take[::-1]]
        assert abs(abs(A[:,1]-matched[:,1]).sum()-d[-1])<1e-9
        gaps.extend(abs(A[:,1]-matched[:,1]));return A-matched
    primary=[];support=[]
    for group in np.split(np.argsort(ids),np.cumsum(np.bincount(ids))[:-1]):
        H=group[hi[group]];L=group[~hi[group]]
        if not len(H) or not len(L):continue
        def pool(a):
            _,ix,n0=np.unique(a[:,1].round(13),return_inverse=True,return_counts=True);ix=ix.ravel()
            return np.stack([np.bincount(ix,s)[ix] for s in a.T],1)/n0[ix,None]
        primary.append(optimum(pool(Y[H]),pool(Y[L])))
        b=Y[:,1].round(13);lo=max(b[H].min(),b[L].min());up=min(b[H].max(),b[L].max())
        if lo>up:continue
        val=np.unique(b[group]);a0=np.searchsorted(val,b[H]);a1=np.searchsorted(val,b[L])
        ix,jx=np.where(abs(a0[:,None]-a1[None,:])<=1);a0=H[ix];a1=L[jx]
        ok=(b[a0]>=lo)&(b[a0]<=up)&(b[a1]>=lo)&(b[a1]<=up)
        for f0 in (U,V):
            for f1 in (U,V):ok&=f0[a0]!=f1[a1]
        if ok.any():support.append(Y[a0[ok]]-Y[a1[ok]])
    for rows,tmp in [(primary,exact),(support,nearest)]:
        z=np.concatenate(rows);assert abs(z[:,0]).max()<1e-12;tmp.append(z.mean(0)/2);cover.append(len(z))
print('mass and edges',np.sum(np.reshape(cover,(-1,2)),axis=0))
print('abs reference gap pp mean max',np.mean(gaps)*100,np.max(gaps)*100)
for name,rows in [('optimal',exact),('adjacent',nearest)]:
    for col,t in zip(['baseline own','baseline outside','delta own','delta outside'],100*np.array(rows).T):
        t[abs(t)<1e-10]=0
        lo,up=np.quantile(w@t/25,[.025,.975]);print(name,col,'%.6f [%.6f, %.6f] %d/25'%(t.mean(),lo,up,sum(t>0)))
        if col.startswith('delta'):passed=passed and lo>0
print('gate',bool(passed))
