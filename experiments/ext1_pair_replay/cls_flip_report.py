from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'cls_vote-plan.md')=='5cec138c180bcc2934bceb0b603f6ffb1e2d9d25938af8df6d4493af4add9444'
assert sha(d/'cls_vote.npz')=='f0d82e2a30b1900bbae6b3a94a0ca681361795ec46fe6106c17309c6e69e4ed0'
z=np.load(d/'cls_vote.npz');X=z['X'].astype(float);G=z['G'].astype(float);y=z['y'];c=z['c'];keys=z['keys']
assert z['code']==sha(p.with_name('cls_vote.py'))
assert np.array_equal(y,np.load(d/'word_collision.npz')['y'][z['ids']])
i,j=np.triu_indices(25,1);b=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);w=b[:,i]*b[:,j];w=w/w.sum(1,keepdims=True)
assert sha(d/'cls_flip-plan.md')=='2d600a38adc2c1b88100b7133f723aab91365748ef3774e3b38ac9d4d4678540'
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

def run(U,V):
    U=U/np.linalg.norm(U,axis=1,keepdims=True);V=V/np.linalg.norm(V,axis=1,keepdims=True)
    dot=(U*V).sum(1);T=V-dot[:,None]*U;norm=np.linalg.norm(T,axis=1);nonzero=norm>1e-7;T[~nonzero]=0;norm[~nonzero]=1
    T/=norm[:,None];H=np.stack([U[y==k].T@U[y==k]+T[y==k].T@T[y==k] for k in range(25)])
    M=H.sum(0);S=np.stack([U@G.T,V@G.T]);rows=[]
    for k,l in zip(i,j):
        B=M-H[k]-H[l];e,D=eigh(B,subset_by_index=(511,511),check_finite=False);v=D[:,0]
        assert np.max(np.abs(B@v-e[0]*v))<1e-7
        beta=(T@v)/norm;alpha=beta*dot-U@v
        train=(y!=k)&(y!=l);sg=np.sign(((beta>0)&(alpha>0))[train].sum()-((beta<0)&(alpha<0))[train].sum()) or 1
        ok=((sg*alpha>0)&(sg*beta>0))|(~nonzero);eps=1-(T@v)**2-(U@v)**2
        a=np.flatnonzero(c==k);b=np.flatnonzero(c==l);avg=lambda u: .5*(u[y==k].mean(0)+u[y==l].mean(0))
        line=[avg(eps),avg(ok)];r,s0=[np.take(S[:,y==g],a,axis=2)[:,:,:,None]-np.take(S[:,y==g],b,axis=2)[:,:,None,:] for g in (k,l)]
        for h in (1e-6,1e-5):
            def rev(A):return ((A[0]<-h)&(A[1]>h)).mean(0)
            plus=(rev(r)+rev(s0))*.5;minus=(rev(-r)+rev(-s0))*.5
            line.extend([(plus+minus).mean(),np.minimum(plus,minus).mean()])
        rows.append(line)
    return np.array(rows)

def summary(Z):
    m=Z@np.eye(6);return np.column_stack([m, m[:,3]/m[:,2],m[:,5]/m[:,4]])

print('residual sign-ok flip minority flip-strict minority-strict minority-rate rate-strict, all in percent')
with threadpool_limits(limits=1):
    for key,U in zip(keys[1:],X[1:]):
        raw=run(U,X[0]);M=summary(np.vstack([raw.mean(0),w@raw]))
        print(key,flush=True);print(np.round(100*np.vstack([M[0],np.quantile(M[1:],[.025,.975],axis=0)]),6),flush=True)
        if key=='no_ln_post_bias':assert raw[:,[3,5]].max()==0 and M[0,0]<1e-8 and M[0,1]>.999
