from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(d/'ink_vote-plan.md')=='2c527713db20addec8e223f1906f9a34d61a9b9cc786d0392e33f08432ec5cd4'
r=np.load(d/'ink_vote.npz');a=np.load(d/'cross_reader.npz');z=np.load(d/'flat_label.npz');m=np.load(d/'euclid.npz')
assert r['code']==sha(here.with_name('ink_vote.py')) and r['cache']==z['cache'] and r['err']<2e-6
x=r['x'];err=abs(x[:,:,3].sum(1)-z['x'][:,0]).max();assert err<2e-6
print(sha(d/'ink_vote.npz'),r['gpu'],r['err'],err)
y=z['cls'];s=z['ids'];i,j,_,_=np.load(d/'reciprocal.npz')['pairs'].T
b=np.load(d/'blank_path.npz')['blank'];w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
assert (s[i]==s[j]).all() and len(i)==35852 and (x[:,1,0]==b).all()
print('means',x.mean(0),'small',(x[:,:,0]<2).sum(0))
for h in [i!=j,(b[i]==b[j])&(b[i]>=2)&(b[i]<=47)]:
    l=i[h];u=j[h];cid=y[l];_,g=np.unique(s[l],return_inverse=True);q=1/np.bincount(g)[g];den=np.bincount(cid,weights=q,minlength=25)
    print('pairs/sources',len(l),len(np.unique(g)))
    def delta(nm,x,order):
        n=np.bincount(cid,weights=q*np.sign(order[l]-order[u])*(x[l]-x[u]),minlength=25);lo,hi=np.quantile((w@n)/(w@den),[.025,.975]);print(nm,'%.6f [%.6f, %.6f] %d'%(n.sum()/den.sum(),lo,hi,(n>0).sum()));return hi
    for v in [1,0]:
        t=m['ratio'][:,v];print('ordering','NF'[v]);hi=[]
        for k,key in enumerate(('ink','paper')):
            hi.append([delta(key+col,val,t) for col,val in zip(['N','vote','L2','sum','cos','agree','pre'],x[:,k].T)])
        di=delta('vote contrast',x[:,0,1]-x[:,1,1],t)
        dv=delta('minus centered AP',-100*a['FF_S'][:,0].astype(float),x[:,0,4]);print('gate',max(hi[0][1],hi[0][2],hi[0][4],di,dv)<0)
