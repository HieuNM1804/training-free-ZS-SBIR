from pathlib import Path
import hashlib,numpy as np,json
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'no_anchor-plan.md')=='0e228fe6f52b7d5d712ce50079a08f39d5f67e5c78b3a3a501b175bf1590e613'
z=np.load(d/'word_collision.npz');c,g,s,y,q=[z[k] for k in ('gl','gt','src','y','qt')]
N=np.zeros((25,601),int);np.add.at(N,(c,g),1);own=N[y,q];other=N.sum(0)[q]-own;ex=own-(g[s]==q)
F,_,A=np.load(d/'gram_common.npz')['x'].sum(2);b=np.load(d.parent/'fixed-prefix-routing/results/explicit-sketchy_1.npz');W=z['cost'].sum(1);B=1-b['explicit_b1'][:,0].astype(float)
np.testing.assert_array_equal(y,b['class_id']);np.testing.assert_allclose(W,1-z['ap'][:,0],atol=1e-6)
L=100*np.stack([W,A,F,B,W-A,W-B],1);u,t=np.unique(s,return_inverse=True);k=c[u]
w=np.random.default_rng(42).multinomial(25,np.ones(25)/25,5000)
def rows(m):
 r=np.zeros((len(u),6));np.add.at(r,t[m],L[m]);n=np.bincount(t[m],minlength=len(u));return r/n.clip(1)[:,None],n>0
print('columns W0 Gram F B1 W0-Gram W0-B1');print('singletons',np.sum(N==1),'cells',np.sum(N>0))
for M in [own==0,ex==0,(own==0)&(other==0),(own==0)&(other>0),own>0]:print(M.sum(),np.round(L[M].sum(0)/len(y),4))
for name,m in [('absent',own==0),('leave source',ex==0),('nowhere',(own==0)&(other==0)),('wrong only',(own==0)&(other>0))]:
 a,h=rows(m);b,f=rows((ex if name=='leave source' else own)>0);v=h&f;C=k[v];print(name,v.sum(),len(np.unique(C)))
 Z=np.zeros((25,6));np.add.at(Z,C,(a-b)[v]);n=np.bincount(C,minlength=25);D=w@n;R=(w@Z)[D>0]/D[D>0,None]
 print(np.round(np.stack([Z.sum(0)/v.sum(),*np.quantile(R,[.025,.975],0)]),4));print('positive classes',(Z>0).sum(0))
