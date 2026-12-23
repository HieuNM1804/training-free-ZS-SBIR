from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'redraw_sort-plan.md')=='f31301428cce9e6922d689be56807365a9fbe4c732e8d360db9590c2abe5b54e'
a=np.load(d/'redraw_sort.npz');b=np.load(d/'word_collision.npz');s,y=b['src'],b['y'];i,j=a['ix'].T
assert a['code']==sha(p.with_name('redraw_sort.py')) and a['ref']==sha(d/'word_collision.npz') and a['err']<1e-5
assert len(i)==10360 and np.all(s[i]==s[j]) and len(np.unique(s[i]))==1501
C=np.zeros((25,601),int);np.add.at(C,(b['gl'],b['gt']),1);m=C[y,b['qt']]>0
assert not m[i].any() and m[j].all() and len(set(zip(i,j)))==int(np.bincount(s[m],minlength=17100)@np.bincount(s[~m],minlength=17100))==len(i)
x=a['ap'][:,:,0].astype(float)*100
F=100*(1-np.load(d/'gram_common.npz')['x'][0].sum(1));e=abs(x[:,[0,7]]-F[a['ix']]);print('ap err',e.max(),e.mean(),'vec err',a['err'],a['gpu']);assert e.mean()<0.0005
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
for u in [i!=j,a['blank'][i]==a['blank'][j]]:
    _,v=np.unique(s[i[u]],return_inverse=True);h=1/np.bincount(v)[v];g=y[i[u]];n=np.bincount(g,h,minlength=25);print('pairs',u.sum(),'sources',len(np.unique(v)),'classes',(n>0).sum())
    def show(name,t):
        a=np.bincount(g,h*t[u],minlength=25);den=w@n;r=(w@a)[den>0]/den[den>0];print(name,'%.5f [%.5f %.5f] %d'%(a.sum()/n.sum(),*np.quantile(r,[.025,.975]),(a>0).sum()))
    all_gain=x[:,7]-x[:,0];show('total',all_gain);parts=[]
    for name,k in zip('URA',[4,2,1]):
        idx=np.array([b for b in range(8) if not b&k]);diff=x[:,idx+k]-x[:,idx];effect=diff@[2/6,1/6,1/6,2/6];parts.append(effect)
        show(name,effect);show(name+' - half',effect-.5*all_gain)
        for h1,t in zip(idx,diff.T):show(name+' on '+format(h1,'03b'),t)
    np.testing.assert_allclose(sum(parts),all_gain,atol=1e-10)
