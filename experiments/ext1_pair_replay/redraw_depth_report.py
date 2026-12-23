from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'redraw_depth-plan.md')=='8db3b938640af9d4dbb9556a206b874b6bd3e849d2082d255c547a66fb7a76be'
a=np.load(d/'ink_depth.npz');b=np.load(d/'redraw_sort.npz');c=np.load(d/'word_collision.npz');i,j=b['ix'].T
assert a['code']==sha(p.with_name('ink_depth.py')) and a['err']<1e-5
x=a['x'][:,:,0,:].astype(float);assert np.all(b['blank'][b['ix']]<49)
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
for mask in [i!=j,b['blank'][i]==b['blank'][j]]:
    l,r=i[mask],j[mask];_,v=np.unique(c['src'][l],return_inverse=True);h=1/np.bincount(v)[v];g=c['y'][l];n=np.bincount(g,h,minlength=25);print('pairs',mask.sum(),'sources',len(np.unique(v)))
    def show(name,z):
        a=np.bincount(g,h*z,minlength=25);ci=np.quantile((w@a)/(w@n),[.025,.975]);print(name,'%.6f [%.6f %.6f] %d'%(a.sum()/n.sum(),*ci,(a>0).sum()))
    for k in (0,1):
        t=x[:,:,k];print('endpoint divisor',bool(k));
        for m in range(18,23):
            print('means %d %.6f %.6f'%(m,np.average(t[l,m],weights=h),np.average(t[r,m],weights=h)));show('gap',t[r,m]-t[l,m])
        z=t[r]-t[l];mlp=z[:,22]-z[:,21]+z[:,20]-z[:,19];show('mlp',mlp);show('mlp-half',mlp-z[:,22]/2);show('attention',z[:,22]-z[:,18]-mlp)
        if not k:
            for pos in range(2):
                for end in range(2):show('weak %d to %d'%(pos,end),100*(((t[l,18]>0)==pos)&((t[l,22]>0)==end)))
