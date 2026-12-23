from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'redraw_peak-plan.md')=='f8c776bdc85645d5d67a2cb3ebbbfb0a15053faf99290af0bb13505d9ef44706'
a=np.load(d/'redraw_peak.npz');b=np.load(d/'ink_depth.npz');c=np.load(d/'word_collision.npz');y=c['y'];s=c['src'];i,j=np.load(d/'redraw_sort.npz')['ix'].T
assert a['code']==sha(p.with_name('redraw_peak.py')) and a['err']<1e-5 and a['cache']==b['cache']
x=a['x'].astype(float);r=np.arange(len(y));correct=x[r,:,y];marg=correct-(x.sum(2)-correct)/24
err=abs(marg-b['x'][:,18:,0,0]).max();print('err',err,a['gpu']);assert err<1e-5
x[r,:,y]=-np.inf;k=x.argmax(2);win=correct>x.max(2);fixed=correct>x[r,:,k[:,-1]]
L=np.load(d/'gram_common.npz')['x'][0].astype(float)*100;loss=L.sum(1);w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
assert abs(loss.mean()-30.8410172)<1e-4
for idx in (r,i,j):
    h=np.ones(len(idx)) if idx is r else 1/np.bincount(s[idx])[s[idx]]
    g=y[idx];n=np.bincount(g,h,minlength=25);print('queries',len(idx),'sources/weight',n.sum())
    def show(name,t):
        a=np.bincount(g,h*t[idx],minlength=25);ci=np.quantile((w@a)/(w@n),[.025,.975]);print(name,'%.5f [%.5f %.5f]'%(a.sum()/n.sum(),*ci))
    show('loss',loss)
    for z,name in [(win,'free'),(fixed,'fixed')]:
        for f in (0,1):
            for l in (0,1):
                m=(z[:,0]==f)&(z[:,-1]==l);q=f'{name}{f}{l}';show(q+' freq',m*100);show(q+' loss',loss*m)
                if not f and not l:
                    show(q+' same rival',loss*m*(k[:,0]==k[:,-1]));show(q+' final rival direct',L[r,k[:,-1]]*m)
                    show(q+' vs half',loss*(m.astype(float)-.5))
    show('always win',win.all(1)*100);show('always lose loss',loss*~win.any(1))
