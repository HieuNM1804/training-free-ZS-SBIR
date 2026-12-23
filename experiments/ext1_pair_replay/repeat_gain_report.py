from pathlib import Path
import hashlib, numpy as np
d=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay'
def check(path,sha):
    f=d/path
    assert hashlib.sha256(f.read_bytes()).hexdigest()==sha
    return f
check('repeat_gain-plan.md','929c5703ecdb086cdb9615c66d38c20e70be7bef610d4a200d6560999588ac91')
z=np.load(check('../ext1-visual-error-audit/results/zero.npz','bb898f2417ad7ce4c6280feb3076d4a5fe6ccbe8a32eaca40ef6af22d0f639e1'))
y=z['class_id'];src=z['source_id'];s,ii,idx,n=np.unique(src,return_index=True,return_inverse=True,return_counts=True);k=y[ii];assert np.array_equal(k[idx],y)
A,e,g=np.load(check('root_rank.npz','4002654201a1dd71bcba2ef414023d53851d7990070f3696ad32a00cc2cb2d41'))['x'][:,:,0].astype(float).T
m,a=np.load(check('route_rank.npz','d888676dee67da1d2608707a1bdcdcefa7b874005ed47417d938d6e47a5aac61'))['x'][[1,4],:,0].astype(float)
assert abs(a-z['ap_p'][:,0]).max()<1e-6
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])

def stats(v,group,classes,count,weights):
    take=count>1;cl=classes[take];N=count[take];K=np.bincount(cl)
    sx=np.bincount(group,weights=v)[take];sq=np.bincount(group,weights=v*v)[take];means=sx/N
    def avg(x):return np.bincount(cl,weights=x)/K
    def boot(x):return weights@x/weights.sum(1)
    V=boot(avg(sq/N));D=boot(avg((sx*sx-sq)/(N*(N-1))))
    M=avg(means);B=boot((K*M*M-avg(means*means))/(K-1))
    O=((weights@M)**2-weights**2@(M**2))/(weights.sum(1)**2-(weights**2).sum(1))
    return np.array([V,D,B,O])

rng=np.random.default_rng(42)
for _ in range(32):
    counts=rng.integers(2,9,size=9);grp=np.repeat(np.arange(9),counts);cl=np.repeat(np.arange(3),3);h=rng.normal(size=len(grp))
    xx=[h[grp==i] for i in range(9)];V=np.mean([(x*x).mean() for x in xx]);D=np.mean([np.mean([a*b for i,a in enumerate(x) for j,b in enumerate(x) if i!=j]) for x in xx])
    w0,o0=[[x.mean()*z.mean() for i,x in enumerate(xx) for j,z in enumerate(xx) if i!=j and ((cl[i]==cl[j])==same)] for same in [True,False]]
    np.testing.assert_allclose(stats(h,grp,cl,counts,np.ones((1,3)))[:,0],[V,D,np.mean(w0),np.mean(o0)],atol=1e-12)
print('32 enumerations OK',sum(n>1),'sources')
def show(tag,x):print(tag,*np.round([x[0],*np.quantile(x[1:],[.025,.975])],6))
for label,h in [('A-g',A-g),('g-a',g-a),('A-a',A-a),('a-m',a-m),('A-e',A-e),('1-a',1-a)]:
    V,D,B,O=stats(h,idx,k,n,W);tot=V-O;assert tot.min()>0
    print(label);show('official',100*(W@np.bincount(y,weights=h))/(W@np.bincount(y)))
    avg=np.bincount(idx,weights=h)/n;cls=np.bincount(k[n>1],weights=avg[n>1])/np.bincount(k[n>1]);show('balanced',100*(W@cls)/25)
    for name,t in [('drawing',V-D),('source',D-B),('class',B-O)]:
        show(name+' pp^2',t*10000);show(name+' pct',100*t/tot)
    np.testing.assert_allclose(V-D+D-B+B-O,tot,atol=1e-12)
