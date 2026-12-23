from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
ref=d/'paired_blocks.npz';old=np.load(ref);src=d/'role.npz';r=np.load(src)
assert sha(src)=='1398b8a7440cffab172ef103ba527376a38ee61b78e399d1fea179178157f33a' and sha(ref)==r['ref']
assert sha(d/'role-plan.md')=='79f777f2181d91939558a6189d03caa3338447ab33c42247a756cbbba38d9b63'
assert r['code']==sha(here.with_name('role.py')) and r['bl']==old['bl'] and np.array_equal(r['cache'],old['cache'])
y,g=r['y'],r['gl'];row,col=r['row'],r['col']
assert row.shape==(14179,4,2) and col.shape==(17100,4,2) and np.array_equal(y,np.load(d/'ref-bilinear-base.npz')['class_id'])
assert all(((s>=0)&(s<=1)).all() for s in (row,col))
assert np.allclose(r['np_'],np.load(d/'blockprobe.npz')['aux'][:,1])
for s,t in [(row[:,:3],old['x'][:,[0,1,3]]),(row[:,3],np.load(d/'blockprobe.npz')['x'][:,2])]:
    e=abs(s-t).max();print('row reference error',e);assert e<1e-6
N=np.bincount(y);W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(name,v):
    a=(W@(N*v))/(W@N)*100;b=W@v*4
    def ci(t):return ' '.join('%.5f'%x for x in (t[0],*np.quantile(t[1:],[.025,.975])))
    print(name,ci(a),int((v>0).sum()),'equal',ci(b))
def mean(t,z):return np.stack([t[z==i,:,0].mean(0,dtype=float) for i in range(25)]).T
R=mean(row,y);C=mean(col,g)
for j in (3,1):
    a=R[j]-R[2];b=C[1]-C[3 if j==3 else 2];print('unit' if j==3 else 'raw')
    for name,v in [('a',a),('b',b),('photo',(a+b)/2),('candidate',(a-b)/2),('row photo',R[j]-R[0]),('row sketch',R[2]-R[0]),('col photo',C[1]-C[0]),('col sketch',C[3 if j==3 else 2]-C[0])]:show(name,v)
show('row normalized minus raw',R[3]-R[1]);show('column normalized minus raw',C[3]-C[2])
