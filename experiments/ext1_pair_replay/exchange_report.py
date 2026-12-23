from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
ref=d/'blockprobe.npz';old=np.load(ref);src=d/'hub.npz';r=np.load(src)
assert sha(src)=='462df9d65107a68c7a020f0ac216d3a465eaecf4f828967a15020567e1f32baa' and sha(ref)==r['ref']
assert sha(d/'hub-plan.md')=='337681b6814588517e0db8a6cffdf7ee7f6bcbc7a62655a199388fb73a8f61c3'
assert r['code']==sha(here.with_name('hub.py')) and r['bl']==old['bl'] and np.array_equal(r['cache'],old['cache'])
assert sha(d/'role.npz')=='1398b8a7440cffab172ef103ba527376a38ee61b78e399d1fea179178157f33a'
gl=np.load(d/'role.npz')['gl'];y=np.load(d/'role.npz')['y'];c=r['cost'];ap=r['ap'];N=np.bincount(y)
err=abs(ap-old['x'][:,[0,2,4],0]).max();print('AP error',err);assert err<1e-6
assert c.shape==(3,25,17100) and c.min()>=0
for l in range(25):
    assert c[:,l,gl==l].max()==0
    np.testing.assert_allclose(c[:,l].sum(1),1-ap[y==l].mean(0),atol=1e-9)
W=np.vstack([N,np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)*N]);W=W/W.sum(1,keepdims=True)
def show(name,v):
    t=W@v
    print(name,*np.round([t[0],*np.quantile(t[1:],[.025,.975])],6),int((v>0).sum()))
def tail(v):
    k=len(v)/10;cut=np.sort(v)[-int(np.ceil(k))]
    return (v>cut)+(v==cut)*((k-(v>cut).sum())/(v==cut).sum())
assert sha(d/'hub_control-plan.md')=='9daed88ebf64ba81fd2ea5d373115289884e11cfca5efaf7a3650e7b44437f60'
energy=1-np.load(d/'role.npz')['np_'].astype(float)**2
assert sha(d/'exchange-plan.md')=='75c43fd416683644766a7b67864dad8d86fe8bb588fd2a30b50cdaaff18be20b'
assert sha(d/'exchange.npz')=='091c871f0028f2abb1cc961f1802ffdeee7f7dfe2fe05aae25e72417d96ee0af'
U=np.load(d/'exchange.npz');assert U['ref']==sha(src) and U['code']==sha(here.with_name('exchange.py')) and U['err']<1e-12 and U['bl']==old['bl'] and np.array_equal(U['cache'],old['cache'])
print('max cost error',U['err']);net=U['net']
np.testing.assert_allclose(net.sum(2),(c[:1]-c[1:]).sum(2),atol=1e-12)
for i in [1,2]:
    print('XD' if i==1 else 'XP');out=[];ties=cnt=0;rng=np.random.default_rng(42)
    for a in range(25):
        vals=[]
        for b in range(25):
            if a==b:continue
            A=c[0][:,gl==b];B=A-c[i][:,gl==b];other=(np.arange(25)!=a)&(np.arange(25)!=b)
            h,j=A[other].mean(0),B[other].mean(0);v=B[a];e=energy[gl==b]
            perm=rng.permutation(len(h));idx=perm[np.argsort(h[perm],kind='stable')]
            ties+=len(h)-len(np.unique(h));cnt+=len(h)
            groups=np.zeros((4,len(h)));groups[:2]=tail(j),tail(e)
            for ind in np.array_split(idx,10):
                groups[2,ind]=tail(j[ind]);groups[3,ind]=tail(e[ind])
            assert np.allclose(groups.sum(1),.1*len(h))
            vals.append(groups[[0,2]]@np.stack([v,net[i-1,a,gl==b]],1))
        out.append(np.sum(vals,axis=0)*100)
    print('ties',ties,cnt);o=np.array(out);total=(c[0]-c[i]).sum(1)*100
    show('total',total)
    for k,name in enumerate(['raw','stratified']):
        both,actual=o[:,k].T;shift=both-actual
        for m,t in [('group',both),('redistributed',shift),('net',actual),('net minus 50% total',actual-.5*total),('shift minus half group',shift-.5*both),('net excess',actual-.1*total)]:show(name+' '+m,t)
