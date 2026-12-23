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
for i in [1,2]:
    print('XD' if i==1 else 'XP');out=[]
    for a in range(25):
        vals=[];r0=[];r1=[]
        for b in range(25):
            if a==b:continue
            A=c[0][:,gl==b];B=A-c[i][:,gl==b];other=(np.arange(25)!=a)&(np.arange(25)!=b)
            h,j=A[other].mean(0),B[other].mean(0);v=B[a]
            vals.append([v.sum(),tail(h)@v,tail(j)@v,tail(h)@A[a],A[a].sum()])
            for arr,x,z in [(r0,A[a],h),(r1,v,j)]:arr.append([x-x.mean(),z-z.mean()])
        out.append([*(np.sum(vals,axis=0)*100),*[np.corrcoef(np.hstack(t))[0,1] for t in [r0,r1]]])
    v,h,j,z,c0,base,cor=np.array(out).T
    assert np.allclose(v,[100*(ap[y==l,i]-ap[y==l,0]).mean() for l in range(25)])
    for k,t in [('base loss',c0),('loss in high XX',z),('total',v),('high XX',h),('rest XX',v-h),('excess XX',h-.1*v),('majority XX',h-.5*v),('high delta',j),('rest delta',v-j),('excess delta',j-.1*v),('majority delta',j-.5*v),('base correlation',base),('delta correlation',cor)]:show(k,t)
