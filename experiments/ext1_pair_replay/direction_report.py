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
assert sha(d/'direction-plan.md')=='68e693a4f66fb2fcfdbfcc5320469ad85a078fc53d1aa51a87dc867925d6da6e'
assert sha(d/'direction.npz')=='8600f83408ce78220f79f20c3aaf1128087f4e84d4b032176ba4bf01bffd430a'
U=np.load(d/'direction.npz');assert U['ref']==sha(src) and U['code']==sha(here.with_name('direction.py')) and U['err']<1e-9 and U['bl']==old['bl'] and np.array_equal(U['cache'],old['cache'])
print('error norm',U['err'],U['norm'])
for i in [1,2]:
    control=U['ctrl'];print('XD' if i==1 else 'XP');out=[];ties=cnt=0;rng=np.random.default_rng(42)
    for a in range(25):
        vals=[]
        for b in range(25):
            if a==b:continue
            A=c[0][:,gl==b];B=A-c[i][:,gl==b];other=(np.arange(25)!=a)&(np.arange(25)!=b)
            h,j=A[other].mean(0),B[other].mean(0);v=B[a];e=energy[gl==b]
            perm=rng.permutation(len(h));idx=perm[np.argsort(h[perm],kind='stable')]
            ties+=len(h)-len(np.unique(h));cnt+=len(h)
            groups=np.zeros((5,len(h)));signals=[j,e,U['z'][gl==b],U['base'][gl==b],control[other][:,gl==b].mean(0)]
            for ind in np.array_split(idx,10):
                for z,x in enumerate(signals):groups[z,ind]=tail(x[ind])
            assert np.allclose(groups.sum(1),.1*len(h))
            vals.append((groups-.1)@np.stack([v,A[a],h],1))
        out.append(np.sum(vals,axis=0)*100)
    print('ties',ties,cnt);o=np.array(out)
    for k,name in enumerate(['other','energy','fixed','base','mean']):
        for m,t in enumerate(['delta','base','base other']):show(name+' '+t,o[:,k,m])
    for z in (2,3,4):show(str(z)+' minus half cross',o[:,z,0]-.5*o[:,0,0])
