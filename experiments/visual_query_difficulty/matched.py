"""P214. All pairs within source, unweighted source means within class."""
from check import *
y,g,clip,fp,X=load()
a=[]
for s in rd(P/'validation.json')['shards']:
    for f in sorted((P/'segments'/str(s['shard'])).glob('*.npz')):
        with np.load(f) as z: a.append(z['ap_all'][:,[8,17]].astype(float)*100)
base,new=np.vstack(a).T
assert np.allclose(new-base,X[:,0])
res={};buckets=np.split(np.argsort(g),np.cumsum(np.bincount(g))[:-1])
for name,q in [('CLIP',clip),('FP',fp)]:
    for cut in (None,1):
        groups=[[]for _ in range(25)];n=0
        for ix in buckets:
            i,j=np.where(q[ix,None]<q[ix][None,:]);i,j=ix[i],ix[j]
            if cut is not None:
                keep=abs(base[i]-base[j])<=cut;i,j=i[keep],j[keep]
            if not len(i):continue
            n+=len(i);groups[y[i[0]]].append([(v[i]-v[j]).mean() for v in [q,base,new,X[:,0],X[:,1],X[:,2]]])
        assert all(groups);m=np.stack([np.mean(h,0)for h in groups]);assert np.allclose(m[:,2]-m[:,1],m[:,3]);b=np.quantile(W@m/25,[.025,.975],axis=0);up=(m>0).sum(0)
        key=name+('_matched' if cut else '_all');res[key]=dict(n=n,counts=list(map(len,groups)),mean=m.mean(0).tolist(),ci=b.tolist(),up=up.tolist(),passed=bool(b[0,3]>0 and up[3]>=17),byclass=m.tolist());print(key,n,sum(map(len,groups)),np.round(m.mean(0),4),np.round(b[:,3],4),up[3])
obj=dict(results=res,columns=['proxy','Best202','ProfileP','gain','late','within'],script=sha(Path(__file__)),plan=sha(out/'matched.md'),input=sha(P/'validation.json'))
f=out/'matched.json';b=(json.dumps(obj,indent=2,allow_nan=False)+'\n').encode()
if f.exists():assert f.read_bytes()==b
else:f.write_bytes(b)
