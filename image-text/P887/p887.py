from pathlib import Path
import hashlib,sys,numpy as np
k=int(sys.argv[1]);f=Path('p885.npz');sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();assert sha(f)==['3a10679c376312369d2e1e4c2ea72d3e4a1c0dde35209ea601dd37872d412f25','413f3f3e05782411cc72732b3aa18033bcec8388d1f3792441351b77d2763da8'][k]
a=np.load(f);ids=a['ids'];Y=ids//16;ap=a['ap'];r=a['rank'];assert np.array_equal(Y,np.sort(Y)) and np.all(np.sort(r)==np.arange(1328));v=np.zeros((83,3,3,1328))
for c in np.unique(Y):
 ok=np.arange(1328)//16==c;R=r[Y==c].astype('i4');p=R[...,ok]+1;b=R[...,~ok]+1
 err=b[...,None,:]<p[...,None];m=err.sum(1);l=(err/p[...,None]).sum(1)/48
 v[c,0][:,~ok]=l.sum(2).mean(0);v[c,1][:,~ok]=(l*((m-1)/2)).sum(2).mean(0)
 v[c,2][:,ok]=1/16-l.sum(3).mean(0)
 assert np.max(abs(v[c,2].sum(1)-ap[Y==c].mean((0,1),dtype=float)))<2e-6
 assert np.max(abs(v[c,0].sum(1)+v[c,2].sum(1)-1))<1e-8
np.save('exposure887.npy',v);np.savez_compressed('p887.npz',ids=ids,check=v.sum(-1),code=sha(Path(__file__)),cache=sha(Path('exposure887.npy')),source=sha(f));print('done')
