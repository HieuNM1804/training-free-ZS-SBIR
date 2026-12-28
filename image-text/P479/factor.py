from pathlib import Path
import numpy as np,sys,json,hashlib
k=int(sys.argv[1]);n=(14179,12694)[k];m=json.loads(Path('encoded.json').read_text());assert n==m['nq']
z=np.load('siblings479.npz');q=np.load('p478.npz');assert str(q['qsha'])==str(z['qsha'])==m['qsha']
i=z['idx'].astype(int);j=z['alt'].astype(int);assert (j[:,0]==i).all()
x=np.memmap('posterior_q.bin','<f4','r',shape=(n,32875));w=q['h'][i].astype(int);valid=j>=0
p=x[j[:,:,None],w[:,None,:]].copy();p[~valid]=0;assert np.array_equal(p[:,0],q['p'][i]) and np.all(p[valid]>0)
np.savez_compressed('p479.npz',p=p,idx=i,sha=hashlib.sha256(Path('siblings479.npz').read_bytes()).hexdigest());print('done',p.shape)
