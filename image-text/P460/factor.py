from pathlib import Path
import numpy as np,json,sys
k=int(sys.argv[1]);m=json.loads(Path('encoded.json').read_text());assert m['beta']==90
n=m['nq'];q=np.memmap('posterior_q.bin','<f4','r',shape=(n,32875));e=np.load('eval.npz');w=e['w'];y=e['q'];assert len(y)==n
P=q[:,w.clip(min=0)];assert P.min()>0 and np.isfinite(P).all()
np.savez_compressed('p460.npz',p=P,w=w[y],y=y,qsha=m['qsha'],model=m['model']);print('done',n)
