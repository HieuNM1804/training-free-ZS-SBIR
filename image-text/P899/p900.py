import hashlib,numpy as np
from pathlib import Path
sha=lambda x:hashlib.sha256(Path(x).read_bytes()).hexdigest()
a=np.load('p899.npz');assert sha('r899.npy')==str(a['rank']);ix=np.load('r899.npy');lab=a['lab'];y=a['y'];C=len(np.unique(y));N=len(lab);assert ix.shape==(40*C,2,6,200) and (np.bincount(y)==40).all()
out=[]
for m in range(2):
 A=np.array([[np.bincount(ix[y==c,m,j].ravel(),minlength=N)/40 for c in range(C)] for j in (0,3,5)])
 assert not m or (A*(np.arange(C)[:,None]==lab)).sum()==0
 out.append(A)
np.savez_compressed('p900.npz',counts=np.rint(np.array(out)*40).astype('uint8'),code=sha(__file__),source=sha('p899.npz'));print('done')
