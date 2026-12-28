from pathlib import Path
import json,numpy as np
m=json.loads(Path('encoded.json').read_text());x=np.fromfile('features.bin','<f4').reshape(m['nq'],11,50,2).astype(float)
t,u=x[...,0],x[...,1];o=u-t*t;v=2*t+t*t;r=-2*t-u
assert np.isfinite(x).all() and o.min()>-1e-5 and np.max(abs(r+o+v))<1e-8
proj=np.stack([100*(t<0),100*(r>0),o,v,o-v,t,r,100*(o>v)],-1)
np.savez_compressed('p408.npz',cls=proj[:,:,0],patch=proj[:,:,1:].mean(2),bounds=np.stack([r[:,:,1:].min(-1),r[:,:,1:].max(-1)],-1))
print('done',x.shape,o.min(),flush=True)
