import numpy as np, gzip,base64
u=np.frombuffer(gzip.decompress(base64.b64decode(__pairs__)),dtype='u2').reshape(-1,2)
rr=[]
for i in ['00','01','10','11']:
 m=np.load('near'+i+'.npy');assert np.array_equal(m[:,0],np.arange(32875))
 for a,b in (u.T,u.T[::-1]):
  result=m[a]==b[:,None];rr.append(np.where(result.any(1),result.argmax(1),101))
np.save('wordrank.npy',np.stack(rr,1).astype('u1'))
