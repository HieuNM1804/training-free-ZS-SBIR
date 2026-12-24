"""P124, secondary analysis, empirical query-weighted AP, paired class uncertainty."""
from pathlib import Path
import numpy as np,json,hashlib
D=Path('ket-qua/anh-anh/P124');p=Path(__file__).parent
h=np.concatenate([np.load(D/f'obs{i}.npz')['hist'] for i in (0,1)])
y=h[:,0].astype(int); n=np.bincount(y); z=np.stack([np.bincount(y,weights=t) for t in h.T],1)
S=np.vstack([np.ones(25),1-np.eye(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
A=z[:,5]-z[:,7];B=z[:,6]-z[:,8];C=z[:,7]-z[:,8];np.testing.assert_allclose(A-B+C,z[:,5]-z[:,6]);res={}
for name,v in [('fixed',A),('new_errors',-B),('still_wrong_change',C),('net',A-B+C),('NP',n-z[:,5]),('Qfix',n-z[:,6])]:
 u=100*(S@v)/(S@n);d=[u[0],*np.percentile(u[26:],[2.5,97.5]),min(u[1:26]),max(u[1:26])];print(name,np.round(d,5),int((v>0).sum()));res[name]=dict(mean_ci_loo=d,by_class=(100*v/n).tolist())
assert abs(res['net']['mean_ci_loo'][0]-3.13123977)<1e-5
for name,v in [('hits_delta',z[:,9]-z[:,10]),('net_fixed',z[:,1]-z[:,2])]:print(name,int(v.sum()),int((v>0).sum()))
m=np.load(D/'class_head.npy').sum(3);print(m.shape);print('positive S, C, I on old', (m[1:,:,0,0]>0).sum(1));print('classes meanI negative both',(m[3,:,:,0]<0).all(1).sum());print('tangent sign S each set',np.sum(m[1,:,0,:]>0,axis=0));print('marginS range',m[1,:,0,0].min(),m[1,:,0,0].max())
f=D/'ap_posthoc.json';b=json.dumps(res,indent=2).encode();assert not f.exists() or f.read_bytes()==b;f.write_bytes(b)
