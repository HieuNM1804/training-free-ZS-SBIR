from .role_leader_report import d,p,sha,np,r,y,ci

def report():
 a,b=[np.load(d/f'role_{k}project.npz') for k in 'bn'];rows=[]
 for j,z in enumerate([a,b]):
  assert z['ref']==sha(d/'native_support.npz') and z['code']==sha(p.with_name('role_bproject.py')) and z['dev']==str(j)
  assert z['ev']==r['ev'] and z['ck']==r['ck'] and z['err']<1e-10
  assert z['g']==np.load(d/'role_bleader.npz')['trace'] and z['q']==a['q']
 print('AP, AUC, outside B W Z, same class distance squared, other, difference')
 for j,name in enumerate(['pre','ln','retained','null','random512','random256','CLIP']):
  l=str(j);A=a[l];B=b[l];assert np.array_equal(A[:,:2],B[:,:2]);M=a['D'+l];assert np.array_equal(M,b['D'+l])
  X=np.c_[A,B[:,2]];assert X.shape==(14179,5) and np.isfinite(X).all();rows.append(X)
  same=M.diagonal().mean();other=(M.sum()-M.trace())/600
  print(name,*('%.6f'%i for i in [*list(100*X.mean(0)),same,other,other-same]))
 for j,k in [(3,5),(2,4),(2,1),(2,6),(0,1)]:
  for l in range(5):ci(f'{j} vs {k} col{l}',rows[j][:,l],rows[k][:,l])
if __name__=='__main__':report()
