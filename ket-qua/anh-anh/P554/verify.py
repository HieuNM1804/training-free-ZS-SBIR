from audit import *
results=[]
for k in [0,1]:
 a=np.load(A/f'terms{k}.npz'); p=np.load(A.parent/f'P538/terms{k}.npz'); oracle=np.load(A.parent/f'P539/terms{k}.npz')
 assert np.array_equal(a['choice'][:,1],p['choice'][:,0]); assert np.array_equal(a['y'],oracle['y'])
 z=a['scores'][:,k].astype(float)*100; x=oracle['scores'][:,k].astype(float)*100
 err=abs(z[:,1:]-x[np.arange(len(z))[:,None],a['choice']+1]); print('P539 abs error max, mean',err.max(),err.mean());assert err.mean()<0.005
 _,ix=np.unique(a['y'],return_inverse=True);assert (np.bincount(ix)==40).all()
 results.append([float(err.max()),float(err.mean()),float((a['choice'][:,0]!=a['choice'][:,1]).mean()),*ci(z[:,1]-z[:,2],a['y'])]); print(results[-1])
(A/'crosscheck.json').write_text(json.dumps(results,indent=2))
