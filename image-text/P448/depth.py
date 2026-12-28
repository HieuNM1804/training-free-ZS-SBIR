"""Post hoc rank attribution of the positive-name effect. No new inference."""
from audit import *
rows=[['ext','rank_source','cut','n_visible','n_group','group_effect','full_delta','lo','hi','proj','frac_of_effect']]
for k in [0,1]:
 b=np.load(A.parent/f'P376/{k}.npz');a=np.load(A.parent/f'P445/{k}.npz');z=np.load(A/f'{k}.npz');s=z['sel'];y=z['y'];D=b['scores'][:,k,0].astype(float)*100
 assert np.array_equal(s,a['sel']) and np.array_equal(y,b['y'])
 r=b['ranks'][s];m=(a['delta'][:,1,0]>1e-12)&(r[:,0]>32)&(z['w'][s]>=0);ii=s[m];g=z['scores'][m,32].astype(float)*100-D[ii]
 assert len(ii)==[1463,1449][k] and (r[m]>0).all()
 for name,rr in [('DD',r[m,0]),('any_P376',r[m].min(1))]:
  for cut in (32,128,512,1024,2048,4096,8192,16384,32875):
   v=rr<=cut;d=np.zeros_like(D);d[ii[v]]=g[v]
   row=[k+1,name,cut,v.sum(),len(v),d.sum()/len(ii),*ci(d,y)[:3],D.mean()+d.mean(),d.sum()/g.sum()]
   rows.append(row)
   if name=='any_P376':print(k+1,cut,v.sum(),np.round(row[-5:],3))
table(A/'depth.csv',rows)
