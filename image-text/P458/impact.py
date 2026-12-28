from audit import *
rows=[['split','eligibility','n','positive','points','lo','hi','oracle_map','shortfall','min_perfect_additions']]
for k in (0,1):
 def loadn(n):return np.load(A.parent/f'P{n}/{k}.npz')
 b=loadn(376);a=loadn(445);z=loadn(448);v=np.load(A/f'rank{k}.npz');s=z['sel'];y=z['y'];D=b['scores'][:,k,0].astype(float)*100
 assert np.array_equal(s,a['sel']) and all(np.array_equal(y,f['y'])for f in (a,b,v))
 assert str(z['qsha'])==str(v['qsha']) and np.array_equal(z['w'],v['w']) and np.array_equal(z['dd'],b['scores'][s,k,0])
 r=b['ranks'][s];m=(a['delta'][:,1,0]>1e-12)&(r[:,0]>32)&(z['w'][s]>=0);ii=s[m];g=z['scores'][m,32].astype(float)*100-D[ii]
 assert len(ii)==[1463,1449][k] and (r[m]>0).all()
 u=v['res'][ii,y[ii],4];visible=r[m].min(1)<=512;ok=u<=32
 for name,mask in [('P458_32',ok),('P458_32_deep',ok&~visible),('any_P376_512',visible),('P376_512_or_P458_32',visible|ok),('full_group',np.ones(len(ii),bool))]:
  d=np.zeros_like(D);d[ii[mask]]=np.maximum(g[mask],0);est=D.mean()+d.mean();needed=max(0,80-est)
  tail=np.cumsum(np.sort(np.maximum(g[~mask],0))[::-1])/len(D)
  num=0 if needed==0 else np.searchsorted(tail,needed)+1
  row=[k+1,name,int(mask.sum()),int((d>0).sum()),*ci(d,y)[:3],est,needed,num];print(*row[:4],np.round(row[4:-1],5),num);rows.append(row)
table(A/'impact.csv',rows)
