from audit import *
rows=[['split','group','n','base','early','phase','late','both','interp','direct','via_cls','interaction','lo','hi','early_minus_phase','lo1','hi1','early_minus_interp','lo2','hi2']]
for k in range(2):
 p=A/'flow272a'/str(k)
 if not(p/'checksums.json').exists():continue
 m,y,x=read(p);a,b,u=read(A.parent/f'P260/grid260a/{k}');assert np.array_equal(y,b) and all(m[i]==a[i] for i in ['indices','gallery','psha','model','qsha'])
 e=x[:,3,0]-u[:,3,0];assert abs(e.mean())<.01
 _,v,w=read(A.parent/f'P261/word261a/{k}');assert np.array_equal(v,y);ap=x[:,:,0];base,early,phase,late,both,interp=ap[:,1:].T
 print('equivalence',np.mean(abs(both-base)),np.max(abs(both-base)),np.max(abs(e)))
 for label,mask in [('all',y>=0),('large_correctable',w[:,5:,0].max(1)-w[:,1,0]>20),('hard',w[:,1,0]<25),('easy',w[:,1,0]>=90)]:
  def get(z):return ci(z[mask],y[mask])[:3]
  row=[k+1,label,mask.sum(),*ap[mask,1:].mean(0),get(early-both)[0],get(late-both)[0],*get(phase-early-late+both),*get(early-phase),*get(early-interp)];rows.append(row);print(row[:3],np.round(row[3:],2))
if len(rows)>1:table(A/'factorial.csv',rows)
