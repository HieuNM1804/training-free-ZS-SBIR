from audit import *
rows=[['split','effect','delta','lo','hi','wins','C','plus','minus']]
for k in range(2):
 z=np.load(A/f'{k}.npz');old=np.load(A.parent/f'P412/{k}.npz');y=z['y'];s=z['scores'][:,k].astype(float)*100
 paired=np.load(A/f'pair{k}.npz');rowswap=np.load(A/f'row{k}.npz')
 assert all(np.array_equal(y,x['y']) for x in (paired,rowswap,old))
 assert not rowswap['offsets'].any() and not paired['bank_delta'].any()
 trace=np.load(A/f'trace{k}.npz');t=trace['trace']
 assert np.array_equal(paired['scores'],trace['scores']) and not trace['bank_delta'].any()
 assert not t[:,[0,5]].any() and np.isfinite(t).all()
 assert np.array_equal(paired['scores'][:,:,2],old['scores'][:,:,2])
 assert np.array_equal(paired['scores'][:,:,4],z['scores'][:,:,4])
 assert np.array_equal(rowswap['scores'][:,:,2],rowswap['scores'][:,:,4])
 assert np.array_equal(paired['hit'][:,2],paired['hit'][:,4])
 assert (t[:,1]>0).any() and not np.any((t[:,1]==0)&(t[:,2]>0))
 print('differing rows by operation',np.count_nonzero(t,axis=0),'max',t.max(0))
 assert np.array_equal(old['scores'][:,:,0],z['scores'][:,:,0]) and np.array_equal(old['hit'][:,2],z['hit'][:,4])
 assert np.array_equal(old['scores'][:,1:,2],z['scores'][:,1:,4])
 basep=paired['scores'][:,:,2].astype(float); drift={}
 for role,scores in [('P412',old['scores'][:,:,2]),('P414',z['scores'][:,:,4]),('rows',rowswap['scores'][:,:,2])]:
  delta=np.abs(basep-scores)*100;drift[role]=[int(np.count_nonzero(delta)),float(delta.mean()),float(delta.max())]
 print('split',k+1,'pair vs old',drift);(A/f'drift{k}.json').write_text(json.dumps(drift))
 assert np.max(np.abs(old['scores'][:,0,2]-z['scores'][:,0,4]))*100<.001
 q,base,L,D,M,P,R=s.T
 a=(L-q+M-D)*.5;b=(D-q+M-L)*.5
 assert np.allclose(a+b,M-q)
 for name,t in [('length_original_endpoint',a+(old['scores'][:,k,2].astype(float)*100-M)/2),('length',a),('direction',b),('length-direction',L-D),('interaction',M+q-L-D),('length-perm',L-P),('rebuild',R-q)]:
  row=[k+1,name,*ci(t,y)];rows.append(row);print(k+1,name,np.round(row[2:5],5))
table(A/'parts.csv',rows)
