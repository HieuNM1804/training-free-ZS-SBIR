from audit import *
w=json.loads(Path('names.json').read_text());rows=[['split','domain','metric','change','lo','hi','wins','nclass']];rr=[['split','domain','class','n','lost','won','rivals_after_loss']]
for i in [0,1]:
 z=np.load(f'p719{i}.npz');p=np.load(f'p718{i}.npz');mask=np.where(z['ids']>=0)[0];assert all(np.array_equal(p[k],z[k])for k in ('bank','ids','cls','pn','qn'))
 for k in ['q','p','q-p']:
  d=z['qd']-z['pd'] if k=='q-p'else z[k+'d'];assert np.allclose(d[:,0]-d[:,1],d[:,2]);print(i,k)
  for j,n in enumerate(['target_minus_others','rival_minus_others','margin','lost','won','rival_change','target_raw','rival_raw']):
   r=[i+1,k,n,*ci(d[:,j],mask)[:5]];rows.append(r)
   if j<5:print(n,np.round(r[3:6],4))
  if k=='q-p':continue
  assert np.allclose(d[:,4]-d[:,3],p[k][:,1,0]-p[k][:,0,0],atol=1e-6)
  for h,c in enumerate(mask):
   r=z[k+'rival'][h];N=z[k+'n'][h];assert round(d[h,3]*N)==r.sum();s=[i+1,k,z['cls'][c],N,r.sum(),round(d[h,4]*N),[(w[m],int(r[m])) for m in np.argsort(-r)[:4] if r[m]]];rr.append(s)
   if k=='q'and r.sum()>=8: print(s)
table(A/'margin719.csv',rows);table(A/'rivals719.csv',rr)
