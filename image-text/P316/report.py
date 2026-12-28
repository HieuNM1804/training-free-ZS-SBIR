from audit import *
rows=[['split','group','n','DD','base','name_only','others_only','protected','target','name','others','protect_gain','plo','phi','vs_name','lo','hi','target_gain','tlo','thi']]
for k in (0,1):
 a=np.load(A/f'{k}mass316.npz');y=a['y'];x=a['x'];b=np.load(A.parent/f'P315/{k}mass315.npz');r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];assert np.array_equal(y,b['y']) and np.array_equal(x[:,:,6:],b['x'][:,:,4:]);u,t,o,v,h,d=100*x[:,:,:6].astype(float).mean(0).T;lit=(t-u+v-o)/2;other=(o-u+v-t)/2;assert np.all(lit[(r<0)|(r>32)]==0);assert np.array_equal(x[0,:,5],x[1,:,5]);assert abs(d.mean()-[76.251,74.527][k])<.002
 for tag,g in [('all',r!=0),('in',(r>0)&(r<=32)),('out',r>32),('tail',r>512),('missing',r<0)]:
  row=[k+1,tag,g.sum(),*[z[g].mean() for z in (d,u,t,o,v,h,lit,other)],*ci((v-u)[g],y[g])[:3],*ci((other-lit)[g],y[g])[:3],*ci((h-v)[g],y[g])[:3]];rows.append(row);print(k+1,tag,np.round(row[2:],3))
table(A/'full.csv',rows)
