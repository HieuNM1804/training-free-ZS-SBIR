from audit import *
rows=[['split','group','n','base','literal_only','other_only','both','literal','other','diff','lo','hi','won','C','changed_name_pct']]
for k in [0,1]:
 a=np.load(A/f'{k}mass315.npz');y=a['y'];x=a['x'];r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];b=np.load(A.parent/f'P311/{k}mass311.npz');c=np.load(A.parent/f'P313/{k}mass313.npz');assert np.array_equal(y,b['y']) and np.array_equal(y,c['y']) and np.array_equal(a['group'],c['group']);print('control drift',abs(x[...,0]-b['x'][...,2]).max(),abs(x[...,3]-c['x'][...,2]).max());assert np.array_equal(x[...,0],b['x'][...,2]) and np.array_equal(x[...,3],c['x'][...,2]);u,t,o,v=x[:,:,:4].astype(float).mean(0).T*100;lit=(t-u+v-o)/2;other=(o-u+v-t)/2;assert np.allclose(lit+other,v-u);print('max outside',abs(lit[(r<0)|(r>32)]).max());assert np.all(lit[(r<0)|(r>32)]==0)
 for tag,g in [('all',r!=0),('covered',r>0),('in',(r>0)&(r<=32)),('out',r>32),('tail',r>512),('missing',r<0)]:
  row=[k+1,tag,g.sum(),*[d[g].mean() for d in (u,t,o,v,lit,other)],*ci((other-lit)[g],y[g])[:5],100*(lit[g]!=0).mean()];rows.append(row);print(k+1,tag,np.round(row[2:],4))
table(A/'literal.csv',rows)
