from audit import *
rows=[['split','method','set','n','dd','effect','dd_without','effect_without','dd_control','effect_control','diff','L','H','interaction','lo','hi']]
for k in range(2):
 z=np.load(A/f'{k}.npz');ref=np.load(A.parent/f'P330/{k}.npz');y=z['y'];w=np.load(A.parent/f'P301/{k}.npz')['w'][y];r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];x=z['ap'].astype('f8')*100
 assert np.array_equal(z['label'],w) and np.array_equal(y,ref['y']) and np.array_equal(z['ap'][:3],ref['ap'][:3]) and np.isfinite(x).all()
 assert (x[:3,w<0]==x[3:6,w<0]).all() and (x[:3,w<0]==x[6:,w<0]).all()
 for j in (1,2):
  d=x[j::3]-x[::3]
  for tag,g in [('covered',w>=0),('deep',r>512),('in32',(r>0)&(r<=32)),('missing',w<0)]:
   row=[k+1,['','axis','P330'][j],tag,g.sum(),*np.stack((x[::3,g].mean(1),d[:,g].mean(1)),1).ravel(),*ci((d[1]-d[0])[g],y[g])[:3],*ci((d[1]-d[2])[g],y[g])[:3]];rows.append(row)
   if tag in ['covered','deep','in32']:print(*[round(t,3) if isinstance(t,float) else t for t in row])
table(A/'interaction.csv',rows)
