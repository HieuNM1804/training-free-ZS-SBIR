from audit import *
rows=[['split','group','n','DD','scale','axis','both','avgscale','L','H','avgaxis','lo','hi','gain','mass','ratio']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');a=np.load(A.parent/f'P301/{k}.npz');b=np.load(A.parent/f'P325/{k}.npz');y=z['y'];r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];assert np.array_equal(y,a['y']) and np.array_equal(y,b['y']);assert np.array_equal(z['ap'][[0,3]],b['ap']) and np.array_equal(z['h'],b['h']);w=a['w'][y];d,s,v,c=z['ap'].astype('f8')*100;scale=(s-d+c-v)/2;axis=(v-d+c-s)/2;assert np.allclose(scale+axis,c-d);old=(a['h']==w[:,None]).any(1);hit=(z['h']==w[:,None]).any(1)
 for tag,g in [('all',r!=0),('covered',r>0),('enter',~old&hit),('leave',old&~hit),('in',old&hit),('out',~old&~hit&(r>0)),('tail',r>512),('missing',r<0)]:
  row=[k+1,tag,g.sum(),*[m[g].mean() for m in (d,s,v,c)],*ci(scale[g],y[g])[:3],*ci(axis[g],y[g])[:3],(c-d)[g].mean(),(c-d)[g].sum()/len(y),z['c'][g].mean()];rows.append(row);print(k+1,tag,np.round(row[2:],4))
table(A/'effects.csv',rows)
