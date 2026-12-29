from audit import *
w=json.loads(Path('../P717/names.json').read_text());r=[['split','sample','arm','map','vs_short','lo','hi','wins','nc','vs_long','long_lo','long_hi','vs_shuffle','shuffle_lo','shuffle_hi']];a=[['split','domain','metric','short','long','D','shuffle','long_short','lo','hi','D_long','lo2','hi2']];t=[['split','domain','word','auc0','auc1','tp0','tp1','tpD','fp0','fp1','mean_true_change','bias']]
for k in (0,1):
 z=np.load(f'p727{k}.npz');p=np.load(f'p726{k}.npz');assert all(np.array_equal(z[x],p[x]) for x in ['idx','extra','classes','y','bank','model']);assert z['checks'].max()<5e-5; y=z['y'];n=len(z['idx']);m=z['ap'].astype('f8')*100;e=abs(m[:,:2]-p['ap'][:,:2]*100);print('checks',k,e.mean(),e.max(),z['checks']);assert e.mean()<.01
 for g,ix in [('pilot',slice(n)),('repeat',slice(n,None))]:
  x=m[ix];c=y[ix]
  for j,key in enumerate(z['names']):
   v=[k+1,g,key,x[:,j].mean(),*ci(x[:,j]-x[:,0],c)[:5],*ci(x[:,j]-x[:,1],c)[:3],*ci(x[:,j]-x[:,3],c)[:3]];r.append(v);print(k+1,g,key,np.round(v[3:7],3),np.round(v[9:],3)if j==2 else '')
 C=[x.replace('_',' ')for x in z['classes']];i=np.array([j for j,x in enumerate(C) if x in w]);l=np.array([w.index(C[j]) for j in i])
 for g in ('sketch','fresh','photo'):
  u=z[g][i,l].astype('f8');assert np.isfinite(u).all() and abs(u[:,1,0]-u[:,2,0]).max()<.0001
  for h,key in enumerate(['auc','tp','fp','logit']):
   x=u[:,:,h]*(90 if h==3 else 100);v=[k+1,g,key,*x.mean(0),*ci(x[:,1]-x[:,0],i)[:3],*ci(x[:,2]-x[:,1],i)[:3]];a.append(v);print(g,key,np.round(v[3:],3))
  for j,b in enumerate(l):
   x=u[j];t.append([k+1,g,w[b],*x[:2,0],*x[:3,1],*x[:2,2],90*(x[1,3]-x[0,3]),90*z['bias'][int(g=='photo'),b]])
table(A/'results727.csv',r);table(A/'diagnostic727.csv',a);table(A/'terms727.csv',t)
