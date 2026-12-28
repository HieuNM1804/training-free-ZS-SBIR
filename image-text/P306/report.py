from audit import *
rows=[['split','group','n','DD','top1','random','specific','oracle','fraction','half_margin','lo','hi','sameclass','top1_sameclass','regret_wrong','regret_right']]
classes=[['split','class','DD','top1','specific','oracle','sameclass']]
for k in [0,1]:
 t=np.load(A.parent/'P301'/f'{k}.npz');z=np.load(A.parent/'P302'/f'{k}.npz');r=np.load(A.parent/'P289'/str(k)/'rank289.npz')['q'];y=z['y'];n=len(y);assert np.array_equal(y,t['y']);h=t['h'];truth=t['w'][y];dd=z['x'][:,:,0].astype('f8').mean(0)*100;ap=z['ap'];u=ap[:,h,y[:,None]].astype('f8')*100
 s=ap.max(-1)[:,h].argmax(-1);c=ap.argmax(-1)[:,h];a=np.arange(n);f=np.arange(2)[:,None];target=u.argmax(-1);best=u[::-1][f,a,target];chosen=u[::-1][f,a,s];hit=c[f,a,s]==y;h0=c[:,:,0]==y
 assert np.allclose(best,z['x'][:,:,3]*100,atol=1e-5)
 b=u[:,:,0].mean(0);o=best.mean(0);m=chosen.mean(0);delta=m-(b+o)/2
 for tag,g in [('all',np.ones(n,bool)),('in',(r>0)&(r<=32)),('out',r>32),('tail',r>512),('missing',r<0)]:
  gap=best-chosen;ii=hit[:,g];v=[k+1,tag,int(g.sum()),dd[g].mean(),b[g].mean(),u[:,g,:].mean(),m[g].mean(),o[g].mean(),(m-b)[g].mean()/(o-b)[g].mean(),*ci(delta[g],y[g])[:3],100*ii.mean(),100*h0[:,g].mean(),gap[:,g][~ii].sum()/ii.size,gap[:,g][ii].sum()/ii.size];rows.append(v);print(k+1,tag,np.round(v[2:],3))
 names=json.loads((A.parent/'P288/rank288a'/str(k)/'done.json').read_text())['names']
 for ic,name in enumerate(names):
  g=y==ic;classes.append([k+1,name,dd[g].mean(),b[g].mean(),m[g].mean(),o[g].mean(),100*hit[:,g].mean()])
table(A/'specificity.csv',rows);table(A/'classes.csv',classes)
