from audit import A,read,ci,table,np
names=['DD']+[f'{s}_{r}' for s in ('attention','mlp') for r in ('mean','radial','remove','reverse','alone')]
auc=[['split','names_removed','variant','n_pairs','sign_stable','auc','delta','lo','hi']]
scores=[['split','variant','mAP','delta','lo','hi','wins','C','up','down','new','lost','deep']]
for k in range(2):
 z=np.load(A/f'{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}');s=z['ap'].astype(float)*100;h=z['hit'];rank=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][m['indices']]
 assert np.array_equal(y,z['y']) and np.allclose(x[:,1,0],s[:,0],atol=.002) and np.array_equal(h[:,0],(rank>0)&(rank<=32))
 C=len(set(y));g=np.random.default_rng(42).multinomial(C,np.full(C,1/C),size=10000)
 for ex in range(2):
  r=z['rows'];r=r[r[:,2]==ex];a,b=r[::2,:2].astype(int).T;assert np.array_equal(r[::2,:2],r[1::2,:2]) and len(a)==C*(C-1)//2 and (a<b).all()
  d=r[:,8:].reshape(len(a),2,len(names)).astype(float).mean(1)*100
  weights=g[:,a]*g[:,b];boot=weights@(d-d[:,:1])/weights.sum(1,keepdims=True);L,H=np.percentile(boot,[2.5,97.5],axis=0)
  for j,role in enumerate(names):
   auc.append([k+1,ex,role,len(a),((r[:,6]>0)&(r[:,7]<0)).mean(),d[:,j].mean(),(d[:,j]-d[:,0]).mean(),L[j],H[j]])
   if ex==0:
    scores.append([k+1,role,s[:,j].mean(),*ci(s[:,j]-s[:,0],y),sum(h[:,j]&~h[:,0]),sum(h[:,0]&~h[:,j]),sum(h[:,j]&(rank>512))])
   if ex:print(k+1,role,np.round(auc[-1][4:],3),'ap',np.round(scores[-len(names)+j][2:6],3),'tail',scores[-len(names)+j][-1])
table(A/'auc.csv',auc);table(A/'scores.csv',scores)
