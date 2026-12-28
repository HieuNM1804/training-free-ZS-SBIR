from audit import *
rows=[['split','group','n','valid','DD','affine','delta','lo','hi','won','C','above50','L','H']]
for k in [0,1]:
 a=np.load(A/f'{k}.npz');z=np.load(A.parent/f'P302/{k}.npz');h=a['h'];y=z['y'];r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];assert np.array_equal(h,np.load(A.parent/f'P301/{k}.npz')['h']);assert np.isfinite(a['s']).all();v=z['ap'].argmax(-1)[:,h];good=(v==y[:,None]).reshape(2,len(y),4,8);mask=good[...,None]&~good[...,None,:];n=mask.sum((0,2,3,4))
 def wins(s):
  d=s[...,None]-s[...,None,:];return 100*((.5+.5*np.sign(d))*mask).sum((0,2,3,4))/n.clip(1)
 base=wins(-np.arange(8));m=wins(a['s'].reshape(len(y),4,8))
 for tag,g in [('all',r!=0),('in',(r>0)&(r<=32)),('out',r>32),('tail',r>512),('missing',r<0)]:
  ok=g&(n>0);row=[k+1,tag,g.sum(),ok.sum(),base[ok].mean(),m[ok].mean(),*ci((m-base)[ok],y[ok])[:5],*ci(m[ok]-50,y[ok])[:3]];rows.append(row);print(k+1,tag,np.round(row[2:],3))
table(A/'affine.csv',rows)
