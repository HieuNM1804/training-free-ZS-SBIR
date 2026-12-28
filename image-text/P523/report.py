from audit import *
rows=[['ext','n','measure','mean','lo','hi','pos','classes','gain','loss']];meta=[]
for k in range(2):
 a=np.load(A/f'terms{k}.npz');r=np.load(A.parent/f'P291/source{k}.npz');t=np.load(A.parent/f'P301/{k}.npz');c=np.load(A.parent/f'P376/{k}.npz');src=a['src'];w=a['win'];y=a['y'];ix=a['idx'];v=a['v'];assert np.array_equal(src,r['src']) and np.array_equal(y,t['y']) and np.array_equal(w,t['h'][:,0]) and np.array_equal(a['psha'],c['psha']);assert ((v>=0)&(v<=100)).all()
 counts=[];valid=[]
 for key in np.unique(w):
  j=np.flatnonzero(w==key);eq=y[j,None]==y[j];p=(eq&(src[j,None]!=src[j])).sum(1);n=(~eq).sum(1);g=(p>0)&(n>0);counts.extend(zip(p[g],n[g]));valid.extend(j[g])
 assert np.array_equal(valid,ix) and np.array_equal(counts,a['cnt']);m=[len(y),len(ix),len(np.unique(y[ix])),len(np.unique(w[ix]))];meta.append(m);print('coverage',m)
 def rec(tag,x):
  row=[k+1,len(ix),tag,*ci(x,y[ix])];rows.append(row);print(tag,np.round(row[3:6],4))
 for name,x in zip(['logit','prob','drop1','sqrt','photo','photoDrop1','photoCentered','photoLogit'],v.T):rec(name,x)
 for name,l,j in [('logit-prob',0,1),('photo-prob',4,1),('logit-photo',0,4),('drop1-prob',2,1),('photoDrop1-photo',5,4),('photoLogit-photoCentered',7,6)]:rec(name,v[:,l]-v[:,j])
table(A/'effects.csv',rows);(A/'checks.json').write_text(json.dumps(meta,indent=2))
