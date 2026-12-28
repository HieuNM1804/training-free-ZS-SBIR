from audit import *
assert sha(A/'single-plan.md')=='dfeaa1cca7086a3ccb75e8ea3c6df8da514ffdcd0710c1eba0cec2b7162135eb'
rows=[['ext','rival','match','group','n','actual','ctrl','delta','lo','hi','wins','classes','up','down']]
for k in [0,1]:
 z=np.load(A/f'rival{k}.npz');L=np.load(A.parent/f'P460/logs{k}.npz');u=np.load(A.parent/f'P291/source{k}.npz');y=z['y'];src=u['src'];p=L['p'];x=z['x'];hit=x[:,2]>0
 assert np.array_equal(y,L['y']) and np.array_equal(y,u['y']) and z['qsha']==L['qsha']
 I=np.arange(len(y));C=p.shape[1];named=np.array([np.unique(L['w'][y==j]).item()>=0 for j in range(C)]);wins=p>p[I,y,None]
 for mode,w in zip(('DD','masked'),z['g'][x[:,:2].astype(int)].T):
  valid=named[y]&named[w];act=wins[I,w]*100.
  for tag,h in [('class',y),('class_hit',2*y+hit)]:
   ctrl=np.full(len(y),np.nan)
   for g in np.unique(h[valid]):
    sel=I[(h==g)&valid];freq=np.bincount(w[sel],minlength=C)
    for a in np.unique(src[sel]):
     j=sel[src[sel]==a];r=freq-np.bincount(w[j],minlength=C)
     if r.sum():ctrl[j]=100.*(wins[j]@r)/r.sum()
   ok=np.isfinite(ctrl)
   for i in I[ok][::73]:
    ii=I[valid&(h==h[i])&(src!=src[i])];assert abs(ctrl[i]-100*wins[i,w[ii]].mean())<1e-9
   for group,mask in [('all',ok),('miss',ok&~hit),('hit',ok&hit)]:
    row=[k+1,mode,tag,group,mask.sum(),act[mask].mean(),ctrl[mask].mean(),*ci(act[mask]-ctrl[mask],y[mask])];rows.append(row)
    if tag=='class_hit':print(*row[:5],np.round(row[5:10],3))
table(A/'single.csv',rows)
