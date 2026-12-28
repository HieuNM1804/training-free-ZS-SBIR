from audit import *
P=A.parent
rows=[['split','group','test','n','possible','ranks','DD','repeated','other','delta','lo','hi','win','C','up','down','adjusted','adjlo','adjhi']]
for k in (0,1):
 d=P/f'P350/residual350a/{k}';m,y,X=read(d);s=np.array(m['indices']);n=len(s)
 T=np.concatenate([np.load(d/f)['tokens'] for f,h in json.loads((d/'checksums.json').read_text())]);v,q,b=[np.load(P/f'P{j}/{k}.npz') for j in (302,301,376)]
 assert all(np.array_equal(y,a['y'][s]) for a in (v,q,b)) and np.array_equal(np.sort(T[:,0]),np.sort(q['h'][s]))
 w=b['w'][s];rank=b['ranks'][s];assert np.array_equal(w,q['w'][y]) and np.array_equal(X[:,1,0],100*np.load(P/f'P454/{k}.npz')['scores'][:,k,0].astype(float))
 ap=v['ap'].astype(float).mean(0)*100;chance=(ap.sum(1,keepdims=True)-ap)/(ap.shape[1]-1);DD=v['x'][:,s,0].astype(float).mean(0)*100
 out=np.full((n,2,5),np.nan)
 for i,t in enumerate(T):
  assert np.all(np.diff(np.sort(t),axis=1)>0)
  ids,j,c=np.unique(t[1:].T.reshape(-1),return_index=True,return_counts=True);keep=~np.isin(ids,t[0])&(ids!=w[i]);ids,j,c=ids[keep],j[keep]//22,c[keep]
  cross=np.isin(ids,t[1::2])&np.isin(ids,t[2::2]);B=ap[ids,y[i]];D=B-chance[ids,y[i]]
  def means(m):
   count=np.bincount(j[m],minlength=32);return count,np.stack([np.bincount(j[m],weights=x[m],minlength=32)/np.maximum(count,1) for x in (B,D)])
  for z,(lhs,rhs) in enumerate(((c>1,c==1),((c==2)&cross,(c==2)&~cross))):
   h,l=means(lhs);r,u=means(rhs);ok=(h>0)&(r>0)
   if ok.any():out[i,z]=[ok.sum(),*l[:,ok].mean(1),*u[:,ok].mean(1)]
 for tag,group in [('miss32',(rank>32).all(1)),('deep',(rank>512).all(1)),('all',np.ones(n,bool))]:
  for z,contrast in enumerate(('recur','both_types')):
   mask=group&np.isfinite(out[:,z,0]);N,H,I,J,K=out[mask,z].T
   row=[k+1,tag,contrast,mask.sum(),group.sum(),N.mean(),DD[mask].mean(),H.mean(),J.mean(),*ci(H-J,y[mask]),*ci(I-K,y[mask])[:3]];rows.append(row);print(*row[:5],np.round(row[5:12],3),np.round(row[-3:],3))
 np.savez_compressed(A/f'{k}.npz',d=out,y=y,idx=s,group=rank)
table(A/'results.csv',rows)
