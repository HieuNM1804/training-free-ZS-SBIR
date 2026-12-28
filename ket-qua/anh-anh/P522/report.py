from audit import *
rows=[['ext','n','metric','auc_or_difference','lo','hi','wins','classes','gain','loss']];checks=[]
for k in (0,1):
 a=np.load(A/f'terms{k}.npz');b=np.load(A.parent/f'P521/terms{k}.npz');s=np.load(A.parent/f'P291/source{k}.npz');y=a['y'];src=s['src'][a['idx']];i,j=a['i'],a['j'];u=a['win'];z=a['sim'];assert np.array_equal(y,s['y'][a['idx']]) and all(np.array_equal(a[q],b[q])for q in ('i','j','idx','qsha','win','y')) and np.isfinite(z).all();assert np.array_equal([i,j],np.array(np.where(u[:,None]==u)))
 err=abs(z[0]-b['sim'][-1]).max();assert err<1e-5;idx=[];v=[]
 for r in range(len(y)):
  p=(i==r)&(src[j]!=src[r])&(y[j]==y[r]);n=(i==r)&(y[j]!=y[r]);
  if not p.any() or not n.any():continue
  D=z[:,p,None]-z[:,None,n];idx.append(r);v.append(100*((D>0)+.5*(D==0)).mean((1,2)))
 idx=np.array(idx);v=np.stack(v);np.savez_compressed(A/f'auc{k}.npz',idx=idx,v=v);checks.append([len(idx),len(np.unique(y[idx])),len(np.unique(u[idx])),float(err)]);print(checks[-1]);
 for tag,x in zip(['DD','logit','prob','drop1','photo','photoDrop1','sqrt','photoCtr','DD-logit','logit-prob','DD-prob','prob-photo','drop1-prob','photoDrop1-photo','sqrt-prob','DD-photo'],[*v.T,*[v[:,p]-v[:,n] for p,n in [(0,1),(1,2),(0,2),(2,4),(3,2),(5,4),(6,2),(0,4)]]]):
  row=[k+1,len(idx),tag,*ci(x,y[idx])];rows.append(row);print(tag,np.round(row[3:6],3))
table(A/'effects.csv',rows);(A/'checks.json').write_text(json.dumps(checks))
