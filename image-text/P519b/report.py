from audit import *
rows=[['ext','group','n','part','delta','lo','hi','wins','classes','gain','loss']];checks=[]
for k in (0,1):
 a=np.load(A/f'terms{k}.npz');y=a['y'];s=a['scores'][:,:,k].astype(float)*100;idx=a['idx'];errs=[]
 for name,j,col in [('516',1,1),('515b',4,4)]:
  v=np.load(A.parent/f'P{name}/terms{k}.npz');z={x:i for i,x in enumerate(v['idx'])};ix=np.array([z[x]for x in idx]);assert np.array_equal(y,v['y'][ix]) and np.array_equal(a['h'],v['h'][ix]);vs=(v['scores'][:,:,k] if name=='516' else v['scores'][:,k,:])[ix].astype(float)*100
  err=np.abs(s[:,[0,j]]-vs[:,[0,col]]);print(k,name,err.mean(),err.max());errs.append([err.mean(),err.max()]);assert err.mean()<.005
 checks.append(errs);D=s[:,4]-s[:,1];M=(s[:,2]-s[:,1]+s[:,4]-s[:,3])/2;O=D-M
 b=(a['h']==a['w'][:,None]).any(1);assert np.max(abs(M[~b]))<.0001
 for group,mask in [('all',y>=0),('miss',~b),('hit',b)]:
  for tag,x in [('name',M),('others',O),('total',D)]:
   row=[k+1,group,int(mask.sum()),tag,*ci(x[mask],y[mask])];print(*row[:4],np.round(row[4:7],4));rows.append(row)
table(A/'effects.csv',rows);(A/'checks.json').write_text(json.dumps(checks))
