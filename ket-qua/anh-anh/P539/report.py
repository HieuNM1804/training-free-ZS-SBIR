from audit import *
print(A, [p.name for p in A.iterdir()]);assert all(sha(A/f)==h for f,h in json.loads((A/'locked.json').read_text()).items())
rows=[['ext','group','n','DD','selected','oracle32','oracle33','noName','noNameGain','lo','hi','anyHit','fractionBetter','AP90']];checks=[]
for k in (0,1):
 a=np.load(A/f'terms{k}.npz');b=np.load(A.parent/f'P538/terms{k}.npz');c=np.load(A.parent/f'P301/{k}.npz');z=np.load(A.parent/f'P532/terms{k}.npz');idx=a['idx'];y=a['y'];assert all(np.array_equal(a[f],b[f])for f in ('idx','psha','qsha','y','choice'));assert np.array_equal(y,c['y'][idx]) and np.array_equal(a['idx'],z['idx']);n=len(y);i=np.arange(n);h=c['h'][idx];w=c['w'][y];r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][idx];m=h==w[:,None];assert np.array_equal(m.any(1),(r>0)&(r<=32))
 v=100*a['scores'][:,k].astype(float);j=1+a['choice'][:,0];ap=v[i,j];err=abs(ap-100*b['scores'][:,k,1].astype(float));assert err.max()<.01 and np.array_equal(a['hit'][i,j],b['hit'][:,1]);checks.append([err.mean(),err.max()]);d=v[:,0];mx=v[:,1:].max(1);nm=np.where(m,-1,v[:,1:]).max(1);better=(v[:,1:]>d[:,None]).mean(1)
 for tag,g in [('all',y>=0),('hit',m.any(1)),('near',(r>32)&(r<=512)),('deep',r>512),('absent',r<1)]:
  row=[k+1,tag,g.sum(),*[x[g].mean() for x in (d,ap,mx,np.maximum(mx,d),nm)],*ci((nm-d)[g],y[g])[:3],int(a['hit'][g,1:].any(1).sum()),better[g].mean(),np.percentile(v[g,1:],90,axis=1).mean()];rows.append(row);print(*row[:3],np.round(row[3:],3))
table(A/'oracle.csv',rows);(A/'checks.json').write_text(json.dumps(checks,indent=2));print('endpoint errors',checks)
