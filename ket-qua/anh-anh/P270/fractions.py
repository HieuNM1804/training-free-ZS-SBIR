from audit import *
rows=[['split','n','mode','AP','max_debit_err','max_route_err','mean_route_err','group','mass','pct_valid','lo','hi']]
for k in [0,1]:
 p=A/'ordinal270a'/str(k)
 if not (p/'checksums.json').exists():continue
 m,y,x=read(p);u,v,o=read(A.parent/'P261/word261a'/str(k));assert np.array_equal(y,v) and all(m[a]==u[a] for a in ('model','psha','qsha','gallery','nq','n','indices'))
 a=np.concatenate([np.load(p/f)['debit'] for f,h in json.loads((p/'checksums.json').read_text())])*100;err=abs(x[:,1,0]-o[:,1,0]);err_d=abs(100-x[:,1,0]-a.sum((1,2)));assert err.mean()<.05 and err_d.max()<.00021
 g=a.sum(1);valid=g[:,:16].sum(1);rng=np.random.default_rng(42);ix=rng.integers(len(m['names']),size=(10000,len(m['names'])))
 def draw(z):return np.bincount(y,weights=z)[ix].sum(1)
 for group,l,r in [('Qwrong',0,8),('QbadPgood',4,8),('QyesPno',8,12),('QP',12,16),('QPBD',15,16)]:
  z=g[:,l:r].sum(1);den=draw(valid);rat=draw(z)[den>0]/den[den>0]*100
  row=[k+1,len(y),'Route',x[:,1,0].mean(),err_d.max(),err.max(),err.mean(),group,z.mean(),100*z.sum()/valid.sum(),*np.percentile(rat,[2.5,97.5])];rows.append(row);print(row[0],group,np.round(row[8:],3))
if len(rows)>1:table(A/'fractions.csv',rows)
