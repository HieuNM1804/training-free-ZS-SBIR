from audit import *
tab=[['split','subset','n','AP','loss','valid','QP','QPB','other_flips','two_alone','pct_other_in_QPB','lo','hi']]
for k in [0,1]:
 p=A/'ordinal270a'/str(k)
 if not (p/'checksums.json').exists():continue
 m,y,x=read(p);u,v,o=read(A.parent/'P269/debit269a'/str(k));assert np.array_equal(y,v) and all(m[a]==u[a] for a in ('model','psha','qsha','gallery','nq','n','indices'))
 a=np.concatenate([np.load(p/f)['debit'] for f,h in json.loads((p/'checksums.json').read_text())])*100;assert abs(x[:,1,0]-o[:,1,0]).max()<.0001 and abs(100-x[:,1,0]-a.sum((1,2))).max()<.00021
 for name,mask in [('standard',x[:,1,0]>0),('boundary',x[:,1,0]==0)]:
  if not mask.any():continue
  g=a[mask].sum(1);iy=y[mask];n=len(m['names']);ix=np.random.default_rng(42).integers(n,size=(10000,n));b=g[:,14:16].sum(1);c=g[:,15]
  def draw(z):return np.bincount(iy,weights=z,minlength=n)[ix].sum(1)
  r=draw(b);rat=draw(c)[r>0]/r[r>0]*100
  row=[k+1,name,mask.sum(),x[mask,1,0].mean(),g.sum(1).mean(),g[:,:16].sum(1).mean(),g[:,12:16].sum(1).mean(),b.mean(),c.mean(),(b-c).mean(),c.sum()/b.sum()*100,*np.percentile(rat,[2.5,97.5])];tab.append(row);print(row[:3],np.round(row[3:],3))
if len(tab)>1:table(A/'boundary.csv',tab)
