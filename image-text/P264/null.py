from audit import *
rows=[['split','control','sample','n','words','best_ap','null_best_ap','delta','lo','hi','gain_classes','classes','up','down','both_hits','null_hits']]
for k in [0,1]:
 q=A.parent/'P261/word261a'/str(k)
 if not (q/'checksums.json').exists():continue
 m,y,x=read(q);b=x[:,1,0];r=np.arange(len(y));v=x[:,5:,0];pr=x[:,5:,1]
 for c,path in [('shuffle',A.parent/'P263/random263a'),('wrong_class',A/'specific264a')]:
  p=path/str(k)
  if not (p/'checksums.json').exists():continue
  mm,yy,xx=read(p);assert np.array_equal(y,yy) and all(m[t]==mm[t] for t in ['model','qsha','gallery','psha','names']);assert abs(b-xx[:,1,0]).max()<1e-5
  if c=='shuffle':u=xx[:,None,5:,0];w=xx[:,None,5:,1]
  else:
   s=np.concatenate([np.load(p/f)['alt'] for f,_ in json.loads((p/'checksums.json').read_text())])*100
   assert abs(s[r,y,:,0]-v).max()<.001
   off=(np.arange(1,s.shape[1])+y[:,None])%s.shape[1];u=s[r[:,None],off,:,0];w=s[r[:,None],off,:,1];pr=s[r,y,:,1]
  for tag,g in [('all',b>=0),('hard',b<20),('rest',b>=20)]:
   for j in (1,5,10,32):
    a=v[g,:j].max(1);null=u[g,:,:j].max(2).mean(1);r1=((v[g,:j]>=50)&(pr[g,:j]>=25)).any(1).sum();r2=((u[g,:,:j]>=50)&(w[g,:,:j]>=25)).any(2).sum(0).mean();row=[k+1,c,tag,g.sum(),j,a.mean(),null.mean(),*ci(a-null,y[g]),r1,r2];rows.append(row)
    if j==32:print(row[:3],np.round(row[3:10]+row[-2:],2))
if len(rows)>1:table(A/'null.csv',rows)
