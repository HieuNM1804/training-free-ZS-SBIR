import zipfile,numpy as np,io,csv,hashlib,json
rows=[]
for i,n in [(1,300),(2,252)]:
 with zipfile.ZipFile(f'ph1075b-{i}.zip') as z:
  f=f'split{i}/{n:05}';raw=z.read(f+'.npz');assert hashlib.sha256(raw).hexdigest()==json.loads(z.read(f+'.json'))['sha']
  a=np.load(io.BytesIO(raw));x=a['collisions'];y=a['label'];assert np.all(np.bincount(y)==12)
  assert (x[:,1]>=x[:,0]).all() and np.max(abs(x[:,0]-a['metrics'][:,25,2*i-2]))<2e-6
  c=n//12;w=np.random.default_rng(42).multinomial(c,np.ones(c)/c,10000)
  def report(tag,v,g=y>=0):
   t=w@np.bincount(y[g],weights=v[g],minlength=c);d=w@np.bincount(y[g],minlength=c);r=[i,tag,g.sum(),v[g].mean()*100,*np.quantile(t[d>0]*100/d[d>0],[.025,.975])];rows.append(r);print(*r[:3],np.round(r[3:],4))
  report('P376',x[:,0]);report('oracle',x[:,1]);report('gain',x[:,1]-x[:,0]);report('loss',x[:,2]);report('no_hit',x[:,5]==0)
  g=(x[:,3]*x[:,4]>0);assert (x[g,6:]>=0).all()
  for j,nm in enumerate(['P376','FP','mean','sd','shift']):report('AUC_'+nm,x[:,6+j],g)
  report('sd_minus_shift',x[:,9]-x[:,10],g)
with open('collisions.csv','w',newline='')as h:
 w=csv.writer(h);w.writerow('split metric n mean lo hi'.split());w.writerows(rows)
