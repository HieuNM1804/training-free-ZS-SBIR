import csv,zipfile,numpy as np,hashlib,json,io,textwrap,itertools
from pathlib import Path
src=Path('image/run.py').read_text().split('    def ceiling(')[1].split('    def finish')[0]
ns={'np':np};exec('def ceiling('+src.replace('<=200','<=cutoff')+'\n',ns)
count=0
for n in (3,4):
 for iv in itertools.product(((0,0),(0,1),(1,1)),repeat=n):
  lo,hi=np.array(iv).T
  for mask in range(1,2**n-1):
   y=(mask>>np.arange(n))%2==1
   for k in range(1,n+1):
    ns['cutoff']=k;u,v,mn,mx=ns['ceiling'](lo,hi,y)
    for order in itertools.permutations(range(n)):
     o=list(order)
     if (np.minimum.accumulate(hi[o])<lo[o]).any():continue
     r=y[o];hits=r.cumsum();prec=r*hits/np.arange(1,n+1); h=hits[k-1]
     assert mn<=h<=mx and prec.sum()/hits[-1]<=u+1e-10 and prec[:k].sum()/max(h,1)<=v+1e-10
     count+=1
print('order checks',count)
with open('bounds.csv','w',newline='')as out:
 w=csv.writer(out);w.writerow('split metric mean lo hi'.split())
 for i,n in [(1,300),(2,252)]:
  z=zipfile.ZipFile(f'ph1074a-{i}.zip');r=f'split{i}/{n:05}';blob=z.read(r+'.npz');assert hashlib.sha256(blob).hexdigest()==json.loads(z.read(r+'.json'))['sha']
  b=np.load(io.BytesIO(blob));y=b['label'];m=b['metrics'][:,:,2*i-2].astype(float)*100;U=b['intervals'][:,:,i-1]*100;c=n//12
  assert (m[:,25]<=U[:,0]+.0002).all() and (U[:,0]<=U[:,1]+.0002).all()
  W=np.random.default_rng(42).multinomial(c,np.full(c,1/c),10000)
  for label,x in [('P376',m[:,25]),('pair',U[:,0]),('component',U[:,1]),('pair_delta',U[:,0]-m[:,25]),('component_delta',U[:,1]-m[:,25])]:
   a=[i,label,x.mean(),*np.quantile(W@np.bincount(y,weights=x)/n,[.025,.975])];w.writerow(a);print(i,label,np.round(a[2:],4))
