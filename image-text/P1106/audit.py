from pathlib import Path
import hashlib,json,io,zipfile,csv,numpy as np
D=Path(__file__).resolve().parent
rows=[]
for i,n in [(1,300),(2,252)]:
 def load(tag):
  with zipfile.ZipFile(D.parent/f'P{tag}/ph{tag}a-{i}.zip') as z:
   base=f'split{i}/{n:05}';blob=z.read(base+'.npz');ref=json.loads(z.read(base+'.json' if tag==1104 else f'split{i}/done.json'));sha=hashlib.sha256(blob).hexdigest();assert sha==ref['sha'];return dict(np.load(io.BytesIO(blob),allow_pickle=False)),sha,ref
 a,old,_=load(1104);b,new,j=load(1106);assert old==j['prior'];np.testing.assert_array_equal(a['index'],b['idx']);np.testing.assert_array_equal(a['label'],b['y']);y=b['y'];C=len(np.unique(y));assert (np.bincount(y)==12).all();ap=b['ap'].astype(float)*100;err=np.abs(ap[:,:2]-100*a['metrics'][:,[25,28]].astype(float));print(i,'replay',err.max(),err.mean());assert err.max()<.05
 W=np.random.default_rng(42).multinomial(C,[1/C]*C,10000)
 arr=ap[:,:,2*i-2];base,own=arr[:,:2].T;within=arr[:,2::2].mean(1);other=arr[:,3::2].mean(1)
 for key,v in [('P376',base),('own',own),('within',within),('other',other),('own-within',own-within),('own-other',own-other),('within-other',within-other),('abs_own_within',abs(own-within)),('abs_own_other',abs(own-other)),('score_up_within',100*b['above'][:,::2].mean(1)),('score_up_other',100*b['above'][:,1::2].mean(1))]:
  x=np.bincount(y,weights=v)/12;ci=np.quantile(W@x/C,[.025,.975]);print(i,key,np.round([v.mean(),*ci],4));rows.append([i,key,n,v.mean(),*ci,(x>0).sum()])
with (D/'summary.csv').open('w',newline='') as f:
 o=csv.writer(f);o.writerow('split measure n mean lo hi positive_classes'.split());o.writerows(rows)
