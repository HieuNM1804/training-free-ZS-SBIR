from pathlib import Path
import hashlib,json,numpy as np,csv
D=Path('../P376');manifest=json.loads((D/'manifest.json').read_text())['sha256'];rows=[['split','subset','metric','n','value','lo','hi']]
for k,n in enumerate([14179,12694]):
 p=D/f'{k}.npz';assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest[p.name];orig=np.load(p);y=orig['y'];assert len(y)==n;v=orig['scores'].astype(float)*100;full=v[:,k,2];floor=v[:,1,2]==0;new=np.load(f'p782{k}.npz');assert str(new['code'])==hashlib.sha256(Path('p782.py').read_bytes()).hexdigest();ids=new['ids'];assert np.array_equal(y[ids],new['checks'][:,0]);assert new['proof'][1]==orig['psha'];assert np.all(np.diff(ids)>0)
 pair=np.load(f'p767{k}.npz');sel=pair['ids'].ravel();assert np.array_equal(np.union1d(sel,np.flatnonzero(floor)),ids);b=new['ap'].astype(float)*100;anchor=np.searchsorted(ids,sel);assert np.array_equal(pair['ap'][:,1],new['ap'][anchor,0]);idx=np.searchsorted(ids,np.flatnonzero(floor));assert np.max(abs(b[idx,0]-full[floor]))<.01
 def add(sub,name,x,labs):
  _,j=np.unique(labs,return_inverse=True);g=np.bincount(j,weights=x);d=np.bincount(j);draw=np.random.default_rng(42).integers(len(d),size=(10000,len(d)));q=g[draw].sum(1)/d[draw].sum(1);r=[k+1,sub,name,len(j),x.mean(),*np.quantile(q,[.025,.975])];rows.append(r);print(*r[:4],np.round(r[4:],5))
 best=full.copy();best[floor]=np.maximum(full[floor],b[idx].max(1));add('full','base',full,y);add('full','oracle_floor',best,y);add('full','gain',best-full,y);add('floor','best',best[floor],y[floor]);add('paired','base',b[anchor,0],y[sel]);add('paired','best',b[anchor].max(1),y[sel]);add('paired','gain',b[anchor].max(1)-b[anchor,0],y[sel]);print('winners in floor',np.bincount(b[idx].argmax(1),minlength=5))
with open('results783.csv','w',newline='')as f:csv.writer(f).writerows(rows)
