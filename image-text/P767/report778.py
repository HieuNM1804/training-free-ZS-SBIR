from pathlib import Path
import csv,numpy as np,hashlib,json
D=Path('../P376');rows=[['split','n','mAP','zero','ceiling','min_more','requiredMean_on_zeros','lo','hi','sha']]
for k,n in enumerate((14179,12694)):
 f=D/f'{k}.npz';z=np.load(f);y=z['y'];x=z['scores'][:,k,2].astype(float)*100;ref=next(r for r in csv.DictReader((D/'scores.csv').open()) if int(r['ext'])==k+1 and r['method']=='natural49' and int(r['cut'])==k);assert abs(x.mean()-float(ref['mAP']))<1e-6 and len(x)==n and np.all((x>=0)&(x<=100.00002));m=x==0;best=x.copy();best[m]=100;rem=n*(80-best.mean());g=np.sort(100-x[~m])[::-1].cumsum();m0=int(m.sum());extra=0 if rem<=0 else 1+np.searchsorted(g,rem);assert extra==0 or (g[extra-1]>=rem and (extra==1 or g[extra-2]<rem));c=np.bincount(y);s=np.bincount(y,weights=best);ix=np.random.default_rng(42).integers(0,len(c),(10000,len(c)));b=s[ix].sum(1)/c[ix].sum(1);row=[k+1,n,x.mean(),m0,best.mean(),extra,(80-x.mean())*n/m0 if m0 else None,*np.quantile(b,[.025,.975]),hashlib.sha256(f.read_bytes()).hexdigest()];rows.append(row);print(row)
with open('results778.csv','w',newline='')as o:csv.writer(o).writerows(rows)
