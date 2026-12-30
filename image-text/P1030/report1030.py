from pathlib import Path as P
import csv,hashlib,json,numpy as np
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[];lines=[];src={}
for k,C in enumerate([25,21]):
 f=f'../P1028/p1028{k}.npz';src[f]=sha(f);a=np.load(f);y=a['y'];n=np.bincount(y);O=a['out'];B,A,R,N=O[:,:4].T;M=O[:,-1]>=0
 assert sha('../P1028/p1028.py')==str(a['code']) and max(a['err'])<1e-5 and len(y)==[14179,12694][k] and len(n)==C and np.isfinite(O).all()
 assert np.array_equal(B[~M],A[~M]) and np.array_equal(R[~M],N[~M]);U=O[:,:4].max(1);V=np.maximum(B,N)
 assert (U>=V).all();sel=np.random.default_rng(42).integers(C,size=(10000,C));D=n[sel].sum(1)
 for name,x in [('DD',B),('P376',N),('name',A),('rest',R),('best_two',V),('best_four',U),('four_minus_two',U-V),('four_minus_N49',U-N),('name_minus_DD',A-B),('rest_minus_DD',R-B)]:
  z=np.bincount(y,x*100);lo,hi=np.percentile(z[sel].sum(1)/D,[2.5,97.5]);r=[k+1,name,100*x.mean(),lo,hi];rows.append(r);print(k+1,name,*np.round(r[2:],6));lines.append(f'|{k+1}|{name}|{r[2]:.5f}|[{lo:.4f}, {hi:.4f}]|')
with open('results.csv','w',newline='')as h:
 w=csv.writer(h);w.writerow('split comparison estimate lo hi'.split());w.writerows(rows)
P('inputs.json').write_text(json.dumps(src,indent=2));P('table.md').write_text('\n'.join(lines)+'\n')
