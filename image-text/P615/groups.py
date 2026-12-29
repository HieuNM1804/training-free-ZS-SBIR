from pathlib import Path
import numpy as np,csv
A=Path(__file__).resolve().parent;D=A.parent/'P609'
rows=[['ext','group','n','classes','loss_pct','same','other','delta','lo','hi','contribution']]
base=list(csv.DictReader((D/'paired611.csv').open()))
for k in range(2):
 a=np.load(D/f'ap611{k}.npz');z=np.load(D/f'assess609v{k}.npz');y=z['y'];n,m,b,c,u,v=a['data'].astype(float).T;ap=z['rows'][:,0,0];w=z['rows'][:,0,2].astype(float)*(n>0)
 assert np.array_equal(a['y'],y) and u.max()<.010001
 C=len(np.unique(y));B=np.random.default_rng(42).integers(C,size=(10000,C));parts=[]
 for label,mask in [('low',ap<.2),('mid',(ap>=.2)&(ap<.8)),('high',ap>=.8)]:
  t=w*mask;W=np.bincount(y,t);V=np.bincount(y,t*(b-c));h=W[B].sum(1);r=100*V[B].sum(1)[h>0]/h[h>0];lo,hi=np.percentile(r,[2.5,97.5]);parts.append(100*V.sum()/w.sum())
  row=[k+1,label,(t>0).sum(),(W>0).sum(),100*t.sum()/w.sum(),100*(t@b)/t.sum(),100*(t@c)/t.sum(),100*V.sum()/t.sum(),lo,hi,parts[-1]];print(*row[:2],np.round(row[2:],4));rows.append(row)
 assert abs(sum(parts)-float(base[k]['delta']))<1e-7
with (A/'results.csv').open('w',newline='')as f:csv.writer(f).writerows(rows)
