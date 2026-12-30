from pathlib import Path as P
import numpy as np,hashlib,json,csv
rows=[];inputs={}
def load(f):
 inputs[f]=hashlib.sha256(P(f).read_bytes()).hexdigest();return np.load(f)
for k,C in enumerate([25,21]):
 a=load(f'p1027{k}.npz');b=load(f'../P1014/p1014{k}.npz');h=load(f'../P376/{k}.npz');d=load(f'../P609/assess609v{k}.npz');z=load(f'../P609/score609{k}.npz');y=a['y'];s=d['src'];v,u,r,w,m=a['out'].T;r0=h['ranks'][:,2].astype(float)
 assert all(np.array_equal(y,e['y'])for e in [b,h,d]) and all(b[t]==z[t] for t in ['qsha','psha']) and a['ref']==inputs[f'../P1014/p1014{k}.npz'] and a['code']==hashlib.sha256(P('p1027.py').read_bytes()).hexdigest() and np.array_equal(w,h['w']) and np.array_equal(a['idx'],b['idx']) and abs(v-b['O'][:,0]).max()<1e-5 and (v[w<0]==u[w<0]).all()
 print(k+1,'sec',a['elapsed'],'max error',max(a['err']),'rank changes',sum(r!=r0),sum((r>32)!=(r0>32)),abs(r-r0).max())
 sel=np.random.default_rng(42).integers(C,size=(10000,C))
 def emit(g,t,x,J):
  Z=np.bincount(y[J],x[J]*100,minlength=C);den=np.bincount(y[J],minlength=C)[sel].sum(1);ok=den>0;ci=np.percentile(Z[sel].sum(1)[ok]/den[ok],[2.5,97.5]);row=[k+1,g,t,J.sum(),len(np.unique(y[J])),Z.sum()/J.sum(),*ci];rows.append(row);return row[5:]
 for name,J in [('all',v>=0),('named',w>=0),('first',r0==1),('2-32',(r0>1)&(r0<=32)),('33+',r0>32),('absent',w<0)]:
  A=emit(name,'baseline',v,J);B=emit(name,'removed',u,J);D=emit(name,'change',u-v,J);print(name,J.sum(),np.round([A[0],B[0],*D],4))
 assert np.array_equal(r,r0)
 G=np.full((len(v),2,2),np.nan);L=np.flatnonzero(r>32);idx=L[np.argsort(s[L])]
 for I in np.split(idx,np.where(np.diff(s[idx]))[0]+1):
  for i in I:
   J=I[I!=i];R=np.maximum(r[i]/r[J],r[J]/r[i]);
   for j,T in enumerate([J[R<=2],J[R>=8]]):
    if len(T):G[i,j]=[abs(x[i]-x[T]).mean()for x in (v,u)]
 J=np.isfinite(G).all((1,2));A,B=(G[:,1]-G[:,0]).T;ref=load(f'../P1025/anchors{k}.npz')['stats'];R=ref[:,2,0]-ref[:,1,0];assert np.array_equal(np.isfinite(R),J) and np.max(abs(A[J]-R[J]))<1e-5
 np.savez_compressed(f'paired{k}.npz',idx=a['idx'],y=y,G=G)
 for t,x in [('gap',A),('removed_gap',B),('removed_minus_half',B-.5*A),('difference',B-A)]:print(t,J.sum(),np.round(emit('paired',t,x,J),5))
with P('results.csv').open('w',newline='')as f:
 wr=csv.writer(f);wr.writerow('split group metric n classes estimate lo hi'.split());wr.writerows(rows)
P('inputs.json').write_text(json.dumps(inputs,indent=2))
