from pathlib import Path as P
import hashlib,json,numpy as np,csv
rows=[['split','measure','value','low','high','classes_up']]
for k in range(2):
 def read(i,s):
  p=P(f'../P{i}');f=p/f'{s}{k}.npz';assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((p/'sha256.json').read_text())[f.name];return np.load(f)
 a=read(977,'p977');b=read(980,'p980b');c=read(984,'p984');d=read(945,'p946');y=a['y'];src=d['sources'];C=len(set(y));assert all(np.array_equal(a[i],z[i]) for z in [b,c,d]for i in ['y','idx']);sel=np.random.default_rng(42).integers(C,size=(10000,C));s=(y[:,None]==y)&(src[:,None]!=src);assert s.any(1).all() and min(src)>=0;w=s/s.sum(1,keepdims=True);T=a['loss'][:,:,1];V=b['loss'][:,:,1];Z=c['parts'][::-1,:,3,:]>0;N=w@Z;Q=Z.sum(2,keepdims=True)/(C-1);R=N.sum(2,keepdims=True)/(C-1);out={}
 def emit(key,m):
  out[key]=m;v=np.bincount(y,m.mean(0),minlength=C)*100;n=np.bincount(y,minlength=C);r=[k+1,key,v.sum()/len(y),*np.percentile(v[sel].sum(1)/n[sel].sum(1),[2.5,97.5]),sum(v>0)];rows.append(r);print(*r[:2],np.round(r[2:],4))
 for lab,X,e in [('T',T,a['ap'][:,:,1]),('V',V,b['ap'][:,:,1])]:
  assert np.allclose(X.sum(2)+e,(e>0).astype(float));emit(lab+'_empty',e==0);emit(lab+'_rest',((~Z)*X).sum(2))
  for tag,m in [('sel',Z),('donor',N),('chance',Q),('diff_donor',Z-N),('diff_chance',Z-Q),('interaction',Z-Q-N+R)]:emit(lab+'_'+tag,(m*X).sum(2))
 for tag in ['sel','empty','rest']:emit('delta_'+tag,out['T_'+tag]*1.-out['V_'+tag])
 np.savez_compressed(f'p994{k}.npz',y=y,idx=a['idx'],**out)
with open('effects994.csv','w',newline='') as f:csv.writer(f).writerows(rows)
