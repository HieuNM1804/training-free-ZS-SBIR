from pathlib import Path as P
import csv,numpy as np,hashlib,json
rows=[['ext','metric','n','pct','lo','hi']];sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
for k in (0,1):
 def load(i,s):
  p=P('../P'+str(i));f=p/f'{s}{k}.npz';assert sha(f)==json.loads((p/'sha256.json').read_text())[f.name];return np.load(f)
 a=load(977,'p977');b=load(980,'p980b');c=load(982,'p982');z=np.load(f'p984{k}.npz');assert all(np.array_equal(a[h],f[h])for h in ('idx','y')for f in (b,c,z));y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert z['code']==sha('p984.py')and z['ref']==sha(f'../P977/p977{k}.npz')and z['visual']==sha(f'../P980/p980b{k}.npz')and z['err']<1e-8
 print('cost',k,z['elapsed'],z['peak'],z['err']);q=(a['ap'][:,:,1]>0)&(b['ap'][:,:,1]>0);D=a['loss'][:,:,1]-b['loss'][:,:,1];x=c['text'];net,scale,turn,raw=z['parts'].astype(float).transpose(2,0,1,3);assert np.max(abs(net+scale+turn-D))<1e-5
 def emit(key,m,val,den=None):
  def B(u):return np.bincount(y,(m*u).sum(0),minlength=C)
  g=B(val)*100;f=B(den if den is not None else np.ones_like(m));u=g[sel].sum(1);h=f[sel].sum(1);r=[k+1,key,m.sum(),g.sum()/f.sum(),*np.percentile(u[h>0]/h[h>0],[2.5,97.5])];print(*r[:3],np.round(r[3:],4));rows.append(r)
 take=lambda t:(t*x).sum(2);inc=take(D.clip(min=0));emit('increase',q,inc)
 for key,v in [('net',net),('scale',scale),('turn',turn)]:emit(key,q,take(v*(D>0)),inc)
 emit('all_rank_change',q,take(raw));emit('raw_rise',q,take(raw>0),None);emit('repeat_given_rise',q,take((raw>0)&(raw[::-1]>0)),take(raw[::-1]>0));emit('rising_share',q,take(D.clip(min=0)*(raw>0)),inc)
 np.savez_compressed(f'audit984{k}.npz',idx=a['idx'],y=y,inc=inc,valid=q,cost=take(raw),parts=np.stack([take(v*(D>0))for v in (net,scale,turn)]))
with open('effects984.csv','w',newline='')as f:csv.writer(f).writerows(rows)
