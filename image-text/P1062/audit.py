from pathlib import Path as P
import csv,hashlib,io,json,zipfile,sys
import numpy as np
D=P(__file__).resolve().parent
V=P(sys.argv[1]) if len(sys.argv)>1 else D.parents[1]/'visual-2'
sha=lambda b:hashlib.sha256(b).hexdigest()
rows=[];totals=[]
def read(p):
 assert sha(p.read_bytes())==json.loads(p.with_suffix('.json').read_bytes())['sha']
 return dict(np.load(p,allow_pickle=False))
for split,n,N,k in [(1,300,14179,0),(2,252,12694,2)]:
 def fp(pid,name):
  d=D.parent/f'P{pid}';p=d/f'{name}-{split}.zip'
  assert sha(p.read_bytes())==next(r['sha'] for r in csv.DictReader((d/'checks.csv').open()) if int(r['split'])==split and r.get('backbone','b32')=='b32')
  with zipfile.ZipFile(p) as z:
   get=lambda f:z.read(f'split{split}/'+f);b=get(f'{N}.npz');assert sha(b)==json.loads(get(f'{N}.json'))['sha']
   a=np.load(io.BytesIO(b),allow_pickle=False);assert np.array_equal(a['index'],np.arange(N))
   return a['metrics'][:,list(a['modes']).index('FP')],a['label'],json.loads(get('check.json'))['ids_sha']
 b,yf,sig=fp(1060,'tu1060a-b32');prior=set()
 for run in (125,124):
  d=V/f'V{run}/pilot1/split{split}';a=read(d/f'{n:05}.npz');y=a['label'];g=a['photo_labels'];t=g[a['top_ids'][:,5]];c=len(set(y));src=set(a['src'])
  assert json.loads((d/'check.json').read_bytes())['ids_sha']==sig
  assert a['modes'][1]=='FP' and len(src)==n and not prior.intersection(src) and min(np.bincount(y))==12
  prior.update(src);np.testing.assert_array_equal(y,yf[a['index']]);np.testing.assert_array_equal(b[a['index']],a['metrics'][:,1]);
  for cutoff,f in [(100,1),(200,3)]:np.testing.assert_allclose((t[:,:cutoff]==y[:,None]).mean(1),a['metrics'][:,1,f],atol=1e-6)
  def counts(x):
   r=np.array([np.bincount(row,minlength=c) for row in x]);r[np.arange(n),y]=0;return r
  def choose(v):
   peak=(v==v.max(1,keepdims=True)).astype(float);peak[np.arange(n),y]=0;return peak/peak.sum(1,keepdims=True)
  h=counts(t[:,:100]);j=counts(t[:,100:]);assert np.array_equal(h.sum(1)>50,b[a['index'],1]<.5)
  same=(choose(h)*j).sum(1);others=(choose(((y[:,None]==y[None,:])&(~np.eye(n,dtype=bool)))@h)*j).sum(1)
  W=np.random.default_rng(42).multinomial(c,[1/c]*c,10000)
  for label,mask in [('errors',h.sum(1)>0),('majority_wrong',h.sum(1)>50)]:
   denom=np.bincount(y,weights=j.sum(1)*mask);delta=np.bincount(y,weights=(same-others)*mask);assert min(W@denom)>0
   ci=np.quantile(100*(W@delta)/(W@denom),[.025,.975]);tot=denom.sum()
   rows.append([split,run,label,mask.sum(),int(tot),100*same[mask].sum()/tot,100*others[mask].sum()/tot,100*delta.sum()/tot,*ci,int((delta>0).sum()),int((denom>0).sum())])
   print('pilot',split,run,label,np.round(rows[-1][3:],2))
 v=read(V/f'V067/full2/split{split}/{N}.npz');assert json.loads((V/f'V067/full2/split{split}/check.json').read_bytes())['ids_sha']==sig;np.testing.assert_array_equal(v['metrics'][:,1],b);np.testing.assert_array_equal(yf,v['label']);assert v['modes'][1]=='FP'
 deep=v['loss_deep'][:,1].astype(float)*100;loss=100-b[:,0].astype(float)*100;assert (deep<=loss+.001).all()
 for tag,mask in [('all',np.ones(N,dtype=bool)),('P100_lt_50',b[:,1]<.5),('P100_50_to_90',(b[:,1]>=.5)&(b[:,1]<np.float32(.9))),('P100_ge_90',b[:,1]>=np.float32(.9)),('P100_100',b[:,1]==1)]:
  totals.append([split,tag,int(mask.sum()),100-loss[mask].mean(),deep[mask].mean(),100*deep[mask].sum()/loss[mask].sum(),100*deep[mask].sum()/loss.sum()]);print('full',split,tag,np.round(totals[-1][2:],3))
 sel=totals[-5:]
 assert sum(r[2] for r in sel[1:4])==N
 assert abs(sum(r[-1] for r in sel[1:4])-sel[0][-1])<1e-6
 print('under 50 P100, sketch pct and APall loss pct',round(sel[1][2]/N*100,2),round((100-sel[1][3])*sel[1][2]/(N*(100-sel[0][3]))*100,2))
for name,head,table in [('rival','split sample subset queries wrong_101_200 own_pct peers_pct difference lo95 hi95 positive_classes covered_classes',rows),('depth','split subset queries APall loss_after_1000 share_within_pct share_of_total_loss_pct',totals)]:
 with (D/f'{name}.csv').open('w',newline='') as file:
  writer=csv.writer(file);writer.writerow(head.split());writer.writerows(table)
