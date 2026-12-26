from pathlib import Path
import hashlib,csv,json,numpy as np
root=Path(__file__).resolve().parent.parent; A={}; Q=None; common=None
for name in ['P205','P207']:
 d=root/name
 entries=sorted((d/'segments').glob('*/*.npz')); assert len(entries)==142
 chunks=[]; names=None
 for f in entries:
  m=json.loads(f.with_suffix('.json').read_bytes()); assert hashlib.sha256(f.read_bytes()).hexdigest()==m['sha']
  if names is None:names=m['modes']
  assert m['modes']==names
  if common is None:common=m['gallery_sha']
  assert m['gallery_sha']==common
  with np.load(f,allow_pickle=False) as z:chunks.append((z['sketches'],z['class_ids'],z['ap_all'],z['ap200'],z['hits200'],np.stack([z[k] for k in ['ap1_100','ap101_200','ap201_1000','ap1001_end']],axis=-1),z['path_data'][:,7,:,2],z['path_data'][:,7,:,5]))
 q,y,ap,ap200,hits,bands,src,other=[np.concatenate(a) for a in zip(*chunks)]
 if Q is None:Q,Y=q,y
 else:np.testing.assert_array_equal(Q,q);np.testing.assert_array_equal(Y,y)
 assert len(set(q))==len(q)==14179 and len(set(y))==25
 ref={x['mode']:float(x['mAP']) for x in csv.DictReader((d/'metrics.csv').read_text().splitlines())}
 for i,key in enumerate(names):
  v=np.stack((100.*ap[:,i].astype(float),100.*ap200[:,i].astype(float),hits[:,i].astype(float)),1)
  np.testing.assert_allclose(v[:,0],100*bands[:,i,:].astype(float).sum(1),atol=2e-5)
  v=np.column_stack((v,100*bands[:,i,:].astype(float),100*src[:,i],100*other[:,i]))
  assert abs(ref[key]-v[:,0].mean())<0.0001
  if key in A:np.testing.assert_array_equal(v,A[key])
  A[key]=v
boot=np.random.default_rng(42).multinomial(25,[1/25]*25,size=10000); n=np.bincount(Y); result={'metadata':dict(columns=['mAP_all','mAP200','hits200','orig_1_100','orig_101_200','orig_201_1000','orig_1001_end','source_wins_pp','other_AP_pp'],query_n=len(Y),classes=len(n),seed=42,bootstrap=10000)}
for a,b in [('FP','CLIP'),('RFP','FP'),('RFP+RSpace','RScale+RShape'),('RFP+RScale','RSpace+RShape'),('RFP','Psham'),('RFP','RL'),('RFP','RShape'),('RScale','RSpace'),('PL','VisualPL'),('PL','RFP'),('VisualPL','FP'),('NativeQOff','CLIP'),('Best202','VisualCross'),('PL','Psham'),('PL','BothL'),('Best202','PL'),('Best202','RFP'),('RFP','RSpace'),('RFP','RScale'),('PL+FP','RFP+VisualPL'),('Best202+FP','VisualCross+RFP')]:
 diff=sum(A[t] for t in a.split('+'))-sum(A[t] for t in b.split('+')); s=np.array([diff[Y==i].sum(0) for i in range(25)])
 ci=np.percentile((boot@s)/(boot@n)[:,None],[2.5,97.5],axis=0)
 result[a+' vs '+b]=dict(delta=diff.mean(0).tolist(),ci=ci.T.tolist(),up=(s>0).sum(0).tolist(),sketches_up=(diff>0).sum(0).tolist())
 if a in ('RFP','PL','NativeQOff','Best202'):
  print(a,b,'source wins',np.round([diff[:,7].mean(),*ci[:,7],(s[:,7]>0).sum(),diff[:,8].mean()],3))
 result[a+' vs '+b]['up_AP_down_source']=dict(sketches=int(((diff[:,0]>0)&(diff[:,7]<0)).sum()),classes=int(((s[:,0]>0)&(s[:,7]<0)).sum()))
 result[a+' vs '+b]['leave_one_class_out_mAP']=[float(diff[Y!=i,0].mean()) for i in range(25)]
for k in ['FP','RFP','PL','VisualPL','CLIP','NativeQOff','Best202']:
 result[k]=A[k].mean(0).tolist()
 print(k,np.round(result[k],3))
Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2))
