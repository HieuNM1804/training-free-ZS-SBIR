from pathlib import Path as P
import numpy as np,csv,sys,hashlib,json,itertools
sys.path.insert(0,'../P376')
from audit import read,sha
results=[];byclass=[];checks=[]
for k,C in enumerate([25,21]):
 m,y,v=read(P('../P241/pair241a')/str(k));a=np.load(f'../P376/{k}.npz');b=np.load(f'../P865/p865b{k}.npz');z=np.load(f'../P896/p897{k}.npz');d=np.load(f'../P913/p915{k}.npz');idx=z['idx'];sy=z['y'];meta=json.loads(P('../P630/expected.json').read_text())[k]
 assert all(m[h]==meta[h] for h in ['model','gallery','qsha','psha']) and m['gallery']==str(a['gallery'])==str(b['gallery'])
 for f,key in [('P376/'+str(k)+'.npz','sha256'),('P865/p865b'+str(k)+'.npz','sha')]:
  file=P('..')/f;assert sha(file)==json.loads((file.parent/'manifest.json').read_text())[key][file.name]
 assert str(z['code'])==sha(P('../P896/p897.py')) and str(d['code'])==sha(P('../P913/p915.py')) and str(d['src'])==sha(P(f'../P913/p914{k}.npz'))
 assert np.array_equal(y,a['y']) and np.array_equal(y,b['y']) and np.array_equal(idx,d['idx']) and np.array_equal(y[idx],sy) and np.array_equal(sy,d['y']);assert (np.bincount(sy)==40).all()
 def record(scope,key,x):
  labels=y if scope=='full' else sy;cnt=np.bincount(labels);assert len(labels)==len(x) and np.isfinite(x).all()
  I=np.random.default_rng(42).integers(C,size=(10000,C));s=np.bincount(labels,x);lo,hi=np.percentile(s[I].sum(1)/cnt[I].sum(1),[2.5,97.5]);loo=(x.sum()-s)/(len(x)-cnt)
  results.append([k+1,scope,key,len(x),x.mean(),lo,hi,(s>0).sum(),C,loo.min(),loo.max()]);byclass.extend([[k+1,scope,key,n,score]for n,score in zip(m['names'],s/cnt)])
  print(k+1,scope,key,*np.round([x.mean(),lo,hi],3))
 q=b['ap'].astype(float).T*100;w=v[:,:,0].T.astype(float);old=a['scores'][:,k,:].astype(float).T*100
 print('shape',q.shape,w.shape,old.shape,'range',w.mean(1),old.mean(1))
 Z=z['ap'].astype('d')*100;D=d['D'][:,0,:].astype(float)*100
 V0,V1,T0,T1=Z[0,:,0],Z[2,:,3],Z[6,:,0],Z[8,:,3]
 for name,r,t in [('compare native',w[3],q[6]),('compare P376',old[2],q[11]),('sample visual',V1,D[:,0]),('sample text',T1,D[:,3])]:
  err=np.abs(r-t);checks.append([k,name,float(err.mean()),float(err.max())]);print(checks[-1])
 f1027=P(f'../P1027/p1027{k}.npz');assert sha(f1027)==json.loads((f1027.parent/'sha256.json').read_text())[f1027.name]
 ab=np.load(f1027);assert np.array_equal(ab['y'],y) and str(ab['code'])==sha(f1027.parent/'p1027.py')
 data=ab['out'].astype('d');assert np.max(abs(data[:,0]*100-q[11]))<0.2
 for name,x in [('Z_standard',q[0]),('P376_minus_Z',q[11]-q[0]),('Z_both_route',q[4]),('P376_minus_Z_both_route',q[11]-q[4]),('minus_true_token',data[:,1]*100),('effect_true_token',(data[:,0]-data[:,1])*100)]:record('full',name,x)
 for name,x in [('sketch_soft_cosine',D[:,5]),('photo_soft_cosine',D[:,4]),('both_soft_cosine',D[:,2]),('centered_cosine',D[:,1]),('sketch_only_effect',D[:,5]-D[:,1]),('photo_only_effect',D[:,4]-D[:,1]),('photo_after_sketch',D[:,2]-D[:,5]),('sketch_after_photo',D[:,2]-D[:,4])]:record('sample',name,x)
 for name,x in [('native_visual',w[0]),('native_text_dp',w[1]),('N50_F49_dp',w[3]),('N49_F49_dp',q[8]),('N49_F49_dd',q[11]),('native_text_gain_dp',w[1]-w[0]),('photo_routing_dp',w[3]-w[1]),('sketch_routing_dp',q[8]-q[6]),('prompt_dd_minus_dp',q[11]-q[8]),('temperature_100_minus_90_dp',q[5]-q[8]),('residual_F49_F49_dp',w[4]-w[5]),('N49_minus_F49_dd',q[11]-q[10]),('N49_minus_N50_dd',q[11]-q[9])]:record('full',name,x)
 for name,x in [('V0',V0),('V1',V1),('T0',T0),('T1',T1),('interaction',T1-V1-T0+V0),('bank32k_minus_601',T1-Z[5,:,3]),('dot_minus_postcos',D[:,3]-D[:,2]),('postcos_minus_centeredcos',D[:,2]-D[:,1])]:record('sample',name,x)
for file,header,rows in [('archive_effects','ext scope key n mean lo hi positive total loo_min loo_max',results),('archive_classes','ext scope key name mean',byclass)]:
 with open(file+'.csv','w',encoding='utf-8',newline='') as f:
  writer=csv.writer(f);writer.writerow(header.split());writer.writerows(rows)
P('archive_checks.json').write_text(json.dumps(checks,indent=2))
