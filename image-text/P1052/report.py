import numpy as np, hashlib, csv, itertools, json, sys
from pathlib import Path
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
sys.path.insert(0,'../P376')
from audit import read
levels=['N50','N49','F50','F49']
names=[f'{kind}_{q}_{p}' for kind in ['V','T'] for q in levels for p in levels]+['linear','centered','posterior_cosine','permute','top1']
metrics=[];effects=[];classes=[];checks=[]
for k,C in enumerate((25,21)):
 b=np.load(f'p1052{k}.npz');assert str(b['code'])==sha('p1052.py'); y=b['y'];s=b['ap'].astype(float)*100;pr=b['precision'].astype(float)*100
 assert s.shape==([14179,12694][k],2-k,37) and np.isfinite(s).all() and 0<=s.min()<=s.max()<=100.001
 z=np.load(f'../P1028/p1028{k}.npz');assert np.array_equal(z['y'],y)
 err=np.abs(s[:,0,23]/100-z['out'][:,3]);print(k+1,'prior AP err mean/max',err.mean(),err.max(),'err KD',b['err'],'time',b['elapsed'],'guard',b['guard'],'preflight',b['audit'].tolist());assert err.max()<1e-5 and b['err']<1e-5
 checks.append(dict(split=k+1,N=len(y),KD_error=float(b['err']),max_AP_error=float(err.max()),seconds=float(b['elapsed']),audit=b['audit'].tolist(),guard=json.loads(str(b['guard'])),sha=str(b['sha'])))
 meta=json.loads(Path('../P630/expected.json').read_text())[k]
 assert str(b['sha'])==meta['gallery'] and checks[-1]['guard']['sha']==meta['model']
 assert np.max(b['audit'][:,3])<1e-5 and np.max(b['audit'][:,5])<1e-5
 m,y241,ap241=read(Path('../P241/pair241a')/str(k));orig=np.load(f'../P376/{k}.npz')
 assert all(meta[h]==m[h] for h in ['model','qsha','psha','gallery']) and np.array_equal(y,y241) and np.array_equal(y,orig['y'])
 assert sha(f'../P1028/p1028{k}.npz')==json.loads(Path('../P1028/sha256.json').read_text())[f'p1028{k}.npz']
 for tag,x1,x2 in [('P241_cos',s[:,0,0],ap241[:,0,0]),('P376',s[:,0,23],orig['scores'][:,k,2].astype(float)*100)]:
  difference=x1-x2
  checks[-1][tag]=dict(mAP_delta=float(difference.mean()),mean_abs=float(abs(difference).mean()),max_abs=float(abs(difference).max()))
  assert abs(difference.mean())<0.005
 I=np.random.default_rng(42).integers(C,size=(10000,C));count=np.bincount(y);D=count[I].sum(1)
 for j,cut in enumerate(['200'] if k else ['all','200']):
  X=s[:,j];A=X.mean(0);p=pr.mean(0)
  for i,n in enumerate(names):metrics.append([k+1,cut,i,n,len(y),A[i],p[i]])
  def record(name,x):
   z=np.bincount(y,x);lo,hi=np.percentile(z[I].sum(1)/D,[2.5,97.5]);loo=(x.sum()-z)/(len(x)-count);effects.append([k+1,cut,name,x.mean(),lo,hi,(z>0).sum(),C,(x>1e-5).sum(),(x< -1e-5).sum(),loo.min(),loo.max()]);classes.extend([[k+1,cut,name,i,m]for i,m in enumerate(z/count)])
  for name,i,l in [('total',23,0),('visual_F49_F49',15,0),('natural_to_fixed_both',31,16),('visual_N49_to_F49',15,7),('photo_first',19,16),('sketch_first',20,16),('centered_vs_visual',33,7),('centered_vs_raw',33,32),('cosine_vs_visual',34,7),('dot_vs_route',16,34),('route_visual',7,0),('route_word',23,16),('text_native',16,0),('text_P376',23,7),('sketch_no_self',23,19),('photo_no_self',23,22),('photo_fixed',23,21),('sketch_natural_vs_DD',23,31),('change_photo',23,20),('visual_photo_fixed',7,5),('visual_sketch_no_self',7,3),('word_vs_linear',23,32),('word_vs_centered',23,33),('dot_vs_cosine',23,34),('aligned',23,35),('word_vs_top1',23,36),('linear_vs_visual',32,7),('softmax_cos_vs_linear',34,32),('softmax_cos_vs_centered',34,33)]:record(name,X[:,i]-X[:,l])
  record('route_in_text_interaction',X[:,23]-X[:,19]-X[:,20]+X[:,16])
  record('route_text_interaction',X[:,23]-X[:,7]-X[:,16]+X[:,0]);parts=np.zeros((len(y),3))
  for order in itertools.permutations(range(3)):
   i=0
   for j0 in order:
    ii=i+[4,3,16][j0];parts[:,j0]+=(X[:,ii]-X[:,i])/6;i=ii
  assert np.allclose(parts.sum(1),X[:,23]-X[:,0]);
  for j0,nm in enumerate(('sketch','photo','text')):record('shap_'+nm,parts[:,j0])
  if j==0:print(k+1,dict(zip(names,np.round(A,4).tolist())))
for f,header,rows in [('scores','split cut index method n map P200',metrics),('effects','split cut contrast mean lo hi win_classes classes win_q lose_q loo_min loo_max',effects),('classes','split cut contrast class delta',classes)]:
 with open(f+'.csv','w',newline='')as o:
  w=csv.writer(o);w.writerow(header.split());w.writerows(rows)
Path('checks.json').write_text(json.dumps(checks,indent=2))
