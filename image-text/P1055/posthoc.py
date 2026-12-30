"""Post-hoc contrasts on locked AP only. No retrieval or model selection."""
import numpy as np,zipfile,io,json,csv
out=[];audit=[]
for i,n in [(1,300),(2,252)]:
 z=zipfile.ZipFile(f'ph1055b-{i}.zip')
 a=np.load(io.BytesIO(z.read(f'split{i}/{n:05d}.npz')));y=a['label'];c=len(set(y));W=np.random.default_rng(42).multinomial(c,[1/c]*c,10000)
 for j in (0,2):
  m=a['metrics'][:,:,j].astype(float)*100
  p,d,s,b,l=m[:,25:30].T
  for tag,x in [('photo_direct_sketch',p-d),('sketch_direct_photo',s-d),('photo_multi_sketch',b-s),('interaction',b-s-p+d),('marginal_shift_and_loss_of_direct_link',l-d),('link_given_marginals',p-l),('direct_vs_fp',d-m[:,1]),('both_vs_fp',b-m[:,1])]:
   g=np.bincount(y,weights=x)/12
   out.append([i,('APall','AP200')[j//2],tag,x.mean(),*np.quantile(W@g/c,[.025,.975]),sum(g>0),sum(x>0)])
 for path in z.namelist():
  if '/proof/' not in path or not path.endswith('.json'):continue
  data=json.loads(z.read(path));checks=data.get('checks',{})
  if not isinstance(checks,dict):continue
  for method,row in checks.items():
   for mode in ('native','aligned'):
    t=row[mode]
    if not t['exact']:
     audit.append([i,path,method,mode,row['max_abs'],str(t['metrics_delta']),str({k:v for k,v in t['topk'].items() if v['positions']})])
for path,keys,table in [('diagnostics','split metric test estimate lo hi pos_classes pos_queries',out),('rank_audit','split file method order score_delta metric_changes rank_changes',audit)]:
 with open(path+'.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow(keys.split());w.writerows(table)
