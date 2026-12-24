from score_fixed import *
import csv
out=D.parent
runs={}
for s in ('sketchy_1',*keys):
 if s in keys and not (D/s/'paired.npz').exists(): continue
 y,ap,pr,c,h=dataset(s);k=int(y.max()+1)
 names=read(D.parents[1]/'P115/segments/0/00100.json')['classes'] if s=='sketchy_1' else lock['inventory']['splits'][s]['classes']
 assert len(names)==k
 f=out/(s+'_class.csv')
 with f.open('w',newline='',encoding='utf8') as a:
  w=csv.writer(a);w.writerow(['class','queries']+modes+['P01-FP','P01-Qproj','P01-Psham'])
  for i,name in enumerate(names):
   b=(y==i);t=100*ap[b].mean(0,dtype=float);w.writerow([name,int(b.sum()),*t,*(t[3]-t[j] for j in (1,2,4))])
 info={}
 for j in (0,1,2,4):
  delta=100*(ap[:,3].astype(float)-ap[:,j]);loo=[float(delta[y!=i].mean()) for i in range(k)]
  info[modes[j]]=dict(loo=[min(loo),max(loo)],up=int((delta>0).sum()),down=int((delta<0).sum()),quantile=np.percentile(delta,[10,50,90]).tolist())
 if s in keys:
  u=read(D/s/'summary.json');assert u['query_ids_sha256']==lock['inventory']['splits'][s]['sketch'][1]
  with np.load(D/s/'paired.npz') as x:info['cost']=[u['seconds'],u['startup_and_index_s'],u['worker']['peak']/2**20,*np.percentile(x['latency_s']*1000,[50,95]).tolist()]
 runs[s]=info
 print(s,info['Qproj'],info.get('cost'))
if len(runs)==3:(out/'sensitivity.json').write_text(json.dumps(runs,indent=2))
