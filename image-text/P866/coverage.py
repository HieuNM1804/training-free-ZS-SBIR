from pathlib import Path
import csv,numpy as np,hashlib,json
p=Path('../../../.review/official-openimages-v7-boxable.csv');tokens={r['DisplayName'].lower()for r in csv.DictReader(p.open(encoding='utf8'))};assert len(tokens)==601
rows=[['ext','large','subset','n','C','native_diff','native_lo','native_hi','route_diff','route_lo','route_hi','interaction','lo','hi','positive']]
for k in (1,2):
 def get(d):return [r for r in csv.DictReader(open(f'../P{d}/class_ap.csv')) if int(r['split'])==k]
 a=get(253);w=np.array([int(r['n']) for r in a]);inside=np.array([r['class'].replace('_',' ').lower() in tokens for r in a]);assert inside.sum()==[18,14][k-1]
 for b,bank in [(get(241),32875),(get(243),20931)]:
  assert all(x['class']==y['class'] and x['n']==y['n'] for x,y in zip(a,b));d=np.array([[float(y[t])-float(x[t])for x,y in zip(a,b)]for t in ['1','4']]);d=np.vstack([d,d[1]-d[0]])
  for lab,sel in [('all',w>0),('present',inside),('absent',~inside)]:
   u=w[sel];x=d[:,sel];i=np.random.default_rng(42).integers(len(u),size=(10000,len(u)));m=x*u;ci=np.percentile(m[:,i].sum(2)/u[i].sum(1),[2.5,97.5],axis=1);r=[k,bank,lab,sum(u),len(u),*np.vstack([m.sum(1)/sum(u),ci]).T.flatten(),int((x[2]>0).sum())];rows.append(r);print(k,bank,lab,np.round(r[5:14],2))
with open('coverage.csv','w',newline='')as f:csv.writer(f).writerows(rows)
files=[p,*[Path(f'../P{x}/class_ap.csv')for x in (241,243,253)],Path('s01.py'),Path('coverage.py'),Path('coverage.csv'),Path('matched.csv')];Path('manifest.json').write_text(json.dumps({str(q):hashlib.sha256(q.read_bytes()).hexdigest()for q in files},indent=2))
