from audit import *
for f,h in json.loads((A/'locked.json').read_text()).items():assert sha(A/f)==h
rows=[['ext','group','n','term','ap','delta','lo','hi','won','C','up','down','projected','contrib','full_lo','full_hi']];checks=[]
for k in (0,1):
 p=A.parent;z=np.load(A/f'{k}.npz');s=z['sel'];y=z['y'];w=z['w'][s]
 a,b,c=[np.load(p/f'P{pid}/{k}.npz') for pid in (445,376,447)]
 assert np.array_equal(s,a['sel']) and np.array_equal(s,c['sel']) and np.array_equal(y,b['y']) and np.array_equal(z['w'],b['w']) and np.array_equal(z['h'],c['h'])
 assert all(str(a[t])==str(z[t])==str(c[t]) for t in ('qsha','psha','gridsha','gallery'))
 v=z['scores'].astype(float)*100;D=b['scores'][:,k,0].astype(float)*100;d=D[s];r=b['ranks'][s,0];multi=a['delta'][:,1,0]>1e-12
 assert np.isfinite(v[:,:32]).all() and np.array_equal(np.isnan(v[:,32]),w<0)
 i,j=np.where(z['h']==w[:,None]);err=abs(z['dd']*100.-d);eq=abs(v[i,j]-v[i,32]);assert np.array_equal(z['dd'],b['scores'][s,k,0]) and eq.max()==0
 outside=(r>32)&(w>=0);assert np.array_equal(outside,(w>=0)&(z['h']!=w[:,None]).all(1))
 assert sum(multi&outside)==[1463,1449][k]
 checks.append(dict(split=k+1,dd_bit_equal=len(d),duplicate_name_equal=len(i),n=len(y),sha=sha(A/f'{k}.npz')))
 best=v[:,:32].max(1);name=v[:,32]
 for tag,q in [('multi_outside',multi&outside),('all',s>=0),('outside',outside)]:
  for lab,f in [('dd',d),('uniform',v[:,:32].mean(1)),('best32',best),('optional32',np.maximum(d,best)),('name',name),('name_vs_best',name)]:
   if np.isnan(f[q]).any():continue
   g=(f-(best if lab=='name_vs_best' else d))[q];full=np.zeros_like(D);full[s[q]]=g
   proj=D.mean()+full.mean() if lab!='name_vs_best' else ''
   row=[k+1,tag,q.sum(),lab,f[q].mean(),*ci(g,y[s[q]]),proj,*ci(full,y)[:3]];rows.append(row)
   if tag=='multi_outside' or lab=='optional32':print(row[:4],np.round(row[4:8],4),proj,np.round(row[-3:],4))
table(A/'results.csv',rows);(A/'checks.json').write_text(json.dumps(checks,indent=2));print(checks)
