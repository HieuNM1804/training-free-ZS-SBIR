from audit import *
p=A.parent;rows=[['ext','subset','role','n','AP','delta','lo','hi','wins','classes','gain','loss','hit32','new','lost']];checks=[]
for f,h in json.loads((A/'locked.json').read_text()).items():assert sha(A/f)==h
for k in range(2):
 z=np.load(A/f'{k}.npz');b=np.load(p/f'P376/{k}.npz');m,yp,x=read(p/f'P350/residual350a/{k}');u=json.loads((p/'P376/checks.json').read_text())[k];ids=m['indices'];y=z['y'];n=len(y);s=z['scores'][:,k,:].astype('f8')*100;r=z['ranks'];w=z['w']
 assert n==u['n'] and np.array_equal(y,b['y']) and np.array_equal(y[ids],yp) and np.array_equal(w,b['w']) and (r[w<0]==0).all()
 assert str(z['gridsha'])==u['features'] and str(z['model'])==m['model'] and all(str(z[key])==u[key] for key in ('qsha','psha','gallery'))
 assert s.shape==(n,4) and np.isfinite(s).all() and (s>=0).all() and (s<=100.001).all()
 a=z['near'];i=np.arange(len(a));pair=a[a]==i;h=z['sham'];assert np.array_equal(h[h],i) and np.array_equal(h!=i,pair)
 d=s[:,0]-100*b['scores'][:,k,0].astype(float);q=np.abs(s[ids,0]-x[:,1,0]);dif=(a!=np.load(p/f'P436/{k}.npz')['near']).sum()
 check=dict(split=k+1,paired_words=int(pair.sum()),diff_nn=int(dif),mean_abs=float(abs(d).mean()),max_abs=float(abs(d).max()),sample_mean_abs=float(q.mean()),rank_diff=int((r[:,0]!=b['ranks'][:,0]).sum()));print(check);checks.append(check)
 for label,ix in [('full',i[:n]),('pilot',np.array(ids))]:
  for j,name in enumerate(['DD','sum','average','shuffle','oracle']):
   val=s[ix,j] if j<4 else s[ix,:2].max(1);hit=(r[ix]>0)&(r[ix]<=32);top=hit[:,j] if j<4 else hit[np.arange(len(ix)),s[ix,:2].argmax(1)]
   line=[k+1,label,name,len(ix),val.mean(),*ci(val-s[ix,0],y[ix]),top.sum(),(top&~hit[:,0]).sum(),(~top&hit[:,0]).sum()];rows.append(line);print(*line[:4],np.round(line[4:8],5),line[-3:])
table(A/'scores.csv',rows);(A/'checks.json').write_text(json.dumps(checks,indent=2))
