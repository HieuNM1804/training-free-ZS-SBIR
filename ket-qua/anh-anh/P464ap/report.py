from audit import *
B=Path('ket-qua/anh-anh')
for f,h in json.loads((A/'locked.json').read_text()).items():assert sha(A/f)==h
rows=[['ext','set','query','n','base','AP','full_proj','d','lo','hi']]
for k in (0,1):
 z=np.load(A/f'ap{k}.npz');a=np.load(B/f'P462/rival{k}.npz');l=np.load(B/f'P460/logs{k}.npz');r=np.load(B/f'P458/rank{k}.npz');v=np.load(B/f'P376/{k}.npz');j=z['sel'];Y=a['y'];y=Y[j];H=a['x'][j,2]==0;D=100*v['scores'][:,k,0].astype(float);Q=l['p'][j];w=a['g'][a['x'][j,0].astype(int)];i=np.arange(len(j));M=H&(Q[i,y]>Q[i,w])&(r['res'][j,y,0]>32)
 assert all(a[f]==z[f]for f in ('qsha','psha','gallery')) and all(np.array_equal(Y,t['y'])for t in [l,r,v]);x=100*z['x'];base=x[:,0];u=x[:,3];assert np.isfinite(x).all() and np.all(x[:,:3].max(1)<=u+1e-8) and u.max()<=100+1e-8
 print('DD vs KD',k,(base-D[j]).mean(),abs(base-D[j]).mean(),abs(base-D[j]).max());D[j]=base
 for g,m in [('outside',M),('miss',H),('all',y>=0)]:
  for role,out in [('endpoints',x[:,:3].max(1)),('bound',u),('boost',np.maximum(base,x[:,4]))]:
   d=np.zeros(len(Y));d[j[m]]=out[m]-base[m];row=[k+1,g,role,int(m.sum()),base[m].mean(),out[m].mean(),D.mean()+d.mean(),*ci(d,Y)[:3]];rows.append(row);print(*row[:4],np.round(row[4:],5))
table(A/'scores.csv',rows)
