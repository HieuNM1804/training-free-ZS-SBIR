from audit import *
F=json.loads(Path('freeze.json').read_text());W=list(F['prompts']);ids=np.load('ids.npz')['index'];R=[['split','name','change','own_delta_AP','others_delta_AP','all_delta_mAP','sketch_true0','true1','sketch_false0','false1','photo_true0','true1','photo_false0','false1']];G=[]
for k in range(2):
 z=np.load(f'p721{k}.npz');f=np.load(f'fresh{k}.npz');C=[x.replace('_',' ')for x in f['classes']];y=z['y'];q=z['q'];p=z['p'];a=z['ap'].astype('f8')*100;n=z['names'].tolist();print(k+1, 'checks',z['checks']);assert np.all(p.sum((0,2))==[17100,12552][k]);assert np.max(z['checks'])<.00005
 for j,w in enumerate(W):
  h=n.index('global'+str(j));m=np.array([C[i]==w for i in y]);s=np.array([x==w for x in C]);idx=ids[j];d=a[:,h]-a[:,0];arm=F['arms'][F['selection'][j][1]];row=[k+1,w,arm,d[m].mean() if m.any()else 0,d[~m].mean(),d.mean(),*(q[m][:,[0,h]]==idx).sum(0),*(q[~m][:,[0,h]]==idx).sum(0),*p[s][:,[0,h],idx].sum(0),*p[~s][:,[0,h],idx].sum(0)];R.append(row)
  if m.any(): print(w,arm,np.round(row[3:6],3),list(map(int,row[6:])))
 for j in [2,3]:
  m=np.array([C[i] in W for i in y]);d=a[:,j]-a[:,0];print('bank',n[j], 'target',np.round(ci(d[m],y[m])[:5],3),'others',np.round(ci(d[~m],y[~m])[:5],3));print('top1 to any of 19 non-target sketch',np.isin(q[~m][:,[0,j]],ids).sum(0))
  for label,ix in [('target',m),('others',~m)]:G.append([k+1,n[j],label,ix.sum(),*ci(d[ix],y[ix])[:5],*np.isin(q[ix][:,[0,j]],ids).sum(0)])
table(A/'competition.csv',R);table(A/'subsets.csv',[['split','bank','subset','count','gain','lo','hi','wins','nc','to19_before','to19_after'],*G]);print({x:F['prompts'][x] for x in ('window','harp','butterfly','wheelchair','sword')})
