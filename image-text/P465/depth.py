from audit import *
assert sha(A/'plan.md')=='3f782893e85e7ac6159db693fd4227d7561655fd3c389c79682f34c81826a4cb'
B=A.parent
rows=[['ext','subset','read','cut','n','found','benefit','map','gain','lo','hi']];need=[['ext','subset','read','min_rank','min_examples','base','target','max_gain']]
for k in (0,1):
 z=np.load(B/f'P464ap/ap{k}.npz');a=np.load(B/f'P462/rival{k}.npz');l=np.load(B/f'P460/logs{k}.npz');r=np.load(B/f'P458/rank{k}.npz');v=np.load(B/f'P376/{k}.npz');j=z['sel'];Y=a['y'];y=Y[j];H=a['x'][j,2]==0;D=100*v['scores'][:,k,0].astype(float);Q=l['p'][j];w=a['g'][a['x'][j,0].astype(int)];i=np.arange(len(j));R=r['res'][j,y,0].astype(int);M=H&(Q[i,y]>Q[i,w])&(R>32)
 assert all(a[f]==z[f]for f in ('qsha','psha','gallery')) and all(np.array_equal(Y,t['y'])for t in [l,r,v]);x=100*z['x'];D[j]=x[:,0];gain=np.maximum(x[:,4]-x[:,0],0);target=(80-D.mean())*len(Y)
 assert M.sum()==[1370,1574][k] and np.max(abs(R-v['ranks'][j,0].astype(int)))<=2
 for g,m in [('outside',M),('miss',H),('all',y>=0)]:
  for name,rr in [('DD',R),('DD376',v['ranks'][j,0]),('union4',v['ranks'][j].min(1))]:
   for cut in [32,128,512,32875]:
    ok=m&(rr<=cut);d=np.zeros(len(Y));d[j[ok]]=gain[ok];row=[k+1,g,name,cut,m.sum(),ok.sum(),(d>0).sum(),D.mean()+d.mean(),*ci(d,Y)[:3]];rows.append(row)
    if g=='outside':print(*row[:7],np.round(row[7:],4))
   prof=np.bincount(rr[m].astype(int),gain[m]);thr=np.searchsorted(prof.cumsum(),target);size=np.searchsorted(np.sort(gain[m])[::-1].cumsum(),target)+1
   assert prof[:thr].sum()<target<=prof[:thr+1].sum();need.append([k+1,g,name,thr,size,D.mean(),target/len(Y),gain[m].sum()/len(Y)])
table(A/'depth.csv',rows);table(A/'minimum.csv',need)
